#!/usr/bin/env python3
"""What controlling each country is worth, for each side and at each turn, by paired playouts of one network.

World w is a random deal played greedily by the network on both sides. At the start of each turn of --turns (before
the headlines; turn 1: after the setups) that is still open (--open: the US's estimated win chance), a sample of
countries is priced: for each one, the same position -- same hands, deck and dice -- with the US controlling it (its
stability, nothing else there), with nobody in it, and with the USSR controlling it. So `us - empty` is the US's
one-sided value, `empty - ussr` the USSR's, and `us - ussr` the swing. Two more arms move the VP by 2 either way: the
exchange rate from points of win chance to VP.

Every arm is played for --horizon turns and then read with the network's own estimate (the mean of the two sides'
views), a game that ends first by its result; in every --full-every-th world the arms are also played to the end, to
check the estimate (`end`). `c0` is the network's estimate of each arm on the spot, before anything is played. All numbers are the US's win chance in points, 0-100.

  python tools/scripts/country_values.py country --model <r185.pt> --worlds 24000 --part 1/40 --out part.jsonl.gz

Pool the parts with `setup_deal_matrix.py pool`. A row is one position.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import ts_engine as ts

from tools.lib.corpus_driver import LogitsFn, load_policy
from tools.lib.jsonl import read_jsonl, sha256_file, write_jsonl
from tools.lib.player_agent import NeuralAgent, OnnxAgent
from tools.scripts.setup_deal_matrix import N_COUNTRIES, RANDOM, dealt, world_deal, world_rng

US, USSR = ts.Player.US, ts.Player.USSR
LAND = {c: ts.MapData.get_country_info(c) for c in range(N_COUNTRIES)}
BATTLEGROUNDS = tuple(c for c in LAND if LAND[c]["battleground"])
OTHERS = tuple(c for c in LAND if not LAND[c]["battleground"])
SCORING = (1, 2, 3, 37, 38, 79, 81)
SIDES = ("us", "empty", "ussr")
MAX_STEPS = 20_000
#: states -> the US's win chance of each, 0-100
ValueFn = Callable[[Sequence[ts.GameState]], np.ndarray]
Played = Tuple[List[float], List[Optional[float]]]


def load_value(path: str, feats: int) -> ValueFn:
    """The network's win estimate, averaged over the two sides' views."""
    if path.endswith(".onnx"):
        session = OnnxAgent(path).session
        kind = next(x.type for x in session.get_inputs() if x.name == "mask")
        dtype = {"tensor(bool)": np.bool_, "tensor(float)": np.float32, "tensor(uint8)": np.uint8}[kind]

        def raw(obs: np.ndarray) -> np.ndarray:
            return np.asarray(session.run(["v_win"], {"obs": obs, "mask": np.ones((len(obs), 220), dtype=dtype)})[0])
    else:
        model = NeuralAgent.from_checkpoint(path, device="cpu").model
        model.eval()

        def raw(obs: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return model(torch.from_numpy(obs), torch.ones((len(obs), 220), dtype=torch.uint8))[1].float().numpy()

    def value(states: Sequence[ts.GameState]) -> np.ndarray:
        out = []
        for lo in range(0, len(states), 256):
            part = states[lo:lo + 256]
            obs = np.stack([ts.extract_observation_features(s, p, feats) for p in (US, USSR) for s in part])
            v = raw(np.ascontiguousarray(obs, dtype=np.float32)).reshape(2, -1)
            out.append(50.0 + 25.0 * (v[0] - v[1]))
        return np.concatenate(out) if out else np.zeros(0)
    return value


def result(st: ts.GameState) -> float:
    return 50.0 + 50.0 * float(np.sign(ts.Engine.get_terminal_utility(st)))


def is_turn_start(st: ts.GameState) -> bool:
    """The first decision of a turn's headline phase: no headline chosen yet."""
    return (st.current_phase == ts.Phase.HEADLINE and st.ctx().resolving_card == 0
            and int(st.headline_us_card) == 0 and int(st.headline_ussr_card) == 0)


def play(starts: Sequence[ts.GameState], logits_fn: LogitsFn, feats: int, value: ValueFn, *, stops: Sequence[int],
         full: Sequence[bool], turns: Sequence[int] = (), seed: int = 0) -> Tuple[Played, List[Dict[int, ts.GameState]]]:
    """Play every start greedily. Per game: its value at the first decision of turn `stops[i]` (its result if it ended
    before), its result if `full[i]` or it ended before (None otherwise), and the turn starts in `turns` it met."""
    n = len(starts)
    runner = ts.VectorizedBatchRunner(n, seed)
    runner.set_obs_features([feats] * n, [feats] * n)
    for i, s in enumerate(starts):
        runner.set_state(i, s)
    runner.refresh_all()
    at: List[Optional[float]] = [None] * n
    snaps: List[Dict[int, ts.GameState]] = [{} for _ in range(n)]
    on = np.ones(n, dtype=bool)
    last = [-1] * n
    for _ in range(MAX_STEPS):
        on &= ~np.array(runner.get_terminals())
        reached = []
        for i in (int(x) for x in np.flatnonzero(on)):
            st = runner.get_state(i)
            t = int(st.turn)
            if t == last[i] or (turns and not is_turn_start(st)):
                continue
            last[i] = t
            if t in turns:
                snaps[i][t] = st.clone()
            if at[i] is None and t >= stops[i]:
                reached.append((i, st))
        for (i, _), v in zip(reached, value([s for _, s in reached])):
            at[i] = float(v)
            on[i] = full[i]
        rows = np.flatnonzero(on)
        if not rows.size:
            break
        obs, masks = np.asarray(runner.get_observations()), np.asarray(runner.get_action_masks())
        acts = np.zeros(n, dtype=np.int32)
        acts[rows] = np.asarray(logits_fn(obs[rows], masks[rows])).argmax(axis=1)
        res = runner.step_flat_all(acts.tolist(), auto_advance=True)
        if any(res[int(i)] == 0 for i in rows):
            raise RuntimeError("the engine refused a playout action")
    else:
        raise RuntimeError(f"{int(on.sum())} playouts had not ended after {MAX_STEPS} steps")
    over = runner.get_terminals()
    ends = [result(runner.get_state(i)) if over[i] else None for i in range(n)]
    got = []
    for a, e in zip(at, ends):
        v = a if a is not None else e
        assert v is not None
        got.append(v)
    return (got, ends), snaps


def arms(st: ts.GameState, countries: Sequence[int]) -> List[ts.GameState]:
    """`st` with each country US-controlled, empty and USSR-controlled, then with 2 VP more and 2 fewer for the US."""
    out = []
    for c in countries:
        k = int(LAND[c]["stability"])
        for us, ussr in ((k, 0), (0, 0), (0, k)):
            s = st.clone()
            s.set_country(c, us, ussr)
            out.append(s)
    for d in (2, -2):
        s = st.clone()
        s.victory_points = int(s.victory_points) + d
        out.append(s)
    return out


def row_of(world: int, st: ts.GameState, v0: float) -> Dict[str, Any]:
    cs = [st.get_country(c) for c in range(N_COUNTRIES)]
    return {"world": world, "turn": int(st.turn), "v0": round(v0, 2), "vp": int(st.victory_points), "defcon": int(st.defcon),
            "inf": [[int(c.us_influence), int(c.ussr_influence)] for c in cs],
            "scoring": {c: str(st.get_card_location(c)).split(".")[-1] for c in SCORING}}


def spread(argv: List[str], part: str, procs: int, out: str) -> int:
    """Part k/n as `procs` processes of one thread each, their rows joined in `out`."""
    k, n = (int(x) for x in part.split("/"))
    outs = [f"{out}.p{j}.jsonl.gz" for j in range(procs)]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    running = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *argv, "--procs", "1", "--out", o,
                                 "--part", f"{(k - 1) * procs + j + 1}/{n * procs}"], env=env) for j, o in enumerate(outs)]
    codes = [p.wait() for p in running]
    if any(codes):
        raise RuntimeError(f"a process failed: exit codes {codes}")
    write_jsonl(out, list(read_jsonl(outs)))
    metas = []
    for o in outs:
        with open(o + ".meta.json") as f:
            metas.append(json.load(f))
    meta = {**metas[0], "part": part, "rows": sum(m["rows"] for m in metas), "games": sum(m["games"] for m in metas),
            "wall_s": max(m["wall_s"] for m in metas)}
    with open(out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    for o in outs:
        os.remove(o)
        os.remove(o + ".meta.json")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("country",))
    ap.add_argument("--model", required=True, help="a .pt checkpoint or its .onnx export")
    ap.add_argument("--worlds", type=int, default=24000)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--turns", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 10])
    ap.add_argument("--horizon", type=int, default=2, help="turns played before the estimate is read")
    ap.add_argument("--full-every", type=int, default=6, help="every n-th world is also played to the end")
    ap.add_argument("--open", type=float, nargs=2, default=[15.0, 85.0], help="price positions with v0 in this range")
    ap.add_argument("--per-position", type=int, nargs=2, default=[15, 13], help="battlegrounds and others priced in each")
    ap.add_argument("--positions", type=int, default=2, help="turns priced per world, drawn from those it reached")
    ap.add_argument("--chunk", type=int, default=64, help="base games per batch")
    ap.add_argument("--batch", type=int, default=6, help="positions whose arms are played together")
    ap.add_argument("--procs", type=int, default=1, help="split the part over this many one-thread processes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.procs > 1:
        return spread(list(sys.argv[1:] if argv is None else argv), a.part, a.procs, a.out)
    k, n = (int(x) for x in a.part.split("/"))
    logits_fn, feats = load_policy(a.model)
    value = load_value(a.model, feats)
    mine = [w for w in range(a.worlds) if w % n == k - 1]
    t0, rows, games = time.time(), [], 0
    for lo in range(0, len(mine), a.chunk):
        ws = mine[lo:lo + a.chunk]
        starts = []
        for w in ws:
            s = dealt(world_deal(a.seed, w))
            s.rng_state = world_rng(world_deal(a.seed, w), a.seed, w)
            starts.append(s)
        # nothing after the last turn priced is needed of a base game
        _, snaps = play(starts, logits_fn, feats, value, stops=[max(a.turns) + 1] * len(ws), full=[False] * len(ws),
                        turns=(*a.turns, max(a.turns) + 1), seed=a.seed)
        jobs: List[Tuple[Dict[str, Any], ts.GameState, List[int]]] = []
        for w, got in zip(ws, snaps):
            rng = random.Random(f"country:{a.seed}:{w}")
            at = [t for t in sorted(got) if t in a.turns]
            for t in sorted(rng.sample(at, min(a.positions, len(at)))):
                cs = sorted(rng.sample(BATTLEGROUNDS, a.per_position[0]) + rng.sample(OTHERS, a.per_position[1]))
                jobs.append((row_of(w, got[t], 0.0), got[t], cs))
        for (row, _, _), v in zip(jobs, value([s for _, s, _ in jobs])):
            row["v0"] = round(float(v), 2)
        jobs = [j for j in jobs if a.open[0] <= j[0]["v0"] <= a.open[1] and abs(j[0]["vp"]) <= 17]
        jobs.sort(key=lambda j: j[0]["turn"])  # games of like length share a batch
        for b in range(0, len(jobs), a.batch):
            part = jobs[b:b + a.batch]
            sts, stops, full, where = [], [], [], []
            for row, st, cs in part:
                once: Dict[bytes, int] = {}  # a country already as an arm sets it is the position itself: played once
                for x in arms(st, cs):
                    key = x.raw_bytes()
                    if key not in once:
                        once[key] = len(sts)
                        sts.append(x)
                        stops.append(row["turn"] + a.horizon)
                        full.append(row["world"] // n % a.full_every == 0)
                    where.append(once[key])
            (v_of, end_of), _ = play(sts, logits_fn, feats, value, stops=stops, full=full, seed=a.seed)
            got_v, ends = [v_of[x] for x in where], [end_of[x] for x in where]
            now = value(sts)
            got_0 = [float(now[x]) for x in where]
            games += len(sts)
            i = 0
            for row, _, cs in part:
                m = 3 * len(cs)
                row["c"] = {c: [round(x, 2) for x in got_v[i + 3 * j:i + 3 * j + 3]] for j, c in enumerate(cs)}
                row["c0"] = {c: [round(x, 2) for x in got_0[i + 3 * j:i + 3 * j + 3]] for j, c in enumerate(cs)}
                row["vp2_0"] = [round(x, 2) for x in got_0[i + m:i + m + 2]]
                row["vp2"] = [round(x, 2) for x in got_v[i + m:i + m + 2]]
                if row["world"] // n % a.full_every == 0:
                    row["end"] = {c: ends[i + 3 * j:i + 3 * j + 3] for j, c in enumerate(cs)}
                    row["end_vp2"] = ends[i + m:i + m + 2]
                rows.append(row)
                i += m + 2
        print(f"[{lo + len(ws)}/{len(mine)} deals] {len(rows)} positions, {games} playouts, {time.time() - t0:.0f}s",
              file=sys.stderr, flush=True)
    write_jsonl(a.out, rows)
    with open(a.out + ".meta.json", "w") as f:
        json.dump({"schema": 1, "stage": a.stage, "model": os.path.basename(a.model), "model_sha256": sha256_file(a.model),
                   "player": None, "deal": RANDOM, "swaps": [], "ussr": None, "us": None, "net": None, "worlds": a.worlds,
                   "part": a.part, "seed": a.seed, "turns": a.turns, "horizon": a.horizon, "open": a.open,
                   "rows": len(rows), "games": games, "wall_s": round(time.time() - t0, 1)}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
