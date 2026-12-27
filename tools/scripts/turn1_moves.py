#!/usr/bin/env python3
"""Turn 1 moves priced over random deals: one move forced per arm, from one position with one set of
dice, the network greedy everywhere else and to the end of the game. It tests written advice (Sankt's
posts, twilightstrategy.com) and what the human corpus plays.

  ussr      the USSR's first action round after both sides' greedy headlines: `USSR_ARMS`.
  us        the US's first action round after a forced USSR opening -- an Iran coup, an Italy coup or
            influence, one per world in turn: `US_ARMS`.
  headline  every card of a side's hand as its turn-1 headline, the other side's greedy.

World w deals afresh (`setup_deal_matrix.world_deal`: the deals of that script's random-deal runs) and
starts from one cell of USSR_CELLS x US_CELLS, in turn. A world's arms share the start, so scores
compare within a world. `play_ar` plays the forced round. With --player a searched player's own choice
is one more arm (`player`) on every --player-every'th world.

  python tools/scripts/turn1_moves.py ussr --model <r185.pt> --worlds 48000 --part 1/40 --out part.jsonl.gz
Pool the parts with `setup_deal_matrix.py pool`.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import numpy as np
import ts_engine as ts

from ai.eval.paired_playouts import apply_move, decider, loses_now, play_safe
from bindings.action_encoder import ActionEncoder
from tools.lib.corpus_driver import LogitsFn, load_policy
from tools.lib.jsonl import sha256_file, write_jsonl
from tools.lib.player_agent import BatchSelector, load_agent
from tools.scripts.setup_deal_matrix import (CHINA, N_COUNTRIES, NO_KEY, NODE, RANDOM, cell_start, country_ids, dealt,
                                             hand, influence, parse_setup, world_deal, world_rng)

#: the setups a world starts from: the three human USSR ones (the last without access to Italy), and US
#: ones with 4, 3, 3 and 2 influence in Italy (the last with France held)
USSR_CELLS = ("EG4/Pol4/Aus1", "EG4/Pol4/Yug1", "EG4/Pol5")
US_CELLS = ("WG4/It4/Ir2", "WG4/It3/Ir3", "WG4/It3/Fr1/Ir2", "WG3/Fr3/It2/Ir2")

EVENT, SPACE, INFLUENCE, COUP = (ActionEncoder.PLAY_MODE_OFFSET + int(r) for r in (
    ts.Resolution.EVENT, ts.Resolution.SPACE, ts.Resolution.OPS_INFLUENCE, ts.Resolution.OPS_COUP))
CONTROL = "control"


@dataclass(frozen=True)
class Arm:
    """One forced action round. `cards`: printed Ops allowed ("max" / "min": the hand's highest /
    lowest; "foe": the opponent's events, what the advice spaces; "own": the others; "china"; None: any card). `mode`: how it is played, None the network's. `points`: the
    coup's target, or influence placed before the network's free points -- (country, how many, or
    CONTROL: until the side controls it). `only`: one card, by id. `modes`: several ways of playing
    it, the network's choice among them. `targets`: the countries a coup may hit, or influence goes
    into while it can. `ban`: ways of playing a card the network must leave alone in this round."""
    cards: Union[None, str, Tuple[int, ...]] = None
    mode: Optional[int] = None
    points: Tuple[Tuple[str, Union[int, str]], ...] = ()
    only: int = 0
    modes: Tuple[int, ...] = ()
    targets: Optional[FrozenSet[int]] = None
    ban: Tuple[int, ...] = ()

    def uses(self) -> Tuple[int, ...]:
        return self.modes or (() if self.mode is None else (self.mode,))


def coup(country: str, cards: Union[str, Tuple[int, ...]] = "max") -> Arm:
    return Arm(cards, COUP, ((country, 1),))


def inf(*points: Tuple[str, Union[int, str]], cards: Union[None, str, Tuple[int, ...]] = None) -> Arm:
    return Arm(cards, INFLUENCE, points)


NET = Arm()
USSR_ARMS: Dict[str, Arm] = {
    "net": NET,
    "iran4": coup("Iran", (4,)), "iran3": coup("Iran", (3,)), "iran2": coup("Iran", (2,)),
    "iran_china": coup("Iran", "china"),
    "italy4": coup("Italy", (4,)), "italy3": coup("Italy", (3,)),
    "italy_china": coup("Italy", "china"),
    "inf": inf(),
    "inf_afg_isr": inf(("Afghanistan", 1), ("Israel", 1), cards=(2,)),
    "inf_afg_isr_wg": inf(("Afghanistan", 1), ("Israel", 1), ("West Germany", 1), cards=(4,)),
    "inf_italy": inf(("Italy", CONTROL), cards=(3, 4)),
    "event": Arm(None, EVENT), "space": Arm("foe", SPACE),
}
US_ARMS: Dict[str, Arm] = {
    "net": NET,
    "iran_back": coup("Iran"), "iran_inf": inf(("Iran", CONTROL)),
    "malaysia": inf(("Malaysia", 1)), "mal_leb": inf(("Malaysia", 1), ("Lebanon", 1)),
    "pakistan2": inf(("Pakistan", 2)), "egypt2": inf(("Egypt", 2)),
    "france": inf(("France", CONTROL)), "italy": inf(("Italy", CONTROL)),
    "high": Arm("max"), "low": Arm("min"), "space": Arm("foe", SPACE),
}
#: stage `us`: what the USSR opened with, world by world in turn (a coup with its highest card but China)
OPENINGS: Tuple[Tuple[str, Arm], ...] = (("iran", coup("Iran")), ("italy", coup("Italy")), ("inf", inf()))
#: countries whose influence is recorded after the forced round
WATCH = ("Iran", "Italy", "France", "West Germany", "Pakistan", "Malaysia", "Egypt", "Israel", "Thailand", "Afghanistan")


def cards_of(arm: Arm, held: Sequence[int], side: ts.Player) -> List[Optional[int]]:
    """The cards `arm` may be played with out of `side`'s `held`; [None] leaves the card to the network."""
    if arm.only:
        return [arm.only] if arm.only in held else []
    if arm.cards is None and not arm.uses():
        return [None]
    ops = {c: int(ts.CardData.get_card_info(c)["ops"]) for c in held if c != CHINA}
    ops = {c: o for c, o in ops.items() if o > 0}
    if arm.cards == "china":
        return [CHINA] if CHINA in held else []
    if arm.cards is None:
        return list(ops)
    if arm.cards in ("foe", "own"):
        foe = "US" if side == ts.Player.USSR else "USSR"
        return [c for c in ops if (ts.CardData.get_card_info(c)["side"] == foe) == (arm.cards == "foe")]
    if arm.cards in ("max", "min"):
        if not ops:
            return []
        want: Tuple[int, ...] = ((max if arm.cards == "max" else min)(ops.values()),)
    else:
        want = tuple(int(x) for x in arm.cards)
    return [c for c, o in ops.items() if o in want]


@dataclass
class Walk:
    """One candidate line of a forced round: the arm with one card."""
    st: ts.GameState
    arm: Arm
    card: Optional[int]
    left: List[List[Any]]        # points still to place, [country id, count or CONTROL]
    logp: float = 0.0
    committed: bool = False      # the card, its use and its first target are chosen
    placed: int = 0
    alive: bool = True
    key: Tuple[int, int] = (1, 1)  # the turn and action round


def in_round(st: ts.GameState, side: ts.Player, key: Tuple[int, int] = (1, 1)) -> bool:
    return ((st.turn, st.action_round) == key and st.current_phase == ts.Phase.ACTION_ROUND
            and st.phasing_player == side and not ts.Engine.is_terminal(st))


def narrowed(w: Walk, side: ts.Player, legal: np.ndarray) -> Optional[np.ndarray]:
    """The legal mask within the walk's arm; None where the arm has no move left to make, or none
    that does not lose on the spot (at DEFCON 2)."""
    st, c = w.st, w.st.ctx()
    if decider(st) != side:
        return legal
    if st.defcon <= 2:
        lost = [int(a) for a in np.flatnonzero(legal) if loses_now(st, int(a), side)]
        if lost:
            legal = legal.copy()
            legal[lost] = 0
            if not legal.any():
                return None
    want = np.zeros_like(legal)
    use = w.arm.uses()
    if c.decision_type == ts.DecisionType.SELECT_CARD and c.resolving_card == 0 and not w.committed:
        if w.card is None:
            return legal
        want[w.card - 1] = 1
    elif c.decision_type in (ts.DecisionType.SELECT_PLAY_MODE, ts.DecisionType.SELECT_OP_MODE) and (use or w.arm.ban):
        if use:
            want[list(use)] = 1
        else:
            want[:] = 1
        want[list(w.arm.ban)] = 0
        if not (legal * want).any() and w.committed:
            return legal  # a later choice of an event, the arm's play being made
    elif c.decision_type == ts.DecisionType.POINT_NODE and c.resolving_card == 0 and w.left:
        if w.arm.mode == INFLUENCE:
            w.left = [p for p in w.left if not (p[1] == CONTROL and ts.Scoring.is_controlled_by(st, p[0], side))]
        for p in w.left[:1]:
            want[NODE + p[0]] = 1
        if not w.left:
            return legal
    elif c.decision_type == ts.DecisionType.POINT_NODE and c.resolving_card == 0 and w.arm.targets is not None:
        want[[NODE + x for x in w.arm.targets]] = 1
        if w.committed and not (legal * want).any():
            return legal  # influence left over once the targets take no more
    else:
        return legal
    out = legal * want
    return out if out.any() else None


def play_ar(jobs: Sequence[Tuple[ts.GameState, Arm]], side: ts.Player, logits_fn: LogitsFn,
            feats: int) -> List[Optional[Walk]]:
    """Play the action round `side` starts in each job's state under the job's arm. Every card the arm allows is
    walked through the arm's own choices (the use, the target or the points), and the walk whose
    choices the network finds likeliest is the arm's; None where no card can make the arm's play in
    full (points to CONTROL: at least one placed). What the arm leaves open is the network's greedy."""
    ids = country_ids()
    walks: List[Walk] = []
    of: List[List[Walk]] = []
    for st, arm in jobs:
        mine = [Walk(st.clone(), arm, card, [[ids[c], n] for c, n in arm.points], key=(st.turn, st.action_round))
                for card in cards_of(arm, hand_now(st, side), side)]
        of.append(mine)
        walks.extend(mine)
    for _ in range(400):
        live = [w for w in walks if w.alive and in_round(w.st, side, w.key)]
        if not live:
            break
        masks = [np.asarray(ActionEncoder.get_legal_mask(w.st)) for w in live]
        allowed = [narrowed(w, side, m) for w, m in zip(live, masks)]
        obs = np.stack([ts.extract_observation_features(w.st, decider(w.st), feats) for w in live])
        lg = np.asarray(logits_fn(obs, np.stack(masks)), dtype=np.float64)
        for w, m, al, row in zip(live, masks, allowed, lg):
            if al is None:
                w.alive = False
                continue
            row = np.where(m > 0, row, -np.inf)
            a = int(np.where(al > 0, row, -np.inf).argmax())
            c = w.st.ctx()
            if decider(w.st) == side:
                if not w.committed and w.arm.uses():
                    w.logp += float(row[a] - np.logaddexp.reduce(row[m > 0]))
                if c.decision_type == ts.DecisionType.POINT_NODE and c.resolving_card == 0:
                    w.committed = True
                    if w.left and a == NODE + w.left[0][0]:
                        w.placed += 1
                        if w.left[0][1] != CONTROL:
                            w.left[0][1] -= 1
                            if not w.left[0][1]:
                                w.left.pop(0)
                elif a in (EVENT, SPACE) and a in w.arm.uses():
                    w.committed = True
            w.st = apply_move(w.st, a)
    else:
        raise RuntimeError("an action round did not end after 400 decisions")
    out: List[Optional[Walk]] = []
    for mine in of:
        ok = [w for w in mine if w.alive and (not w.arm.uses() or w.committed) and (not w.arm.points or w.placed)
              and all(n == CONTROL for _, n in w.left)]
        out.append(max(ok, key=lambda w: w.logp) if ok else None)
    return out


def hand_now(st: ts.GameState, side: ts.Player) -> List[int]:
    """The cards the mask offers `side` at the first choice of its action round (the China Card
    included); the hand at a headline."""
    m = np.asarray(ActionEncoder.get_legal_mask(st))
    if decider(st) != side or st.ctx().decision_type != ts.DecisionType.SELECT_CARD:
        raise ValueError("not this side's choice of a card")
    return [int(a) + 1 for a in np.flatnonzero(m[:110])]


def greedy(states: List[ts.GameState], logits_fn: LogitsFn, feats: int) -> List[int]:
    obs = np.stack([ts.extract_observation_features(s, decider(s), feats) for s in states])
    masks = np.stack([np.asarray(ActionEncoder.get_legal_mask(s)) for s in states])
    return [int(a) for a in np.where(masks > 0, np.asarray(logits_fn(obs, masks)), -np.inf).argmax(axis=1)]


def play_headlines(states: List[ts.GameState], logits_fn: LogitsFn, feats: int, side: Optional[ts.Player] = None,
                   cards: Sequence[int] = ()) -> List[List[int]]:
    """Play each state's turn-1 headline phase in place, `side`'s own headline forced to `cards[k]`
    where that is not 0, the rest greedy. Per state [USSR card, US card]."""
    hl = [[0, 0] for _ in states]
    live = list(range(len(states)))
    for _ in range(300):
        live = [k for k in live if states[k].current_phase == ts.Phase.HEADLINE and not ts.Engine.is_terminal(states[k])]
        if not live:
            return hl
        for k, a in zip(live, greedy([states[k] for k in live], logits_fn, feats)):
            st, c = states[k], states[k].ctx()
            if c.decision_type == ts.DecisionType.SELECT_CARD and st.headline_stage == 0 and c.resolving_card == 0:
                p = decider(st)
                if p == side and cards[k]:
                    a = int(cards[k]) - 1
                hl[k][0 if p == ts.Player.USSR else 1] = a + 1
            states[k] = apply_move(st, a)
    raise RuntimeError(f"{len(live)} headline phases unfinished after 300 decisions")


def play_player(states: List[ts.GameState], side: ts.Player, player: BatchSelector, logits_fn: LogitsFn,
                feats: int) -> List[Walk]:
    """`side`'s first action round by `player`, the other side's choices in it greedy."""
    walks = [Walk(s.clone(), NET, None, []) for s in states]
    for _ in range(400):
        live = [w for w in walks if in_round(w.st, side)]
        if not live:
            return walks
        for own in (True, False):
            ws = [w for w in live if (decider(w.st) == side) == own]
            if ws:
                sts = [w.st for w in ws]
                acts = [int(a) for a in player.select_actions_batch(sts)] if own else greedy(sts, logits_fn, feats)
                for w, a in zip(ws, acts):
                    w.st = apply_move(w.st, a)
    raise RuntimeError("an action round did not end after 400 decisions")


def starts_of(worlds: Sequence[int], seed: int) -> Tuple[List[Dict[str, Any]], List[ts.GameState]]:
    base = dealt(world_deal(seed, 0))
    ussr = [parse_setup(nm, base, ts.Player.USSR) for nm in USSR_CELLS]
    us = [parse_setup(nm, base, ts.Player.US) for nm in US_CELLS]
    rows: List[Dict[str, Any]] = []
    out: List[ts.GameState] = []
    for w in worlds:
        d = world_deal(seed, w)
        b = dealt(d)
        i, j = w % len(ussr), w // len(ussr) % len(us)
        s = cell_start(b, ussr[i], us[j])
        s.rng_state = world_rng(d, seed, w)
        rows.append({"world": w, "deal": d, "ussr": USSR_CELLS[i], "us": US_CELLS[j],
                     "ussr_hand": hand(b, ts.Player.USSR), "us_hand": hand(b, ts.Player.US)})
        out.append(s)
    return rows, out


def seen(before: ts.GameState, w: Walk, side: ts.Player) -> Dict[str, Any]:
    """What a round did: the card that left the hand, the influence it changed as [country, US, USSR]
    changes, and [US, USSR] influence in WATCH after it."""
    ids = country_ids()
    gone = [c for c in hand_now(before, side) if w.st.get_card_location(c) != before.get_card_location(c)]
    u0, r0, u1, r1 = (influence(s, p) for s in (before, w.st) for p in (ts.Player.US, ts.Player.USSR))
    return {"card": w.card or (gone[0] if len(gone) == 1 else gone),
            "d": [[c, u1[c] - u0[c], r1[c] - r0[c]] for c in range(N_COUNTRIES) if u1[c] != u0[c] or r1[c] != r0[c]],
            "at": [[u1[ids[c]], r1[ids[c]]] for c in WATCH],
            "defcon": int(w.st.defcon), "vp": int(w.st.victory_points),
            "milops": [int(w.st.ussr_mil_ops), int(w.st.us_mil_ops)]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("ussr", "us", "headline"))
    ap.add_argument("--model", required=True, help="a .pt checkpoint or its .onnx export (a searched player needs the .pt)")
    ap.add_argument("--worlds", type=int, default=48000)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=128, help="worlds per batch")
    ap.add_argument("--player", default="", help="a load_agent spec, {MODEL} for --model: its choice is arm `player`")
    ap.add_argument("--player-every", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.player and a.stage == "headline":
        ap.error("--player is for the action-round stages")
    k, n = (int(x) for x in a.part.split("/"))
    logits_fn, feats = load_policy(a.model)
    player: Optional[BatchSelector] = None
    if a.player:
        agent = load_agent(a.player.replace("{MODEL}", a.model), device="cpu")
        if not isinstance(agent, BatchSelector):
            raise ValueError(f"{a.player!r} does not decide a batch of positions")
        reseed = getattr(agent, "reseed", None)
        if reseed is not None:
            reseed(a.seed * 1000 + k)
        player = agent

    def act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return np.asarray(logits_fn(obs, masks)).argmax(axis=1).astype(np.int32)

    t0 = time.time()
    mine = [w for w in range(a.worlds) if w % n == k - 1]
    res: List[Dict[str, Any]] = []
    games = 0
    for lo in range(0, len(mine), a.chunk):
        rows, starts = starts_of(mine[lo:lo + a.chunk], a.seed)
        ends: List[Tuple[Dict[str, Any], ts.GameState]] = []  # (where the score goes, the state to finish)
        if a.stage == "headline":
            for side, key in ((ts.Player.USSR, "ussr"), (ts.Player.US, "us")):
                at = [(i, c) for i, r in enumerate(rows) for c in [0] + list(r[key + "_hand"])]
                # the choice of a headline is simultaneous: what the engine offers either side is its own hand
                sts = [starts[i].clone() for i, _ in at]
                legal = [c == 0 or c != UN_INTERVENTION for _, c in at]
                at, sts = [x for x, ok in zip(at, legal) if ok], [s for s, ok in zip(sts, legal) if ok]
                for (i, c), hl, s in zip(at, play_headlines(sts, logits_fn, feats, side, [c for _, c in at]), sts):
                    arm: Dict[str, Any] = {"hl": hl}
                    rows[i].setdefault(key + "_arms", {})[str(c) if c else "net"] = arm
                    ends.append((arm, s))
        else:
            for r, hl in zip(rows, play_headlines(starts, logits_fn, feats)):
                r["hl"] = hl
            side, arms = (ts.Player.USSR, USSR_ARMS) if a.stage == "ussr" else (ts.Player.US, US_ARMS)
            keep = [i for i, s in enumerate(starts) if in_round(s, ts.Player.USSR)]
            if a.stage == "us":
                opened = play_ar([(starts[i], OPENINGS[rows[i]["world"] // 12 % 3][1]) for i in keep],
                                 ts.Player.USSR, logits_fn, feats)
                was, keep = keep, []
                for i, w in zip(was, opened):
                    if w is not None and in_round(w.st, side):
                        rows[i]["opening"] = {"arm": OPENINGS[rows[i]["world"] // 12 % 3][0],
                                              **seen(starts[i], w, ts.Player.USSR)}
                        starts[i] = w.st
                        keep.append(i)
            jobs = [(i, nm) for i in keep for nm in arms]
            for (i, nm), w in zip(jobs, play_ar([(starts[i], arms[nm]) for i, nm in jobs], side, logits_fn, feats)):
                if w is not None:
                    arm = seen(starts[i], w, side)
                    rows[i].setdefault("arms", {})[nm] = arm
                    ends.append((arm, w.st))
            ask = [i for i in keep if player is not None and rows[i]["world"] // 36 % a.player_every == 0]
            if ask and player is not None:
                for i, w in zip(ask, play_player([starts[i] for i in ask], side, player, logits_fn, feats)):
                    arm = seen(starts[i], w, side)
                    rows[i]["arms"]["player"] = arm
                    ends.append((arm, w.st))
            for i in keep:
                rows[i]["defcon"], rows[i]["vp"] = int(starts[i].defcon), int(starts[i].victory_points)
        states = [s for _, s in ends]
        scores = play_safe(states, [ts.Player.US] * len(states), [NO_KEY] * len(states), act, a.seed, features=feats)
        for (arm, _), x in zip(ends, scores):
            arm["s"] = round(2 * x)
        games += len(states)
        res.extend(rows)
        print(f"[{min(lo + a.chunk, len(mine))}/{len(mine)} worlds] {games} games, {time.time() - t0:.0f}s",
              file=sys.stderr, flush=True)
    write_jsonl(a.out, res)
    with open(a.out + ".meta.json", "w") as f:
        json.dump({"schema": 1, "stage": a.stage, "model": os.path.basename(a.model), "model_sha256": sha256_file(a.model),
                   "player": a.player or None, "player_every": a.player_every, "deal": RANDOM, "swaps": [],
                   "ussr": list(USSR_CELLS), "us": list(US_CELLS), "watch": list(WATCH), "net": None,
                   "worlds": a.worlds, "part": a.part, "seed": a.seed, "rows": len(res), "games": games,
                   "wall_s": round(time.time() - t0, 1)}, f, indent=1)
    return 0


UN_INTERVENTION = next(c for c in range(1, 111) if ts.CardData.get_card_name(c) == "UN Intervention")

if __name__ == "__main__":
    sys.exit(main())
