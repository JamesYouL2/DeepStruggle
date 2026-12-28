#!/usr/bin/env python3
"""General Twilight Struggle advice priced by playouts: Sankt's posts, Aragorn's battleground values and
twilightstrategy.com, over positions of one network's own games.

World w is a random deal played out greedily by the network on both sides (the *base* game, setups its
own). A stage takes positions of it -- starts of a side's action round, as the game had them, hidden
cards and dice included -- forces one move per arm there and finishes greedily; the base game's result is
the arm `net`. Nothing an arm forces looks at the hidden cards, so the mean over positions is fair.

  card     one card, one position: its Event, its Ops, or spaced. The cards of FOCUS (always or never the
           Event, Sankt) once per game and holder, those of SPACE_FOCUS where they may be spaced (humans and
           Ames space them at different rates), and two other cards.
  space    one position a side: an opponent's event spaced, an own or neutral card spaced, no spacing now.
  style    whole games under a spacing rule for one side: `STYLES`.
  hold     the last action round of a turn: each card of the hand played, the others held. The USSR's of
           turn 2 (what to take through the turn-3 reshuffle), and one other a side.
  decards  deals with Decolonization or De-Stalinization in the US's first hand: held through turn 2,
           or spaced on turn 1.
  bg       one battleground given to either side at the start of a turn (its stability, the other side's
           influence gone), and VP moved by 2 either way in the same position: an exchange rate.
  nonbg    a point in an access country, influence in battlegrounds only, a coup on a 2-stability
           non-battleground against one on a battleground.
  bgcoup   the first action round of turns 2-10 at DEFCON 3 or more: a battleground coup now, no coup this round, no coup
           this turn.

  python tools/scripts/general_claims.py card --model <r185.pt> --worlds 24000 --part 1/40 --out part.jsonl.gz
Pool the parts with `setup_deal_matrix.py pool`. A row is one position (or one deal) with its arms: `s` is
2 for a US win, 1 a draw, 0 a USSR win.
"""
import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import ts_engine as ts

from ai.eval.paired_playouts import decider, play_safe
from bindings.action_encoder import ActionEncoder
from tools.lib.corpus_driver import load_policy
from tools.lib.jsonl import sha256_file, write_jsonl
from tools.scripts.setup_deal_matrix import (CHINA, N_COUNTRIES, NO_KEY, RANDOM, card_ids, country_ids, dealt, hand,
                                             influence, world_deal, world_rng)
from tools.scripts.turn1_moves import COUP, EVENT, INFLUENCE, SPACE, Arm, Walk, hand_now, play_ar

US, USSR = ts.Player.US, ts.Player.USSR
REALIGN = ActionEncoder.PLAY_MODE_OFFSET + int(ts.Resolution.OPS_REALIGN)
OPS = (INFLUENCE, COUP, REALIGN)
INFO = {c: ts.CardData.get_card_info(c) for c in range(1, 111)}
LAND = {c: ts.MapData.get_country_info(c) for c in range(N_COUNTRIES)}
BATTLEGROUNDS = tuple(c for c in LAND if LAND[c]["battleground"])
#: always the Event, never the Event, and the ones the post argues about (Sankt)
FOCUS = ("Captured Nazi Scientist", "Grain Sales to Soviets", "Aldrich Ames Remix", "Formosan Resolution", "Comecon",
         "NORAD", "Flower Power", "NATO", "US/Japan Mutual Defense Pact", "The Voice of America")
#: Cards each side spaces in more than half of its plays of them (headlines included): the human corpus
#: (255 games, at least 10 plays) and Ames's 8,192 self-play games (research/log/per_checkpoint). None is
#: the side's own or neutral.
SPACED: Dict[str, Dict[ts.Player, Tuple[str, ...]]] = {
    "human": {US: ("The Reformer", "Decolonization", "De-Stalinization", "Quagmire", "“We Will Bury You”",
                   "Pershing II Deployed", "Liberation Theology", "Socialist Governments"),
              USSR: ("Tear Down this Wall", "The Voice of America", "Grain Sales to Soviets",
                     "Soviets Shoot Down KAL-007", "NORAD", "Bear Trap")},
    "ames": {US: ("Decolonization", "The Reformer", "“We Will Bury You”", "Liberation Theology", "Pershing II Deployed",
                  "Quagmire", "De-Stalinization", "OPEC", "Fidel"),
             USSR: ("Grain Sales to Soviets", "The Voice of America", "Tear Down this Wall", "Soviets Shoot Down KAL-007",
                    "Colonial Rear Guards", "Camp David Accords", "Duck and Cover")}}
#: the opponent's cards humans and Ames space at rates at least 15 points apart, by who holds them
SPACE_FOCUS = {US: ("De-Stalinization", "Fidel", "Willy Brandt", "Muslim Revolution", "Liberation Theology"),
               USSR: ("NORAD", "Bear Trap", "Nuclear Subs", "Camp David Accords", "Nixon Plays the China Card",
                      "Colonial Rear Guards", "Grain Sales to Soviets")}
#: events that lower DEFCON or give their side Ops: at DEFCON 2 their holder spaces them to stay alive, so no
#: spacing rule takes that away (without this "never" lost two thirds of the USSR's games to DEFCON)
DANGER = ("Duck and Cover", "“We Will Bury You”", "Soviets Shoot Down KAL-007", "CIA Created", "“Lone Gunman”",
          "Grain Sales to Soviets", "Ortega Elected in Nicaragua", "Star Wars", "Tear Down this Wall", "Glasnost", "Che",
          "Five Year Plan")
DECARDS = ("Decolonization", "De-Stalinization")
#: countries a single point is worth for the access, by side, and the last turn it is asked in
ACCESS = {US: (("Malaysia", 3), ("Afghanistan", 3), ("Lebanon", 3), ("Jordan", 5), ("Costa Rica", 5), ("Cameroon", 6),
               ("Botswana", 6), ("Colombia", 4)),
          USSR: (("Afghanistan", 3), ("Lebanon", 3), ("Spain/Portugal", 7), ("Tunisia", 6), ("Sudan", 6), ("Costa Rica", 6))}
#: the spacing rules `style` plays ("foe_only" is what the R185 network does unasked: 64 of 64 games the same)
STYLES = ("never", "asap_foe", "human", "ames")
Rng = random.Random


def key_of(side: ts.Player) -> str:
    return "us" if side == US else "ussr"


def friendly(card: int, side: ts.Player) -> bool:
    """`card`'s event is `side`'s or neutral."""
    return INFO[card]["side"] in ("NONE", "US" if side == US else "USSR")


def is_round_start(st: ts.GameState) -> bool:
    c = st.ctx()
    return (st.current_phase == ts.Phase.ACTION_ROUND and c.decision_type == ts.DecisionType.SELECT_CARD
            and c.resolving_card == 0 and decider(st) == st.phasing_player)


@dataclass
class Snap:
    """The start of an action round in base game `world`."""
    world: int
    st: ts.GameState
    side: ts.Player
    held: List[int]

    def row(self) -> Dict[str, Any]:
        s = self.st
        return {"world": self.world, "side": key_of(self.side), "turn": int(s.turn), "ar": int(s.action_round),
                "vp": int(s.victory_points), "defcon": int(s.defcon), "hand": self.held,
                "space": [int(s.us_space_track), int(s.ussr_space_track)],
                "bg": [[c for c in BATTLEGROUNDS if ts.Scoring.is_controlled_by(s, c, p)] for p in (US, USSR)]}


@dataclass
class Recorder:
    """A `Watch` that keeps every action-round start of the base games."""
    worlds: Sequence[int]
    snaps: Dict[int, List[Snap]] = field(default_factory=dict)

    def wants(self, i: int) -> bool:
        return True

    def steer(self, i: int, st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if is_round_start(st):
            held = [int(a) + 1 for a in np.flatnonzero(mask[:110])]
            if held:
                self.snaps.setdefault(i, []).append(Snap(self.worlds[i], st.clone(), decider(st), held))
        return mask

    def seen(self, i: int, st: ts.GameState, action: int) -> None:
        return None


Rule = Callable[[ts.GameState, np.ndarray], np.ndarray]


@dataclass
class Rules:
    """A `Watch` that narrows a row's mask by its rule (None: free); a rule that leaves nothing legal
    is not applied."""
    rules: Sequence[Optional[Rule]]

    def wants(self, i: int) -> bool:
        return self.rules[i] is not None

    def steer(self, i: int, st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        rule = self.rules[i]
        if rule is None:
            return mask
        out = rule(st, mask)
        return out if out.any() else mask

    def seen(self, i: int, st: ts.GameState, action: int) -> None:
        return None


def spaceable(st: ts.GameState, side: ts.Player, cards: Sequence[int]) -> List[int]:
    """Of `cards`, those `side` may space now, one attempt a turn (the second attempt of the track's
    own bonus is left to the network)."""
    if st.get_space_turns_used(side):
        return []
    box = int(st.us_space_track if side == US else st.ussr_space_track) + 1
    if box > 8:
        return []
    need = int(ts.space_box_info(box)["min_ops"])
    return [c for c in cards if c != CHINA and not INFO[c]["is_scoring"]
            and ts.Operations.get_effective_ops(st, c, side) >= need]


def space_rule(style: str, side: ts.Player) -> Rule:
    """never: no spacing. foe_only: only opponent events are spaced, when the network likes. asap_foe:
    an opponent event is spaced every turn, from the second action round on, while the hand has one.
    asap_any: so is an own or neutral card when it has none (Captured Nazi Scientist aside, by its Ops).
    human, ames: a card of that list of SPACED is spaced whenever it is played and may be, no other is.
    At DEFCON 2 the other side's cards of DANGER stay the network's to space or not, under every rule."""
    due: Dict[str, int] = {"card": 0}
    listed = {card_ids()[nm] for nm in SPACED[style][side]} if style in SPACED else None
    danger = {card_ids()[nm] for nm in DANGER}

    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if decider(st) != side or st.current_phase != ts.Phase.ACTION_ROUND:
            return mask
        c, out = st.ctx(), mask.copy()
        if is_round_start(st):
            due["card"] = 0
            if style.startswith("asap") and st.action_round >= 2:
                can = spaceable(st, side, [int(a) + 1 for a in np.flatnonzero(mask[:110])])
                foe = [x for x in can if not friendly(x, side)]
                pick = foe or (can if style == "asap_any" else [])
                if pick:
                    out[:] = 0
                    out[[x - 1 for x in pick]] = 1
                    due["card"] = 1
        elif c.decision_type == ts.DecisionType.SELECT_PLAY_MODE and mask[SPACE]:
            card = int(c.pending_op_card)
            if st.defcon <= 2 and card in danger and not friendly(card, side) and not (listed and card in listed):
                return mask
            if listed is not None:
                keep = card in listed
                out[:] = out * 0 if keep else out
                out[SPACE] = int(keep)
            elif style == "never" or (style == "foe_only" and card and friendly(card, side)):
                out[SPACE] = 0
            elif due["card"]:
                out[:] = 0
                out[SPACE] = 1
        return out
    return rule


def hold_rule(card: int) -> Rule:
    """The US keeps `card` through turn 2 while it can play anything else."""
    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if st.turn > 2 or decider(st) != US or st.ctx().decision_type != ts.DecisionType.SELECT_CARD or st.ctx().resolving_card:
            return mask
        out = mask.copy()
        out[card - 1] = 0
        return out
    return rule


def space_card_rule(card: int) -> Rule:
    """The US does not headline `card`, and spaces it on turn 1 as soon as it may."""
    due: Dict[str, int] = {"card": 0}

    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if st.turn > 1 or decider(st) != US:
            return mask
        c, out = st.ctx(), mask.copy()
        if st.current_phase == ts.Phase.HEADLINE and c.decision_type == ts.DecisionType.SELECT_CARD and not c.resolving_card:
            out[card - 1] = 0
        elif is_round_start(st):
            due["card"] = int(bool(mask[card - 1]) and bool(spaceable(st, US, [card])))
            if due["card"]:
                out[:] = 0
                out[card - 1] = 1
        elif due["card"] and c.decision_type == ts.DecisionType.SELECT_PLAY_MODE and mask[SPACE]:
            out[:] = 0
            out[SPACE] = 1
        return out
    return rule


def no_coup_rule(side: ts.Player, turn: int) -> Rule:
    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if st.turn != turn or decider(st) != side or st.current_phase != ts.Phase.ACTION_ROUND:
            return mask
        if st.ctx().decision_type not in (ts.DecisionType.SELECT_PLAY_MODE, ts.DecisionType.SELECT_OP_MODE):
            return mask
        out = mask.copy()
        out[COUP] = 0
        return out
    return rule


# ----------------------------------------------------------------- the positions and arms of a stage

Job = Tuple[Dict[str, Any], Snap, str, Arm, Optional[Rule]]
Picked = Tuple[Dict[str, Any], Snap, Dict[str, Arm]]


def ops_cards(held: Sequence[int]) -> List[int]:
    return [c for c in held if c != CHINA and not INFO[c]["is_scoring"]]


def card_arms(card: int, side: ts.Player) -> Dict[str, Arm]:
    arms = {"ops": Arm(only=card, modes=OPS), "space": Arm(only=card, mode=SPACE)}
    if friendly(card, side):
        arms["event"] = Arm(only=card, mode=EVENT)
    return arms


def pick_card(snaps: List[Snap], rng: Rng) -> List[Picked]:
    ids, out = card_ids(), []
    for nm in FOCUS:
        for side in (US, USSR):
            at = [s for s in snaps if s.side == side and ids[nm] in s.held]
            if at and friendly(ids[nm], side):
                s = rng.choice(at)
                out.append(({"card": ids[nm], "focus": 1}, s, card_arms(ids[nm], side)))
    for side, names in SPACE_FOCUS.items():
        for nm in names:
            at = [s for s in snaps if s.side == side and ids[nm] in s.held and spaceable(s.st, side, [ids[nm]])]
            if at:
                out.append(({"card": ids[nm], "focus": 2}, rng.choice(at), card_arms(ids[nm], side)))
    for s in rng.sample(snaps, min(2, len(snaps))):
        cards = ops_cards(s.held)
        if cards:
            c = rng.choice(cards)
            out.append(({"card": c, "focus": 0}, s, card_arms(c, s.side)))
    return out


def pick_space(snaps: List[Snap], rng: Rng) -> List[Picked]:
    out: List[Picked] = []
    for side in (US, USSR):
        at = [s for s in snaps if s.side == side and spaceable(s.st, side, s.held)]
        if at:
            s = rng.choice(at)
            out.append(({}, s, {"foe": Arm("foe", SPACE), "own": Arm("own", SPACE), "none": Arm(ban=(SPACE,))}))
    return out


def pick_hold(snaps: List[Snap], rng: Rng) -> List[Picked]:
    last: Dict[Tuple[int, ts.Player], Snap] = {(int(s.st.turn), s.side): s for s in snaps}  # the turn's last round
    ok = [s for s in last.values() if s.st.turn < 10 and len(ops_cards(s.held)) >= 2
          and not any(INFO[c]["is_scoring"] for c in s.held)]
    t2 = [s for s in ok if s.st.turn == 2 and s.side == USSR]
    rest = [s for s in ok if s not in t2]
    out: List[Picked] = []
    for s in t2 + [rng.choice(x) for x in ([s for s in rest if s.side == p] for p in (US, USSR)) if x]:
        out.append(({}, s, {str(c): Arm(only=c) for c in ops_cards(s.held)}))
    return out


def pick_nonbg(snaps: List[Snap], rng: Rng) -> List[Picked]:
    ids, out = country_ids(), []
    bgs = frozenset(BATTLEGROUNDS)
    for side in (US, USSR):
        name, until = rng.choice(ACCESS[side])
        at = [s for s in snaps if s.side == side and s.st.turn <= until and not influence(s.st, side)[ids[name]]]
        if at:
            out.append(({"access": name}, rng.choice(at), {"point": Arm(mode=INFLUENCE, points=((name, 1),)),
                                                           "bg_only": Arm(mode=INFLUENCE, targets=bgs), "inf": Arm(mode=INFLUENCE)}))
        foe = USSR if side == US else US
        at = []
        for s in snaps:
            if s.side == side and s.st.defcon > 1:
                theirs = influence(s.st, foe)
                if any(theirs[c] and LAND[c]["stability"] == 2 and not LAND[c]["battleground"] for c in LAND):
                    at.append(s)
        if at:
            s = rng.choice(at)
            soft = frozenset(c for c in LAND if LAND[c]["stability"] == 2 and not LAND[c]["battleground"])
            out.append(({"access": None}, s, {"coup_soft": Arm(mode=COUP, targets=soft), "coup_bg": Arm(mode=COUP, targets=bgs),
                                              "bg_only": Arm(mode=INFLUENCE, targets=bgs)}))
    return out


def pick_bgcoup(snaps: List[Snap], rng: Rng) -> List[Picked]:
    out: List[Picked] = []
    for side in (US, USSR):
        at = [s for s in snaps if s.side == side and s.st.action_round == 1 and s.st.turn >= 2 and s.st.defcon >= 3]
        if at:
            out.append(({}, rng.choice(at), {"coup": Arm(mode=COUP, targets=frozenset(BATTLEGROUNDS)),
                                             "wait": Arm(ban=(COUP,)), "never": Arm(ban=(COUP,))}))
    return out


PICK: Dict[str, Callable[[List[Snap], Rng], List[Picked]]] = {
    "card": pick_card, "space": pick_space, "hold": pick_hold, "nonbg": pick_nonbg, "bgcoup": pick_bgcoup}


def bg_states(snaps: List[Snap], rng: Rng) -> List[Tuple[Dict[str, Any], Snap, Dict[str, ts.GameState]]]:
    """One start of a turn (the USSR's first action round) in each of turns 1-3, 4-7 and 8-10."""
    out = []
    for lo, hi in ((1, 3), (4, 7), (8, 10)):
        at = [s for s in snaps if s.side == USSR and s.st.action_round == 1 and lo <= s.st.turn <= hi
              and abs(s.st.victory_points) <= 17]
        if not at:
            continue
        s, b = rng.choice(at), rng.choice(BATTLEGROUNDS)
        arms: Dict[str, ts.GameState] = {}
        for nm, us, ussr in (("us", 1, 0), ("ussr", 0, 1), ("empty", 0, 0)):
            t = s.st.clone()
            k = int(LAND[b]["stability"])
            t.set_country(b, us * k, ussr * k)
            arms[nm] = t
        for nm, d in (("vp_us", 2), ("vp_ussr", -2)):
            t = s.st.clone()
            t.victory_points = int(t.victory_points) + d
            arms[nm] = t
        cs = s.st.get_country(b)
        out.append(({"country": b, "was": [int(cs.us_influence), int(cs.ussr_influence)]}, s, arms))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=(*PICK, "bg", "style", "decards"))
    ap.add_argument("--model", required=True, help="a .pt checkpoint or its .onnx export")
    ap.add_argument("--worlds", type=int, default=24000)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--seed", type=int, default=1, help="not the turn-1 runs' deals (seed 0)")
    ap.add_argument("--chunk", type=int, default=96, help="base games per batch")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    k, n = (int(x) for x in a.part.split("/"))
    logits_fn, feats = load_policy(a.model)

    def act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return np.asarray(logits_fn(obs, masks)).argmax(axis=1).astype(np.int32)

    def finish(states: List[ts.GameState], watch: Any = None) -> List[int]:
        if not states:
            return []
        got = play_safe(states, [US] * len(states), [NO_KEY] * len(states), act, a.seed, features=feats, watch=watch)
        return [round(2 * x) for x in got]

    t0 = time.time()
    mine = [w for w in range(a.worlds) if w % n == k - 1]
    ids = card_ids()
    if a.stage == "decards":  # only the deals the question arises in
        mine = [w for w in mine if any(ids[c] in hand(dealt(world_deal(a.seed, w)), US) for c in DECARDS)]
    res: List[Dict[str, Any]] = []
    games = 0
    for lo in range(0, len(mine), a.chunk):
        batch = mine[lo:lo + a.chunk]
        starts = []
        for w in batch:
            s = dealt(world_deal(a.seed, w))
            s.rng_state = world_rng(world_deal(a.seed, w), a.seed, w)
            starts.append(s)
        ends: List[Tuple[Dict[str, Any], str, ts.GameState, Optional[Rule]]] = []
        if a.stage in ("style", "decards"):
            base = finish(starts)
            for w, s, b in zip(batch, starts, base):
                row: Dict[str, Any] = {"world": w, "arms": {"net": b}}
                res.append(row)
                if a.stage == "style":
                    rules = [(f"{key_of(p)}_{nm}", space_rule(nm, p)) for p in (US, USSR) for nm in STYLES]
                else:
                    held = [c for c in DECARDS if ids[c] in hand(s, US)]
                    row["held"] = [ids[c] for c in held]
                    rules = [(f"{nm}_{ids[c]}", f(ids[c])) for c in held for nm, f in (("hold", hold_rule), ("space", space_card_rule))]
                ends += [(row, nm, s.clone(), rule) for nm, rule in rules]
        else:
            rec = Recorder(batch)
            base = finish(starts, rec)
            jobs: List[Tuple[Dict[str, Any], Snap, str, Arm]] = []
            for i, w in enumerate(batch):
                rng = Rng(f"{a.stage}:{a.seed}:{w}")
                snaps = rec.snaps.get(i, [])
                if a.stage == "bg":
                    for extra, s, states in bg_states(snaps, rng):
                        row = {**s.row(), **extra, "arms": {"net": base[i]}}
                        res.append(row)
                        ends += [(row, nm, t, None) for nm, t in states.items()]
                    continue
                for extra, s, arms in PICK[a.stage](snaps, rng):
                    row = {**s.row(), **extra, "arms": {"net": base[i]}}
                    res.append(row)
                    jobs += [(row, s, nm, arm) for nm, arm in arms.items()]
            for side in (US, USSR):
                js = [j for j in jobs if j[1].side == side]
                for (row, s, nm, _), walk in zip(js, play_ar([(j[1].st, j[3]) for j in js], side, logits_fn, feats)):
                    if walk is not None:
                        ends.append((row, nm, walk.st, no_coup_rule(side, int(s.st.turn)) if nm == "never" else None))
                        row.setdefault("did", {})[nm] = did(s, walk)
        rules_of = [r for _, _, _, r in ends]
        scores = finish([s for _, _, s, _ in ends], Rules(rules_of) if any(r is not None for r in rules_of) else None)
        for (row, nm, _, _), x in zip(ends, scores):
            row["arms"][nm] = x
        games += len(starts) + len(ends)
        print(f"[{lo + len(batch)}/{len(mine)} deals] {games} games, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    write_jsonl(a.out, res)
    with open(a.out + ".meta.json", "w") as f:
        json.dump({"schema": 1, "stage": a.stage, "model": os.path.basename(a.model), "model_sha256": sha256_file(a.model),
                   "player": None, "deal": RANDOM, "swaps": [], "ussr": None, "us": None, "net": None, "worlds": a.worlds,
                   "part": a.part, "seed": a.seed, "rows": len(res), "games": games, "wall_s": round(time.time() - t0, 1)},
                  f, indent=1)
    return 0


def did(s: Snap, w: Walk) -> List[Any]:
    """The card a round used, and the countries it changed as [country, US, USSR] changes."""
    gone = [c for c in hand_now(s.st, s.side) if w.st.get_card_location(c) != s.st.get_card_location(c)]
    u0, r0, u1, r1 = (influence(x, p) for x in (s.st, w.st) for p in (US, USSR))
    return [w.card or (gone[0] if gone else 0),
            [[c, u1[c] - u0[c], r1[c] - r0[c]] for c in range(N_COUNTRIES) if u1[c] != u0[c] or r1[c] != r0[c]]]


if __name__ == "__main__":
    sys.exit(main())
