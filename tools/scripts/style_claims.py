#!/usr/bin/env python3
"""What strong players say Ames does wrong, priced by playouts: jamming (breaking control) against a
defender that always answers, not defending, position over victory points, scoring cards, and whether a
plain attack on Europe beats it.

As in general_claims.py: world w is a random deal played out greedily by the network on both sides (the
*base* game, arm `net`), a stage takes positions of it -- starts of a side's action round, hidden cards
and dice included -- forces something per arm and finishes greedily. No arm looks at hidden cards or at
the dice to come.

  defend   a *jam*: Ops influence that took a country out of the other side's control. From the start of
           the jammer's round: `nojam` (that round's Ops kept out of every country the other side
           controls), and both lines again with a defender that for the rest of the game retakes every
           battleground it loses, whenever a card it holds pays for it (`net_stub`, `nojam_stub`). From
           the defender's next round: `retake` (control restored now) and `ignore` (nothing placed there
           this round). Net minus nojam is what the jam earns; net_stub minus nojam_stub, what it earns
           against the stubborn defender.
  vpnow    the card that scores the most victory points this round (an own or neutral event without a die
           roll, or a scoring card) against the network's best influence or coup with another card.
  europe   whole games in which one side also puts a round's Ops a turn (or two rounds') into the
           battlegrounds of Europe it does not control; the same in Asia as the control.
  guard    a battleground held by exactly its stability that the other side can reach: 1 or 2 points
           added now, against the round's influence spent elsewhere.
  scoring  a scoring card in hand with rounds to spare: played now, not this round, or at the last
           round it can be (the rules allow no holding past the turn).
  blockade the USSR's Blockade on turns 1 and 2: the event now, its Op now, or kept for the turn; and the US holding
           a card of FODDER (3 Ops, the USSR's event) with Blockade still to come: kept to be discarded to it
           through turn 2, used now, or spaced now.
  round2   turn 1, action rounds 2 and 3 of both sides, from the setups of turn1_moves.py.

  python tools/scripts/style_claims.py defend --model <r185.pt> --worlds 60000 --part 1/20 --out part.jsonl.gz
Pool the parts with `setup_deal_matrix.py pool`. `s` of an arm is 2 for a US win, 1 a draw, 0 a USSR win.
"""
import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
import ts_engine as ts

from ai.eval.paired_playouts import decider, play_safe
from tools.lib.corpus_driver import LogitsFn, load_policy
from tools.lib.jsonl import sha256_file, write_jsonl
from tools.scripts.general_claims import (BATTLEGROUNDS, INFO, LAND, OPS, US, USSR, Recorder, Rng, Rule, Rules, Snap, did,
                                          friendly, is_round_start, key_of, ops_cards)
from tools.scripts.setup_deal_matrix import (NODE, NO_KEY, RANDOM, card_ids, dealt, influence, world_deal,
                                             world_rng)
from tools.scripts.turn1_moves import (CONTROL, COUP, EVENT, INFLUENCE, SPACE, Arm, Walk, play_ar, play_headlines,
                                       starts_of)

#: events whose victory points hang on a die: which of a hand's events pays now must not be read off it
DICE = frozenset(("Arab-Israeli War", "Indo-Pakistani War", "Korean War", "Brush War", "Iran-Iraq War", "Olympic Games",
                  "Summit"))
EUROPE = tuple(c for c in BATTLEGROUNDS if LAND[c]["region"] == ts.Region.EUROPE)
ASIA = tuple(c for c in BATTLEGROUNDS if LAND[c]["region"] == ts.Region.ASIA)
#: the attacks of stage `europe`: battlegrounds, rounds a turn, first turn
PLANS: Dict[str, Tuple[Tuple[int, ...], int, int]] = {
    "eu1": (EUROPE, 1, 1), "eu2": (EUROPE, 2, 1), "eu_late": (EUROPE, 1, 7), "asia1": (ASIA, 1, 1)}


BLOCKADE = card_ids()["Blockade"]
#: USSR events of 3 Ops the US would like to throw away to Blockade
FODDER = tuple(card_ids()[nm] for nm in ("De Gaulle Leads France", "Suez Crisis", "Socialist Governments", "De-Stalinization"))
WEST_GERMANY = next(c for c in LAND if LAND[c]["name"] == "West Germany")


def put(name: str) -> Arm:
    return Arm(mode=INFLUENCE, points=((name, CONTROL),))


def hit(name: str) -> Arm:
    return Arm(mode=COUP, points=((name, 1),))


ROUND2: Dict[ts.Player, Dict[str, Arm]] = {
    USSR: {**{f"inf_{c}": put(c) for c in ("Thailand", "Pakistan", "Iraq", "South Korea", "France", "Italy", "Egypt")},
           "afghanistan": Arm(mode=INFLUENCE, points=(("Afghanistan", 1),)),
           **{f"coup_{c}": hit(c) for c in ("Iran", "Italy", "Pakistan")},
           "inf": Arm(mode=INFLUENCE), "coup": Arm(mode=COUP), "space": Arm("foe", SPACE)},
    US: {**{f"inf_{c}": put(c) for c in ("Thailand", "Pakistan", "Iran", "South Korea", "France", "Italy", "Egypt")},
         "malaysia": Arm(mode=INFLUENCE, points=(("Malaysia", 1),)),
         **{f"coup_{c}": hit(c) for c in ("Iran", "Vietnam", "Thailand")},
         "inf": Arm(mode=INFLUENCE), "coup": Arm(mode=COUP), "space": Arm("foe", SPACE)}}


def other(side: ts.Player) -> ts.Player:
    return USSR if side == US else US


def ops_point(st: ts.GameState) -> bool:
    """The choice of a country for an Ops point of influence in an action round (no event's, no coup's)."""
    c = st.ctx()
    return (st.current_phase == ts.Phase.ACTION_ROUND and c.decision_type == ts.DecisionType.POINT_NODE
            and c.resolving_card == 0 and c.op_mode == ts.OpMode.INFLUENCE)


def controlled(st: ts.GameState, side: ts.Player, among: Sequence[int]) -> Set[int]:
    return {c for c in among if ts.Scoring.is_controlled_by(st, c, side)}


def price(st: ts.GameState, side: ts.Player, c: int) -> int:
    """The Ops `side` needs to control `c` by influence (a point into the other side's control costs 2)."""
    here, k = st.get_country(c), int(LAND[c]["stability"])
    own, foe = int(here.us_influence), int(here.ussr_influence)
    if side == USSR:
        own, foe = foe, own
    ops = 0
    while own < k or own - foe < k:
        ops += 2 if foe >= k and foe - own >= k else 1
        own += 1
    return ops


def reachable(st: ts.GameState, side: ts.Player, c: int) -> bool:
    mine = influence(st, side)
    return bool(mine[c] or LAND[c]["superpower_adjacent"] == ("US" if side == US else "USSR")
                or any(mine[n] for n in LAND[c]["neighbors"]))


def rounds_left(st: ts.GameState) -> int:
    """The action rounds a side has left in the turn, this one included (the space track's eighth not counted)."""
    return (6 if st.turn <= 3 else 7) - int(st.action_round) + 1


def to_spend(st: ts.GameState, side: ts.Player, held: Sequence[int]) -> List[int]:
    """The cards a rule may make `side` use for Ops now: none while the scoring cards in hand need the
    turn's last rounds, and at DEFCON 2 no card with the other side's event."""
    if sum(bool(INFO[c]["is_scoring"]) for c in held) >= rounds_left(st):
        return []
    return [c for c in ops_cards(held) if st.defcon > 2 or friendly(c, side)]


def only(mask: np.ndarray, keep: Sequence[int]) -> np.ndarray:
    out = np.zeros_like(mask)
    out[list(keep)] = mask[list(keep)]
    return out


def held_of(mask: np.ndarray) -> List[int]:
    return [int(a) + 1 for a in np.flatnonzero(mask[:110])]


# ------------------------------------------------------------------------------------- the rules

def both(*rules: Rule) -> Rule:
    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        for r in rules:
            got = r(st, mask)
            mask = got if got.any() else mask
        return mask
    return rule


def keep_out(side: ts.Player, turn: int, ar: int, country: Optional[int] = None) -> Rule:
    """`side`'s Ops influence of one action round stays out of `country`, or out of every country the
    other side controls."""
    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if (st.turn, st.action_round) != (turn, ar) or decider(st) != side or not ops_point(st):
            return mask
        out = mask.copy()
        out[[NODE + c for c in ([country] if country is not None else controlled(st, other(side), tuple(LAND)))]] = 0
        return out
    return rule


def ops_into(side: ts.Player, targets: Callable[[ts.GameState, List[int]], Tuple[List[int], List[int]]]) -> Rule:
    """At each of `side`'s action rounds `targets(state, hand)` names countries and the cards to use: the round
    is then one of those cards for influence, into those countries in that order while they take a point
    and `side` does not control them. No cards: the round is free."""
    due: List[int] = []

    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if st.current_phase != ts.Phase.ACTION_ROUND or decider(st) != side:
            return mask
        kind = st.ctx().decision_type
        if is_round_start(st):
            where, cards = targets(st, held_of(mask))
            due[:] = where if cards else []
            return only(mask, [c - 1 for c in cards]) if cards else mask
        if due and kind in (ts.DecisionType.SELECT_PLAY_MODE, ts.DecisionType.SELECT_OP_MODE):
            return only(mask, [INFLUENCE])
        if due and ops_point(st):
            open_ = [c for c in due if mask[NODE + c] and not ts.Scoring.is_controlled_by(st, c, side)]
            return only(mask, [NODE + open_[0]]) if open_ else mask
        return mask
    return rule


def stubborn(side: ts.Player, held: Set[int]) -> Rule:
    """`side` retakes a battleground it lost since the other side's last round began (`held`: its
    battlegrounds at the start), or earlier in the turn, as soon as one of its cards pays for all of it:
    Europe first, then the cheapest."""
    had: Dict[str, Any] = {"mine": set(held), "lost": set(), "turn": 0}

    def targets(st: ts.GameState, hand: List[int]) -> Tuple[List[int], List[int]]:
        now = controlled(st, side, BATTLEGROUNDS)
        if had["turn"] != st.turn:
            had["turn"], had["lost"] = int(st.turn), set()
        had["lost"] = (had["lost"] | had["mine"]) - now
        theirs = influence(st, other(side))
        cards = to_spend(st, side, hand)
        for c in sorted(had["lost"], key=lambda c: (c not in EUROPE, price(st, side, c), c)):
            pay = [x for x in cards if ts.Operations.get_effective_ops(st, x, side) >= price(st, side, c)]
            if theirs[c] and pay and reachable(st, side, c):
                return [c], pay
        return [], []

    inner = ops_into(side, targets)

    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if is_round_start(st) and decider(st) != side:
            had["mine"] = controlled(st, side, BATTLEGROUNDS)
        return inner(st, mask)
    return rule


def attack(side: ts.Player, where: Sequence[int], rounds: int, first: int) -> Rule:
    """`rounds` action rounds a turn, from turn `first` on, `side` puts a card's Ops into the battlegrounds of
    `where` it does not control: a card of 3 Ops or more when it has one, the cheapest target first."""
    done = {"turn": 0, "n": 0}

    def targets(st: ts.GameState, hand: List[int]) -> Tuple[List[int], List[int]]:
        if done["turn"] != st.turn:
            done["turn"], done["n"] = int(st.turn), 0
        if st.turn < first or done["n"] >= rounds:
            return [], []
        at = [c for c in where if not ts.Scoring.is_controlled_by(st, c, side) and reachable(st, side, c)]
        cards = to_spend(st, side, hand)
        cards = [c for c in cards if ts.Operations.get_effective_ops(st, c, side) >= 3] or cards
        if at and cards:
            done["n"] += 1
            return sorted(at, key=lambda c: (price(st, side, c), c)), cards
        return [], []
    return ops_into(side, targets)


def hold_scoring(side: ts.Player, card: int, turn: int, ar: int, last: bool) -> Rule:
    """`side` does not play scoring card `card` in round `ar` of `turn` -- or, `last`, in any round of the turn
    that leaves enough of them for the scoring cards it holds."""
    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        if st.turn != turn or decider(st) != side or not is_round_start(st) or (st.action_round != ar and not last):
            return mask
        if sum(bool(INFO[c]["is_scoring"]) for c in held_of(mask)) >= rounds_left(st):
            return mask
        out = mask.copy()
        out[card - 1] = 0
        return out
    return rule


def keep(side: ts.Player, card: int, last_turn: int, until_blockade: bool = False) -> Rule:
    """`side` does not choose `card`, in a headline or a round, through turn `last_turn` while it has another --
    or, `until_blockade`, until Blockade has been played (which both sides see). An event that asks for a card
    may take it."""
    def rule(st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        c = st.ctx()
        if st.turn > last_turn or decider(st) != side or c.decision_type != ts.DecisionType.SELECT_CARD or c.resolving_card:
            return mask
        if until_blockade and not blockade_to_come(st):
            return mask
        out = mask.copy()
        out[card - 1] = 0
        return out
    return rule


def blockade_to_come(st: ts.GameState) -> bool:
    return st.get_card_location(BLOCKADE) not in (ts.CardLocation.DISCARD_PILE, ts.CardLocation.REMOVED_FROM_GAME)


# ----------------------------------------------------------------- the positions and arms of a stage

#: one line to finish: its row, arm name, where it starts, the round to force there, and the rule after it
Line = Tuple[Dict[str, Any], str, Snap, Optional[Arm], Optional[Rule]]


def one_each(found: List[Any], in_europe: Callable[[Any], bool], rng: Rng) -> List[Any]:
    """One of `found` in Europe and one elsewhere, as far as there are."""
    return [rng.choice(x) for x in ([f for f in found if in_europe(f)], [f for f in found if not in_europe(f)]) if x]


def jams(snaps: List[Snap], side: ts.Player) -> List[Tuple[Snap, Snap, int, bool]]:
    """`side`'s jams of a game: the round's start, the defender's next, the country, and whether the defender
    controls it again when `side` next moves."""
    out = []
    foe = other(side)
    for i, (s, d) in enumerate(zip(snaps, snaps[1:])):
        if s.side != side or d.side != foe or s.st.turn != d.st.turn:
            continue
        lost = controlled(s.st, foe, BATTLEGROUNDS) - controlled(d.st, foe, BATTLEGROUNDS)
        a0, a1, b0, b1 = influence(s.st, side), influence(d.st, side), influence(s.st, foe), influence(d.st, foe)
        back = next((x for x in snaps[i + 2:] if x.side == side), None)
        for c in sorted(lost):
            if a1[c] > a0[c] and b1[c] == b0[c] and back is not None:
                out.append((s, d, c, ts.Scoring.is_controlled_by(back.st, c, foe)))
    return out


def pick_defend(snaps: List[Snap], base: int, rng: Rng) -> List[Line]:
    out: List[Line] = []
    for side in (US, USSR):
        for s, d, c, back in one_each(jams(snaps, side), lambda j: j[2] in EUROPE, rng):
            t, ar, foe = int(s.st.turn), int(s.st.action_round), other(side)
            row = {**s.row(), "country": c, "europe": c in EUROPE, "retook": back, "price": price(d.st, foe, c),
                   "def_hand": d.held, "arms": {"net": base}}
            mine = controlled(s.st, foe, BATTLEGROUNDS)
            quiet = keep_out(side, t, ar)
            out += [(row, "nojam", s, None, quiet), (row, "net_stub", s, None, stubborn(foe, mine)),
                    (row, "nojam_stub", s, None, both(quiet, stubborn(foe, mine))),
                    (row, "retake", d, Arm(mode=INFLUENCE, points=((LAND[c]["name"], CONTROL),)), None),
                    (row, "ignore", d, None, keep_out(foe, int(d.st.turn), int(d.st.action_round), c))]
    return out


def guardable(s: Snap) -> List[int]:
    """The battlegrounds `s.side` holds by exactly their stability and the other side can reach."""
    foe = other(s.side)
    mine, theirs = influence(s.st, s.side), influence(s.st, foe)
    return [c for c in BATTLEGROUNDS if ts.Scoring.is_controlled_by(s.st, c, s.side) and reachable(s.st, foe, c)
            and mine[c] - theirs[c] == int(LAND[c]["stability"])]


def pick_guard(snaps: List[Snap], base: int, rng: Rng) -> List[Line]:
    out: List[Line] = []
    for side in (US, USSR):
        for s, c in one_each([(s, c) for s in snaps if s.side == side for c in guardable(s)], lambda x: x[1] in EUROPE, rng):
            row = {**s.row(), "country": c, "europe": c in EUROPE, "arms": {"net": base}}
            away: FrozenSet[int] = frozenset(x for x in LAND if x != c)
            out += [(row, "away", s, Arm(mode=INFLUENCE, targets=away), None),
                    *[(row, f"plus{n}", s, Arm(mode=INFLUENCE, points=((LAND[c]["name"], n),)), None) for n in (1, 2)]]
    return out


def pick_scoring(snaps: List[Snap], base: int, rng: Rng) -> List[Line]:
    out: List[Line] = []
    for side in (US, USSR):
        at = [(s, c) for s in snaps if s.side == side for c in s.held if INFO[c]["is_scoring"]
              and rounds_left(s.st) > sum(bool(INFO[x]["is_scoring"]) for x in s.held)]
        if at:
            s, c = rng.choice(at)
            t, ar = int(s.st.turn), int(s.st.action_round)
            row = {**s.row(), "card": c, "arms": {"net": base}}
            out += [(row, "now", s, Arm(only=c), None), (row, "later", s, None, hold_scoring(side, c, t, ar, False)),
                    (row, "last", s, None, hold_scoring(side, c, t, ar, True))]
    return out


def pick_round2(snaps: List[Snap], base: int, rng: Rng) -> List[Line]:
    out: List[Line] = []
    for s in snaps:
        if s.st.turn == 1 and s.st.action_round in (2, 3):
            row = {**s.row(), "inf": [[c, u, r] for c, u, r in ((c, influence(s.st, US)[c], influence(s.st, USSR)[c])
                                                               for c in LAND) if u or r], "arms": {"net": base}}
            out += [(row, nm, s, arm, None) for nm, arm in ROUND2[s.side].items()]
    return out


def pick_blockade(snaps: List[Snap], base: int, rng: Rng) -> List[Line]:
    out: List[Line] = []
    for turn in (1, 2):
        at = [s for s in snaps if s.st.turn == turn]
        mine = [s for s in at if s.side == USSR and BLOCKADE in s.held]
        if mine:
            s = rng.choice(mine)
            foe = [c for c in INFO if ts.in_hand_of(s.st.get_card_location(c), US)]
            row = {**s.row(), "us_hand": foe, "wg": influence(s.st, US)[WEST_GERMANY], "arms": {"net": base}}
            out += [(row, "event", s, Arm(only=BLOCKADE, mode=EVENT), None), (row, "ops", s, Arm(only=BLOCKADE, modes=OPS), None),
                    (row, "keep", s, None, keep(USSR, BLOCKADE, turn))]
        first = next((s for s in at if s.side == US), None)
        fodder = [c for c in first.held if c in FODDER] if first is not None else []
        if first is not None and fodder and BLOCKADE not in first.held and blockade_to_come(first.st):
            c = rng.choice(fodder)
            row = {**first.row(), "card": c, "wg": influence(first.st, US)[WEST_GERMANY], "arms": {"net": base},
                   "ussr_has": bool(ts.in_hand_of(first.st.get_card_location(BLOCKADE), USSR))}
            out += [(row, "keep", first, None, keep(US, c, 2, True)), (row, "use", first, Arm(only=c), None),
                    (row, "space", first, Arm(only=c, mode=SPACE), None)]
    return out


PICK: Dict[str, Callable[[List[Snap], int, Rng], List[Line]]] = {
    "blockade": pick_blockade,
    "defend": pick_defend, "guard": pick_guard, "scoring": pick_scoring, "round2": pick_round2}


def paying(held: Sequence[int], side: ts.Player) -> List[int]:
    """The cards of a hand whose points now are certain: scoring cards, own and neutral events without a die."""
    return [c for c in held if INFO[c]["is_scoring"] or (c in ops_cards(held) and friendly(c, side) and INFO[c]["name"] not in DICE)]


def pick_vpnow(snaps: List[List[Snap]], base: Sequence[int], rngs: Sequence[Rng], logits_fn: LogitsFn,
               feats: int) -> List[Tuple[Dict[str, Any], str, Snap, Walk]]:
    """Per game and side one position at which some card of `paying` scores for its holder this round, of three
    looked at: the card that scores the most, already played, against Ops on the board."""
    out: List[Tuple[Dict[str, Any], str, Snap, Walk]] = []
    for side in (US, USSR):
        look = [(g, s) for g, ss in enumerate(snaps)
                for at in [[s for s in ss if s.side == side and paying(s.held, side) and ops_cards(s.held)]]
                for s in rngs[g].sample(at, min(3, len(at)))]
        tries = [(k, c) for k, (_, s) in enumerate(look) for c in paying(s.held, side)]
        jobs = [(look[k][1].st, Arm(only=c) if INFO[c]["is_scoring"] else Arm(only=c, mode=EVENT)) for k, c in tries]
        best: Dict[int, Tuple[int, int, Walk]] = {}
        for (k, c), w in zip(tries, play_ar(jobs, side, logits_fn, feats) if jobs else []):
            if w is not None:
                gain = (int(w.st.victory_points) - int(look[k][1].st.victory_points)) * (1 if side == US else -1)
                if gain > 0 and (k not in best or gain > best[k][0]):
                    best[k] = (gain, c, w)
        taken: Dict[int, int] = {}
        for k in best:
            taken.setdefault(look[k][0], k)  # a game's first of its (shuffled) looks that pays
        board = play_ar([(look[k][1].st, Arm(modes=(INFLUENCE, COUP))) for k in taken.values()], side, logits_fn,
                        feats) if taken else []
        for (g, k), b in zip(taken.items(), board):
            if b is None:
                continue
            gain, c, w = best[k]
            s = look[k][1]
            row = {**s.row(), "card": c, "gain": gain, "scoring": bool(INFO[c]["is_scoring"]), "board": b.card,
                   "seen": [x for x in INFO if INFO[x]["is_scoring"] and s.st.get_card_location(x) == ts.CardLocation.DISCARD_PILE],
                   "arms": {"net": base[g]}}
            out += [(row, "vp", s, w), (row, "board", s, b)]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=(*PICK, "vpnow", "europe"))
    ap.add_argument("--model", required=True, help="a .pt checkpoint or its .onnx export")
    ap.add_argument("--worlds", type=int, default=60000)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--seed", type=int, default=2, help="not the deals of the turn-1 (0) and general (1) runs")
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
    res: List[Dict[str, Any]] = []
    games = 0
    for lo in range(0, len(mine), a.chunk):
        batch = mine[lo:lo + a.chunk]
        cells: List[Dict[str, Any]] = [{} for _ in batch]
        if a.stage == "round2":
            rows, starts = starts_of(batch, a.seed)
            hl = play_headlines(starts, logits_fn, feats)
            cells = [{"ussr": r["ussr"], "us": r["us"], "hl": h} for r, h in zip(rows, hl)]
        else:
            starts = []
            for w in batch:
                s = dealt(world_deal(a.seed, w))
                s.rng_state = world_rng(world_deal(a.seed, w), a.seed, w)
                starts.append(s)
        ends: List[Tuple[Dict[str, Any], str, ts.GameState, Optional[Rule]]] = []
        if a.stage == "europe":
            for w, s, b in zip(batch, starts, finish(starts)):
                row: Dict[str, Any] = {"world": w, "arms": {"net": b}}
                res.append(row)
                ends += [(row, f"{key_of(p)}_{nm}", s.clone(), attack(p, *plan)) for p in (US, USSR) for nm, plan in PLANS.items()]
        else:
            rec = Recorder(batch)
            base = finish(starts, rec)
            snaps = [rec.snaps.get(i, []) for i in range(len(batch))]
            rngs = [Rng(f"{a.stage}:{a.seed}:{w}") for w in batch]
            if a.stage == "vpnow":
                for row, nm, s, walk in pick_vpnow(snaps, base, rngs, logits_fn, feats):
                    if nm == "vp":
                        res.append(row)
                    ends.append((row, nm, walk.st, None))
            else:
                lines = [x for g, ss in enumerate(snaps) for x in PICK[a.stage](ss, base[g], rngs[g])]
                kept: Set[int] = set()
                for row, _, _, _, _ in lines:
                    if id(row) not in kept:
                        kept.add(id(row))
                        row.update(cells[row["world"] // n - mine[lo] // n])
                        res.append(row)
                ends += [(row, nm, s.st, rule) for row, nm, s, arm, rule in lines if arm is None]
                for side in (US, USSR):
                    js = [(row, nm, s, arm, rule) for row, nm, s, arm, rule in lines if arm is not None and s.side == side]
                    walks = play_ar([(s.st, arm) for _, _, s, arm, _ in js], side, logits_fn, feats) if js else []
                    for (row, nm, s, _, rule), got in zip(js, walks):
                        if got is not None:
                            row.setdefault("did", {})[nm] = did(s, got)
                            row.setdefault("vp_after", {})[nm] = int(got.st.victory_points)
                            if nm == "event" and a.stage == "blockade":  # what the US gave, and West Germany after
                                row["gave"] = [c for c in row["us_hand"] if not ts.in_hand_of(got.st.get_card_location(c), US)]
                                row["wg_after"] = influence(got.st, US)[WEST_GERMANY]
                            ends.append((row, nm, got.st, rule))
        rules = [r for _, _, _, r in ends]
        for (row, nm, _, _), x in zip(ends, finish([s for _, _, s, _ in ends], Rules(rules) if any(rules) else None)):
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


if __name__ == "__main__":
    sys.exit(main())
