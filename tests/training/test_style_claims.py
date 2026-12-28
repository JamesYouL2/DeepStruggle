"""tools/scripts/style_claims.py: each rule and arm does what it says, on games of a policy without a network."""
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import ts_engine as ts

from ai.eval.paired_playouts import decider, play_safe
from bindings.action_encoder import ActionEncoder
from tools.scripts import general_claims as gc
from tools.scripts import style_claims as sc
from tools.scripts.setup_deal_matrix import NODE, NO_KEY, dealt, influence
from tools.scripts.turn1_moves import INFLUENCE

US, USSR = gc.US, gc.USSR
PREF = np.random.default_rng(5).normal(size=ActionEncoder.FLAT_ACTION_SIZE)
PREF[INFLUENCE] += 3  # Ops influence often enough for jams


def _act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    return np.where(masks > 0, PREF, -np.inf).argmax(axis=1).astype(np.int32)


def _finish(states: List[ts.GameState], watch: Any = None) -> List[float]:
    return play_safe(states, [US] * len(states), [NO_KEY] * len(states), _act, 0, features=0, watch=watch)


class Log(gc.Rules):
    """Rules that also keep (state, action) of every decision."""

    def __init__(self, rules: "List[Any]") -> None:
        super().__init__(rules)
        self.log: Dict[int, List[Tuple[ts.GameState, int]]] = {}

    def wants(self, i: int) -> bool:
        return True

    def seen(self, i: int, st: ts.GameState, action: int) -> None:
        self.log.setdefault(i, []).append((st.clone(), action))


@pytest.fixture(scope="module")
def games() -> "Tuple[List[List[gc.Snap]], List[float]]":
    rec = gc.Recorder(range(24))
    base = _finish([dealt(300 + w) for w in range(24)], rec)
    return [rec.snaps.get(i, []) for i in range(24)], base


class Jammed(gc.Rules):
    """Rules, with the action-round starts kept."""

    def __init__(self, rules: "List[Any]") -> None:
        super().__init__(rules)
        self.rec = gc.Recorder(range(len(rules)))

    def steer(self, i: int, st: ts.GameState, mask: np.ndarray) -> np.ndarray:
        return super().steer(i, st, self.rec.steer(i, st, mask))


def _pushes(side: ts.Player) -> gc.Rule:
    """The policy above never jams, so here every round of `side` goes into the battlegrounds it lacks."""
    return sc.attack(side, gc.BATTLEGROUNDS, 9, 1)


@pytest.fixture(scope="module")
def jammed() -> "List[Tuple[gc.Snap, gc.Snap, int, bool]]":
    watch = Jammed([sc.both(_pushes(US), _pushes(USSR)) for _ in range(24)])
    _finish([dealt(500 + w) for w in range(24)], watch)
    return [j for ss in watch.rec.snaps.values() for side in (US, USSR) for j in sc.jams(ss, side)]


def _all(snaps: "List[List[gc.Snap]]") -> List[gc.Snap]:
    return [s for ss in snaps for s in ss]


def test_the_price_of_control_is_the_engines(games: "Tuple[List[List[gc.Snap]], List[float]]") -> None:
    seen = 0
    for s in _all(games[0])[::7]:
        for c in gc.BATTLEGROUNDS:
            st, ops = s.st.clone(), 0
            while not ts.Scoring.is_controlled_by(st, c, s.side):
                ops += 2 if ts.Scoring.is_controlled_by(st, c, sc.other(s.side)) else 1
                here = st.get_country(c)
                st.set_country(c, int(here.us_influence) + (s.side == US), int(here.ussr_influence) + (s.side == USSR))
            assert sc.price(s.st, s.side, c) == ops
            seen += ops > 0
    assert seen > 100


def test_a_round_keeps_out_of_the_other_sides_control(jammed: "List[Tuple[gc.Snap, gc.Snap, int, bool]]") -> None:
    assert len(jammed) > 20
    log = Log([sc.both(sc.keep_out(s.side, int(s.st.turn), int(s.st.action_round)), _pushes(s.side)) for s, _, _, _ in jammed])
    _finish([s.st for s, _, _, _ in jammed], log)
    placed = 0
    for i, (s, d, c, _) in enumerate(jammed):
        foe = sc.other(s.side)
        assert ts.Scoring.is_controlled_by(s.st, c, foe) and not ts.Scoring.is_controlled_by(d.st, c, foe)
        for st, a in log.log[i]:
            if (st.turn, st.action_round) == (s.st.turn, s.st.action_round) and decider(st) == s.side and sc.ops_point(st):
                free = [x for x in np.flatnonzero(np.asarray(ActionEncoder.get_legal_mask(st)))
                        if not NODE <= x < NODE + 84 or not ts.Scoring.is_controlled_by(st, int(x) - NODE, foe)]
                assert not free or not NODE <= a < NODE + 84 or not ts.Scoring.is_controlled_by(st, a - NODE, foe)
                placed += 1
    assert placed > 10


def test_the_stubborn_defender_retakes_what_it_can_pay_for(jammed: "List[Tuple[gc.Snap, gc.Snap, int, bool]]") -> None:
    found = jammed
    log = Log([sc.both(_pushes(s.side), sc.stubborn(sc.other(s.side), sc.controlled(s.st, sc.other(s.side), gc.BATTLEGROUNDS))) for s, _, _, _ in found])
    _finish([s.st for s, _, _, _ in found], log)
    due = 0
    for i, (s, d, c, _) in enumerate(found):
        foe = sc.other(s.side)
        others = sc.controlled(s.st, foe, gc.BATTLEGROUNDS) - sc.controlled(d.st, foe, gc.BATTLEGROUNDS)
        pay = [x for x in sc.to_spend(d.st, foe, d.held) if ts.Operations.get_effective_ops(d.st, x, foe) >= sc.price(d.st, foe, c)]
        if others != {c} or not pay or not influence(d.st, s.side)[c] or not sc.reachable(d.st, foe, c):
            continue
        at = (int(d.st.turn), int(d.st.action_round))
        round_ = [(st, a) for st, a in log.log[i] if (int(st.turn), int(st.action_round)) == at and st.phasing_player == foe
                  and st.current_phase == ts.Phase.ACTION_ROUND]
        if not any(st.ctx().decision_type == ts.DecisionType.SELECT_PLAY_MODE for st, _ in round_):
            continue  # Bear Trap or Quagmire: the card is thrown away
        got = [sc.ops_point(st) and decider(st) == foe and a == NODE + c for st, a in round_]
        assert any(got)
        last = round_[max(k for k, x in enumerate(got) if x)]
        after = last[0].clone()
        ts.Engine.step_flat(after, last[1])
        while sc.ops_point(after) and not ts.Scoring.is_controlled_by(after, c, foe):  # the runner makes a choice of one itself
            (one,) = np.flatnonzero(np.asarray(ActionEncoder.get_legal_mask(after)))
            ts.Engine.step_flat(after, int(one))
        due += 1
        assert ts.Scoring.is_controlled_by(after, c, foe)  # the card's own event may still undo it
    assert due > 20


@pytest.mark.parametrize("side", [US, USSR])
def test_an_attack_spends_its_rounds_in_the_region(side: ts.Player) -> None:
    starts = [dealt(700 + w) for w in range(10)]
    counts: Dict[str, float] = {}
    for nm, plan in {"none": None, **sc.PLANS}.items():
        log = Log([sc.attack(side, *plan) if plan else None for _ in starts])
        _finish(starts, log)
        counts[nm] = sum(decider(st) == side and sc.ops_point(st) and a - NODE in sc.EUROPE for g in log.log.values() for st, a in g)
    assert counts["eu1"] > counts["none"] and counts["eu2"] > counts["eu1"] and counts["asia1"] < counts["eu1"]


def test_a_scoring_card_waits_as_told_and_is_never_held_past_the_turn(games: "Tuple[List[List[gc.Snap]], List[float]]") -> None:
    jobs = [x for ss in games[0] for x in sc.pick_scoring(ss, 0, gc.Rng(3)) if x[4] is not None]
    log = Log([x[4] for x in jobs])
    _finish([x[2].st for x in jobs], log)
    waited = {"later": 0, "last": 0}
    for i, (row, nm, s, _, _) in enumerate(jobs):
        played = [(int(st.turn), int(st.action_round)) for st, a in log.log[i] if gc.is_round_start(st) and decider(st) == s.side
                  and a == row["card"] - 1]
        now = (int(s.st.turn), int(s.st.action_round))
        assert now not in played
        if played and played[0][0] == now[0]:
            waited[nm] += 1
            if nm == "last":
                at = next(st for st, a in log.log[i] if (int(st.turn), int(st.action_round)) == played[0] and a == row["card"] - 1)
                assert sc.rounds_left(at) <= sum(bool(gc.INFO[c]["is_scoring"]) for c in gc.INFO
                                                 if ts.in_hand_of(at.get_card_location(c), s.side))
    assert min(waited.values()) > 5


def test_a_guard_adds_points_to_a_country_held_by_its_stability(games: "Tuple[List[List[gc.Snap]], List[float]]") -> None:
    lines = [x for ss in games[0] for x in sc.pick_guard(ss, 0, gc.Rng(4))]
    logits = lambda obs, masks: np.broadcast_to(PREF, masks.shape).copy()
    seen = {"away": 0, "plus1": 0, "plus2": 0}
    for side in (US, USSR):
        js = [x for x in lines if x[2].side == side]
        for (row, nm, s, _, _), w in zip(js, sc.play_ar([(x[2].st, x[3]) for x in js if x[3] is not None], side, logits, 0)):
            if w is not None:
                c = row["country"]
                more = influence(w.st, side)[c] - influence(s.st, side)[c]
                seen[nm] += 1
                assert more >= {"away": 0, "plus1": 1, "plus2": 2}[nm] or w.st.turn != s.st.turn
    assert min(seen.values()) > 5


def test_a_card_that_pays_now_never_hangs_on_a_die(games: "Tuple[List[List[gc.Snap]], List[float]]") -> None:
    assert all(any(i["name"] == nm for i in gc.INFO.values()) for nm in sc.DICE)
    snaps, base = games
    logits = lambda obs, masks: np.broadcast_to(PREF, masks.shape).copy()
    got = sc.pick_vpnow(snaps, [round(2 * b) for b in base], [gc.Rng(g) for g in range(len(snaps))], logits, 0)
    assert got and [nm for _, nm, _, _ in got] == ["vp", "board"] * (len(got) // 2)
    for (row, _, s, vp), (_, _, _, board) in zip(got[::2], got[1::2]):
        sign = 1 if s.side == US else -1
        assert (int(vp.st.victory_points) - int(s.st.victory_points)) * sign == row["gain"] > 0
        assert gc.INFO[row["card"]]["name"] not in sc.DICE
        assert board.card is not None and not gc.INFO[board.card]["is_scoring"]


def test_blockade_takes_a_card_or_west_germany_and_a_kept_card_waits_for_it() -> None:
    watch = Jammed([sc.keep(USSR, sc.BLOCKADE, 2) for _ in range(48)])  # so that there are positions to play it from
    base = _finish([dealt(900 + w) for w in range(48)], watch)
    lines = [x for i, ss in watch.rec.snaps.items() for x in sc.pick_blockade(ss, round(2 * base[i]), gc.Rng(i))]
    logits = lambda obs, masks: np.broadcast_to(PREF, masks.shape).copy()
    ev = [x for x in lines if x[1] == "event"]
    assert len(ev) > 5
    for (row, _, s, arm, _), w in zip(ev, sc.play_ar([(x[2].st, x[3]) for x in ev if x[3] is not None], USSR, logits, 0)):
        assert w is not None and w.card == sc.BLOCKADE and not sc.blockade_to_come(w.st)
        gave = [c for c in row["us_hand"] if not ts.in_hand_of(w.st.get_card_location(c), US)]
        assert len(gave) == 1 and gc.INFO[gave[0]]["ops"] >= 2 or influence(w.st, US)[sc.WEST_GERMANY] == 0
    kept = [x for x in lines if x[1] == "keep" and x[2].side == US]
    log = Log([x[4] for x in kept])
    _finish([x[2].st for x in kept], log)
    waited = 0
    for i, (row, _, _, _, _) in enumerate(kept):
        for st, a in log.log[i]:
            if (a == row["card"] - 1 and st.turn <= 2 and decider(st) == US and st.ctx().decision_type == ts.DecisionType.SELECT_CARD
                    and st.ctx().resolving_card == 0 and sc.blockade_to_come(st)):
                assert np.asarray(ActionEncoder.get_legal_mask(st)).sum() == 1  # nothing else was left
        waited += any(ts.in_hand_of(st.get_card_location(row["card"]), US) and st.turn == 2 for st, _ in log.log[i])
    assert waited > 5
