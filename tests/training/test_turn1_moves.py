"""tools/scripts/turn1_moves.py: an arm forces what it says, from the same start, or is left out."""
from typing import List, Tuple

import numpy as np
import pytest
import ts_engine as ts

from bindings.action_encoder import ActionEncoder
from tools.scripts import turn1_moves as t1
from tools.scripts.setup_deal_matrix import CHINA, country_ids, influence

USSR, US = ts.Player.USSR, ts.Player.US


def _logits(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """A policy without a network: the same fixed preference over actions everywhere."""
    pref = np.random.default_rng(3).normal(size=ActionEncoder.FLAT_ACTION_SIZE)
    return np.broadcast_to(pref, masks.shape).copy()


@pytest.fixture(scope="module")
def starts() -> List[ts.GameState]:
    _, sts = t1.starts_of(range(24), 0)
    t1.play_headlines(sts, _logits, 0)
    return [s for s in sts if t1.in_round(s, USSR)]


def _ops(card: int) -> int:
    return int(ts.CardData.get_card_info(card)["ops"])


def _round(sts: List[ts.GameState], arm: t1.Arm, side: ts.Player) -> List[Tuple[ts.GameState, t1.Walk]]:
    got = [(s, w) for s, w in zip(sts, t1.play_ar([(s, arm) for s in sts], side, _logits, 0)) if w is not None]
    assert got, "the arm is never playable"
    assert not any(t1.in_round(w.st, side) for _, w in got)
    return got


def test_a_coup_arm_coups_its_target_with_a_card_of_its_ops(starts: List[ts.GameState]) -> None:
    iran = country_ids()["Iran"]
    assert len(starts) > 12
    for ops in (2, 3, 4):
        for s, w in _round(starts, t1.USSR_ARMS[f"iran{ops}"], USSR):
            assert w.card is not None and w.card != CHINA and _ops(w.card) == ops
            assert w.st.ussr_mil_ops > 0 and w.st.defcon < s.defcon  # a battleground coup
            assert influence(w.st, US)[iran] <= influence(s, US)[iran]
    for s, w in _round(starts, t1.USSR_ARMS["iran_china"], USSR):
        assert w.card == CHINA
    held = [t1.hand_now(s, USSR) for s in starts]
    for s, w in _round(starts, t1.OPENINGS[0][1], USSR):
        assert _ops(w.card or 0) == max(_ops(c) for c in t1.hand_now(s, USSR) if c != CHINA)
    without_four = [s for s, h in zip(starts, held) if not any(_ops(c) == 4 for c in h if c != CHINA)]
    assert without_four and t1.play_ar([(s, t1.USSR_ARMS["iran4"]) for s in without_four], USSR, _logits, 0) == [None] * len(without_four)


def test_an_influence_arm_places_its_points_and_a_space_arm_spaces_the_opponents_event(starts: List[ts.GameState]) -> None:
    ids = country_ids()
    for s, w in _round(starts, t1.USSR_ARMS["inf_afg_isr"], USSR):
        was, now = influence(s, USSR), influence(w.st, USSR)
        assert all(now[ids[c]] == was[ids[c]] + 1 for c in ("Afghanistan", "Israel"))
        assert w.st.defcon == s.defcon and _ops(w.card or 0) == 2
    for s, w in _round(starts, t1.USSR_ARMS["space"], USSR):
        assert ts.CardData.get_card_info(w.card or 0)["side"] == "US"
        assert influence(w.st, US) == influence(s, US) and influence(w.st, USSR) == influence(s, USSR)
    access = [s for s in starts if influence(s, USSR)[ids["Austria"]] + influence(s, USSR)[ids["Yugoslavia"]] == 0]
    if access:  # no way into Italy: the arm is left out, not replaced
        assert t1.play_ar([(s, t1.USSR_ARMS["inf_italy"]) for s in access], USSR, _logits, 0) == [None] * len(access)


def test_the_us_round_follows_the_opening_and_an_arm_already_met_is_left_out(starts: List[ts.GameState]) -> None:
    ids = country_ids()
    after = [w.st for _, w in _round(starts, t1.OPENINGS[2][1], USSR) if t1.in_round(w.st, US)]
    for s, w in _round(after, t1.US_ARMS["mal_leb"], US):
        assert all(influence(w.st, US)[ids[c]] == influence(s, US)[ids[c]] + 1 for c in ("Malaysia", "Lebanon"))
    held = [s for s in after if ts.Scoring.is_controlled_by(s, ids["Italy"], US)]
    assert held and t1.play_ar([(s, t1.US_ARMS["italy"]) for s in held], US, _logits, 0) == [None] * len(held)


def test_a_forced_headline_is_the_only_change_and_the_start_is_untouched() -> None:
    rows, sts = t1.starts_of(range(6), 0)
    rng = [s.rng_state for s in sts]
    free = t1.play_headlines([s.clone() for s in sts], _logits, 0)
    card = [next(c for c in r["us_hand"] if c != t1.UN_INTERVENTION) for r in rows]
    forced = t1.play_headlines([s.clone() for s in sts], _logits, 0, US, card)
    assert [h[1] for h in forced] == card
    assert [h[0] for h in forced] == [h[0] for h in free]
    assert [s.rng_state for s in sts] == rng
