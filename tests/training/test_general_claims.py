"""tools/scripts/general_claims.py: the base game is the arm that changes nothing, and each arm and rule
does what it says."""
from typing import List

import numpy as np
import pytest
import ts_engine as ts

from ai.eval.paired_playouts import play_safe
from bindings.action_encoder import ActionEncoder
from tools.scripts import general_claims as gc
from tools.scripts.setup_deal_matrix import CHINA, NO_KEY, card_ids, dealt, influence
from tools.scripts.turn1_moves import EVENT, NET, SPACE, Arm, play_ar

US, USSR = gc.US, gc.USSR
PREF = np.random.default_rng(5).normal(size=ActionEncoder.FLAT_ACTION_SIZE)


def _logits(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """A policy without a network: one fixed preference over actions."""
    return np.broadcast_to(PREF, masks.shape).copy()


def _act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    return np.where(masks > 0, PREF, -np.inf).argmax(axis=1).astype(np.int32)


def _finish(states: List[ts.GameState], watch: object = None) -> List[float]:
    return play_safe(states, [US] * len(states), [NO_KEY] * len(states), _act, 0, features=0, watch=watch)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def games() -> "tuple[gc.Recorder, List[float]]":
    rec = gc.Recorder(range(16))
    return rec, _finish([dealt(100 + w) for w in range(16)], rec)


def _snaps(rec: gc.Recorder, side: ts.Player) -> List[gc.Snap]:
    return [s for ss in rec.snaps.values() for s in ss if s.side == side]


def test_the_base_game_is_the_arm_that_changes_nothing(games: "tuple[gc.Recorder, List[float]]") -> None:
    rec, base = games
    picked = [ss[len(ss) // 2] for ss in rec.snaps.values() if ss]
    assert len(picked) > 10
    assert _finish([s.st for s in picked]) == [base[s.world] for s in picked]


def test_a_card_arm_uses_the_card_as_told(games: "tuple[gc.Recorder, List[float]]") -> None:
    rec, _ = games
    seen = {"event": 0, "ops": 0, "space": 0}
    for side in (US, USSR):
        jobs = [(s, c, nm, arm) for s in _snaps(rec, side)[::5] for c in gc.ops_cards(s.held)[:2]
                for nm, arm in gc.card_arms(c, side).items()]
        for (s, c, nm, _), w in zip(jobs, play_ar([(s.st, arm) for s, _, _, arm in jobs], side, _logits, 0)):
            if w is None:
                continue
            seen[nm] += 1
            assert w.card == c
            if nm == "space":
                assert s.st.get_space_turns_used(side) or c in gc.spaceable(s.st, side, [c])
                assert w.st.get_space_turns_used(side) == s.st.get_space_turns_used(side) + 1
                assert influence(w.st, US) == influence(s.st, US)
            if nm == "event":
                assert gc.friendly(c, side)
    assert min(seen.values()) > 5


def test_a_rule_holds_through_the_game(games: "tuple[gc.Recorder, List[float]]") -> None:
    rec, _ = games
    ids = card_ids()

    class Log(gc.Rules):
        """Rules that also keep what was done at the ways of playing a card."""
        spaced: List[int] = []

        def seen(self, i: int, st: ts.GameState, action: int) -> None:
            risky = st.defcon <= 2 and gc.INFO[int(st.ctx().pending_op_card)]["name"] in gc.DANGER
            if (st.ctx().decision_type == ts.DecisionType.SELECT_PLAY_MODE and st.phasing_player == US and action == SPACE
                    and not risky):  # those stay free at DEFCON 2 under every rule
                self.spaced.append(int(st.ctx().pending_op_card))

    starts = [dealt(100 + w) for w in range(12)]
    never = Log([gc.space_rule("never", US) for _ in starts])
    never.spaced = []
    _finish(starts, never)
    assert never.spaced == []
    foe_only = Log([gc.space_rule("foe_only", US) for _ in starts])
    foe_only.spaced = []
    _finish(starts, foe_only)
    assert foe_only.spaced and not any(gc.friendly(c, US) for c in foe_only.spaced)
    for style, lists in gc.SPACED.items():
        log = Log([gc.space_rule(style, US) for _ in starts])
        log.spaced = []
        _finish(starts, log)
        assert log.spaced and set(log.spaced) <= {ids[nm] for nm in lists[US]}
    assert all(not gc.friendly(ids[nm], side) for lists in gc.SPACED.values() for side in lists for nm in lists[side])
    assert all(not gc.friendly(ids[nm], side) for side, names in gc.SPACE_FOCUS.items() for nm in names)
    asap = Log([gc.space_rule("asap_foe", US) for _ in starts])
    asap.spaced = []
    _finish(starts, asap)
    assert asap.spaced and any(not gc.friendly(c, US) for c in asap.spaced)
    card = ids["De-Stalinization"]
    mask = np.zeros(ActionEncoder.FLAT_ACTION_SIZE, dtype=np.uint8)
    mask[[card - 1, 0]] = 1
    early = next(s for s in _snaps(rec, US) if s.st.turn <= 2)
    assert gc.hold_rule(card)(early.st, mask)[card - 1] == 0 and gc.hold_rule(card)(early.st, mask)[0] == 1
    late = next(s for s in _snaps(rec, US) if s.st.turn > 2)
    assert gc.hold_rule(card)(late.st, mask)[card - 1] == 1


def test_a_dangerous_card_may_always_be_spaced_at_defcon_2(games: "tuple[gc.Recorder, List[float]]") -> None:
    ids = card_ids()
    s = next(s for s in _snaps(games[0], USSR) if ids["Duck and Cover"] in s.held and gc.spaceable(s.st, USSR, [ids["Duck and Cover"]]))
    at = s.st.clone()
    ts.Engine.step_flat(at, ids["Duck and Cover"] - 1)
    mask = np.asarray(ActionEncoder.get_legal_mask(at)).copy()
    assert at.ctx().decision_type == ts.DecisionType.SELECT_PLAY_MODE and mask[SPACE]
    for defcon, free in ((2, True), (3, False)):
        at.defcon = defcon
        for style in ("never", "human"):
            assert bool(gc.space_rule(style, USSR)(at, mask)[SPACE]) == free


def test_the_battleground_arms_change_one_country_and_the_vp_arms_only_vp(games: "tuple[gc.Recorder, List[float]]") -> None:
    rec, _ = games
    got = [x for ss in rec.snaps.values() for x in gc.bg_states(ss, gc.Rng(1))]
    assert got
    for extra, s, arms in got:
        b = extra["country"]
        for nm, side in (("us", US), ("ussr", USSR)):
            assert ts.Scoring.is_controlled_by(arms[nm], b, side)
            for p in (US, USSR):
                now, was = influence(arms[nm], p), influence(s.st, p)
                assert all(now[c] == was[c] for c in was if c != b)
        assert arms["vp_us"].victory_points - arms["vp_ussr"].victory_points == 4
        assert influence(arms["vp_us"], US) == influence(s.st, US)


def test_no_arm_loses_on_the_spot_when_it_could_refuse(games: "tuple[gc.Recorder, List[float]]") -> None:
    rec, _ = games
    low = _snaps(rec, USSR)[:40]
    for s in low:
        s.st.defcon = 2
    for w in play_ar([(s.st, Arm(mode=gc.COUP, targets=frozenset(gc.BATTLEGROUNDS))) for s in low], USSR, _logits, 0):  # a battleground coup now loses, but under Nuclear Subs
        assert w is None or w.st.defcon > 1
    assert all(w is None or w.card is None for w in play_ar([(s.st, NET) for s in low], USSR, _logits, 0))
    assert EVENT != SPACE and CHINA not in gc.ops_cards([CHINA])
