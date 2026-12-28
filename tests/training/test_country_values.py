"""tools/scripts/country_values.py: each arm is the position with one thing changed, and a game is read where it says."""
import json
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pytest
import ts_engine as ts

from bindings.action_encoder import ActionEncoder
from tools.lib.jsonl import read_jsonl
from tools.scripts import country_values as cv
from tools.scripts.setup_deal_matrix import N_COUNTRIES, dealt

PREF = np.random.default_rng(5).normal(size=ActionEncoder.FLAT_ACTION_SIZE)


def _logits(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """A policy without a network: one fixed preference over actions."""
    return np.where(np.asarray(masks) > 0, PREF, -np.inf)


def _value(states: Sequence[ts.GameState]) -> np.ndarray:
    """A made-up estimate that no result equals: 1 + the turn."""
    return np.array([1.0 + int(s.turn) for s in states])


def _board(s: ts.GameState) -> List[List[int]]:
    return [[int(s.get_country(c).us_influence), int(s.get_country(c).ussr_influence)] for c in range(N_COUNTRIES)]


def _starts(n: int) -> List[ts.GameState]:
    return [dealt(100 + w) for w in range(n)]


def test_an_arm_changes_one_country_or_the_vp() -> None:
    st = _starts(1)[0]
    cs = [cv.BATTLEGROUNDS[3], cv.OTHERS[7]]
    got = cv.arms(st, cs)
    assert len(got) == 3 * len(cs) + 2
    base = _board(st)
    for j, c in enumerate(cs):
        k = int(cv.LAND[c]["stability"])
        for s, want in zip(got[3 * j:3 * j + 3], ([k, 0], [0, 0], [0, k])):
            assert _board(s) == [want if x == c else b for x, b in enumerate(base)]
            assert s.rng_state == st.rng_state and s.victory_points == st.victory_points
        assert ts.Scoring.is_controlled_by(got[3 * j], c, cv.US) and ts.Scoring.is_controlled_by(got[3 * j + 2], c, cv.USSR)
    assert [int(s.victory_points) - int(st.victory_points) for s in got[-2:]] == [2, -2]
    assert all(_board(s) == base for s in got[-2:])


def test_play_reads_at_the_stop_and_plays_out_only_the_full_games() -> None:
    n = 12
    full = [i % 2 == 0 for i in range(n)]
    (v, ends), snaps = cv.play(_starts(n), _logits, 0, _value, stops=[3] * n, full=full, turns=(1, 2, 3))
    results = {0.0, 50.0, 100.0}
    assert any(x == 4.0 for x in v)
    for i in range(n):
        assert v[i] == 4.0 or v[i] in results  # turn 3's estimate, or the result of a game that ended before it
        if full[i] or v[i] in results:
            assert ends[i] in results
        else:
            assert ends[i] is None
        assert 1 in snaps[i]
        for t, s in snaps[i].items():
            assert int(s.turn) == t and cv.is_turn_start(s)
    alone, _ = cv.play(_starts(n), _logits, 0, _value, stops=[99] * n, full=[True] * n)
    assert [e for e, f in zip(ends, full) if f] == [e for e, f in zip(alone[1], full) if f]


def test_a_snapshot_continues_as_its_game_did() -> None:
    (_, ends), snaps = cv.play(_starts(8), _logits, 0, _value, stops=[99] * 8, full=[True] * 8, turns=(2,))
    ix = [i for i in range(8) if 2 in snaps[i]]
    assert ix
    (_, again), _ = cv.play([snaps[i][2] for i in ix], _logits, 0, _value, stops=[99] * len(ix), full=[True] * len(ix))
    assert again == [ends[i] for i in ix]


def test_the_command_writes_rows_and_splits_a_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv, "load_policy", lambda path: (_logits, 0))
    monkeypatch.setattr(cv, "load_value", lambda path, feats: lambda states: np.full(len(states), 50.0))
    model = tmp_path / "m.pt"
    model.write_bytes(b"x")

    def run(part: str) -> List[dict]:
        out = str(tmp_path / f"{part.replace('/', '-')}.jsonl.gz")
        assert cv.main(["country", "--model", str(model), "--worlds", "4", "--part", part, "--turns", "1", "2",
                        "--per-position", "3", "2", "--full-every", "1", "--out", out]) == 0
        with open(out + ".meta.json") as f:
            assert json.load(f)["part"] == part
        return list(read_jsonl([out]))
    whole = run("1/1")
    assert whole and all(len(r["c"]) == 5 and len(r["end"]) == 5 and len(r["vp2"]) == 2 for r in whole)
    assert sorted((r["world"], r["turn"]) for r in whole) == sorted((r["world"], r["turn"]) for p in ("1/2", "2/2") for r in run(p))
    for r in whole:
        for c, (us, empty, ussr) in r["c"].items():
            assert {us, empty, ussr} <= {0.0, 50.0, 100.0}
