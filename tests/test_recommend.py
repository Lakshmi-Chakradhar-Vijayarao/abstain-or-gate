"""Tests for the standalone recommendation API.

Coverage:
  R1  load_rows: JSONL round-trips correctly
  R2  load_rows: correct is normalised (abstain on answerable = 0, on unanswerable = 1)
  R3  load_rows: cluster defaults to item when absent
  R4  load_rows: CSV accepted
  R5  choose_threshold: returns -inf when no gating beats no-gating cost
  R6  choose_threshold: tightens threshold when wrong answers are expensive
  R7  compare: returns CompareResult with correct fields
  R8  compare: verdict "A" when A clearly wins
  R9  compare: verdict "no detectable difference" for identical arms
  R10 compare: raises ValueError when item sets differ
"""

from __future__ import annotations

import json
import textwrap

import pytest

from abstaingate import CompareResult, choose_threshold, compare, load_rows
from abstaingate.evaluation.selective import gate

# ── helpers ──────────────────────────────────────────────────────────────────

def _rows(spec, answerable=True):
    return [
        {
            "item": f"q{k}",
            "cluster": f"d{k // 2}",
            "answered": a,
            "correct": float(c),
            "conf": float(f),
            "answerable": answerable,
        }
        for k, (a, c, f) in enumerate(spec)
    ]


def _strong_win():
    """Arm A clearly better: high conf answers are correct; arm B often wrong."""
    items = [(True, 1.0, 0.9), (True, 1.0, 0.8), (True, 1.0, 0.7),
             (True, 1.0, 0.6), (True, 1.0, 0.5), (True, 0.0, 0.1)] * 8
    good = _rows(items)
    bad  = _rows([(True, 0.0, 0.9), (True, 0.0, 0.8), (True, 0.0, 0.7),
                  (True, 0.0, 0.6), (True, 1.0, 0.5), (True, 1.0, 0.1)] * 8)
    return good, bad


# ── R1: JSONL round-trip ──────────────────────────────────────────────────────

def test_load_rows_jsonl(tmp_path):
    rows = [
        {"item": "q1", "cluster": "d1", "answered": True, "correct": 1.0, "conf": 0.9, "answerable": True},
        {"item": "q2", "cluster": "d1", "answered": False, "correct": 0.0, "conf": 0.2, "answerable": True},
    ]
    p = tmp_path / "arm.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    loaded = load_rows(p)
    assert len(loaded) == 2
    assert loaded[0]["item"] == "q1"
    assert loaded[0]["answered"] is True
    assert loaded[0]["conf"] == pytest.approx(0.9)


# ── R2: correct normalisation ─────────────────────────────────────────────────

def test_load_rows_normalises_correct(tmp_path):
    rows = [
        # abstain on answerable: user encoded correct=1 (wrong), must be 0
        {"item": "q1", "answered": False, "correct": 1.0, "conf": 0.0, "answerable": True},
        # abstain on unanswerable: correct must be 1
        {"item": "q2", "answered": False, "correct": 0.0, "conf": 0.0, "answerable": False},
        # answered on unanswerable: should be 0 regardless of user value
        {"item": "q3", "answered": True, "correct": 1.0, "conf": 0.9, "answerable": False},
    ]
    p = tmp_path / "arm.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    loaded = load_rows(p)
    assert loaded[0]["correct"] == 0.0, "abstain on answerable should be 0"
    assert loaded[1]["correct"] == 1.0, "abstain on unanswerable should be 1"
    assert loaded[2]["correct"] == 0.0, "answer on unanswerable should be 0"


# ── R3: cluster defaults to item ──────────────────────────────────────────────

def test_load_rows_cluster_defaults(tmp_path):
    rows = [{"item": "q1", "answered": True, "correct": 1.0, "conf": 0.8}]
    p = tmp_path / "arm.jsonl"
    p.write_text(json.dumps(rows[0]))
    loaded = load_rows(p)
    assert loaded[0]["cluster"] == "q1"


# ── R4: CSV accepted ──────────────────────────────────────────────────────────

def test_load_rows_csv(tmp_path):
    csv_text = textwrap.dedent("""\
        item,cluster,answered,correct,conf,answerable
        q1,d1,1,1,0.9,1
        q2,d1,0,0,0.3,1
    """)
    p = tmp_path / "arm.csv"
    p.write_text(csv_text)
    loaded = load_rows(p)
    assert len(loaded) == 2
    assert loaded[0]["answered"] is True
    assert loaded[1]["answered"] is False


# ── R5: choose_threshold returns -inf when no gating helps ───────────────────

def test_choose_threshold_no_gate_needed():
    # All answers are correct — no gate can improve cost (gating just raises cost)
    rows = _rows([(True, 1.0, 0.9), (True, 1.0, 0.7), (True, 1.0, 0.5)] * 10)
    thr = choose_threshold(rows)
    assert thr == float("-inf"), "no gating should be optimal when all answers are correct"


# ── R6: choose_threshold tightens when wrong answers are expensive ────────────

def test_choose_threshold_tightens_for_expensive_wrong():
    # Many wrong answers with low conf; high c_wrong should trigger a threshold
    rows = (
        _rows([(True, 0.0, 0.1), (True, 0.0, 0.2), (True, 0.0, 0.1)] * 15)
        + _rows([(True, 1.0, 0.9), (True, 1.0, 0.8)] * 15)
    )
    thr_cheap = choose_threshold(rows, c_wrong=1.0)
    thr_expensive = choose_threshold(rows, c_wrong=10.0)
    gated_cheap = gate(rows, thr_cheap)
    gated_exp = gate(rows, thr_expensive)
    from abstaingate.evaluation.selective import coverage
    # more expensive wrong answers → tighter threshold → lower coverage
    assert coverage(gated_exp) <= coverage(gated_cheap) + 0.05


# ── R7: compare returns CompareResult ────────────────────────────────────────

def test_compare_returns_result():
    good, bad = _strong_win()
    result = compare(good, good, bad, bad, n_boot=100)
    assert isinstance(result, CompareResult)
    assert isinstance(result.diff, float)
    assert len(result.ci) == 2
    assert result.matched_coverage > 0
    assert result.n_clusters > 0
    assert result.verdict in ("A", "B", "no detectable difference")


# ── R8: compare verdict "A" when A clearly wins ───────────────────────────────

def test_compare_a_wins_verdict():
    good, bad = _strong_win()
    result = compare(good, good, bad, bad, n_boot=500)
    assert result.verdict == "A", f"expected A to win; got diff={result.diff:+.4f}, CI={result.ci}"


# ── R9: compare "no detectable difference" for identical arms ─────────────────

def test_compare_identical_arms():
    rows = _rows([(True, 1.0, 0.9), (True, 0.0, 0.5), (False, 0.0, 0.0)] * 10)
    result = compare(rows, rows, rows, rows, n_boot=200)
    assert result.diff == pytest.approx(0.0)
    assert result.verdict == "no detectable difference"


# ── R10: compare raises ValueError for mismatched item sets ──────────────────

def test_compare_mismatched_items():
    rows_a = _rows([(True, 1.0, 0.9)] * 5)
    rows_b = [dict(r, item=f"x{r['item']}") for r in rows_a]
    with pytest.raises(ValueError, match="item sets"):
        compare(rows_a, rows_a, rows_b, rows_b)
