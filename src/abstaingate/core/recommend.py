"""Standalone recommendation engine.

Two entry points for the "measure → resolve → prevent recurrence" loop:

  choose_threshold(dev_rows)      which gate threshold minimises expected cost?
  compare(dev_a, test_a, dev_b, test_b)   does arm A beat arm B at equal coverage?

Both work on simple row lists (from abstaingate.io.load_rows or hand-built dicts)
and require no gatedrag installation.
"""

from __future__ import annotations

from dataclasses import dataclass

from abstaingate.evaluation.selective import (
    cost_per_question,
    cut_for_coverage,
    gate,
    paired_cluster_bootstrap,
    selective_accuracy,
)
from abstaingate.evaluation.selective import (
    coverage as _coverage,
)


@dataclass(frozen=True)
class CompareResult:
    """Result of compare()."""

    diff: float                        # sel_acc(A) − sel_acc(B) at matched coverage
    ci: tuple[float, float]            # 95% bootstrap CI for diff
    matched_coverage: float            # the common coverage both arms were cut to
    n_clusters: int                    # number of source-document clusters in the bootstrap
    verdict: str                       # "A" | "B" | "no detectable difference"


def choose_threshold(
    dev_rows: list[dict],
    c_wrong: float = 4.0,
    c_abstain: float = 1.0,
) -> float:
    """Return the gate threshold that minimises expected cost on dev rows.

    Sweeps every distinct conf value from the dev rows, plus −∞ (no gating)
    and +∞ (always abstain), and returns the conf threshold whose gate
    minimises cost_per_question(c_wrong, c_abstain).

    Args:
        dev_rows:  Open-loop dev rows (every answer shipped and scored — never
                   rows from a gated pool, which would bias the threshold high).
        c_wrong:   Cost of shipping a wrong answer (default 4).
        c_abstain: Cost of abstaining on any item (default 1).

    Returns:
        The confidence threshold to pass to abstaingate.evaluation.selective.gate().
    """
    answered_confs = sorted({r["conf"] for r in dev_rows if r["answered"]})
    candidates = [float("-inf")] + answered_confs + [float("inf")]
    best_thr, best_cost = float("-inf"), float("inf")
    for thr in candidates:
        cost = cost_per_question(gate(dev_rows, thr), c_wrong, c_abstain)
        if cost < best_cost:
            best_cost, best_thr = cost, thr
    return best_thr


def compare(
    dev_a: list[dict],
    test_a: list[dict],
    dev_b: list[dict],
    test_b: list[dict],
    n_boot: int = 2000,
) -> CompareResult:
    """Compare arm A against arm B at equal coverage and return a verdict.

    Equal coverage is set by running each arm on dev: whichever arm answers
    less on dev sets the shared ceiling, and both test arms are gated to that
    coverage (using cut_for_coverage, which handles ties exactly).

    Args:
        dev_a:  Open-loop dev rows for arm A (to calibrate A's coverage gate).
        test_a: Test rows for arm A (scored, evaluated).
        dev_b:  Open-loop dev rows for arm B.
        test_b: Test rows for arm B.
        n_boot: Bootstrap resamples for the CI (default 2000).

    Returns:
        CompareResult with diff = sel_acc(A) − sel_acc(B), 95% CI, matched
        coverage, cluster count, and a plain-English verdict.

    Raises:
        ValueError if the test arms cover different item sets.
    """
    items_a = {r["item"] for r in test_a}
    items_b = {r["item"] for r in test_b}
    if items_a != items_b:
        only_a = items_a - items_b
        only_b = items_b - items_a
        raise ValueError(
            f"test arms cover different item sets: "
            f"{len(only_a)} items only in A, {len(only_b)} items only in B"
        )

    # Align both test arms to the same item order
    order = sorted(items_a)
    index_a = {r["item"]: r for r in test_a}
    index_b = {r["item"]: r for r in test_b}
    aligned_a = [index_a[i] for i in order]
    aligned_b = [index_b[i] for i in order]

    target = min(_coverage(dev_a), _coverage(dev_b))
    thr_a, q_a = cut_for_coverage(dev_a, target)
    thr_b, q_b = cut_for_coverage(dev_b, target)

    cut_a = gate(aligned_a, thr_a, q_a)
    cut_b = gate(aligned_b, thr_b, q_b)

    result = paired_cluster_bootstrap(cut_a, cut_b, stat=selective_accuracy, n_boot=n_boot)

    ci = (result["ci"][0], result["ci"][1])
    if ci[0] > 0:
        verdict = "A"
    elif ci[1] < 0:
        verdict = "B"
    else:
        verdict = "no detectable difference"

    return CompareResult(
        diff=result["diff"],
        ci=ci,
        matched_coverage=_coverage(cut_a),
        n_clusters=result["n_clusters"],
        verdict=verdict,
    )
