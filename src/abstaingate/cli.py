"""abstaingate CLI.

Commands:

  report   FILE                    print coverage, selective accuracy and cost for one arm
  threshold  DEV_FILE              find the gate threshold that minimises cost on dev rows
  compare  TRAINED GATED           compare two arms at equal coverage; exit 1 if the
                                   arm named by --require-win did not significantly beat the other
"""

from __future__ import annotations

import argparse
import sys

from abstaingate.core.recommend import choose_threshold, compare
from abstaingate.evaluation.selective import gate
from abstaingate.evaluation.selective import report as _report
from abstaingate.io import load_rows


def _report_cmd(args: argparse.Namespace) -> int:
    rows = load_rows(args.file)
    r = _report(rows)
    print(f"items:              {r['n']}")
    print(f"coverage:           {r['coverage']:.3f}")
    print(f"selective_accuracy: {r['selective_accuracy']:.3f}" if r["selective_accuracy"] == r["selective_accuracy"]
          else "selective_accuracy: —")
    print(f"aurc:               {r['aurc']:.4f}" if r["aurc"] == r["aurc"] else "aurc:               —")
    print(f"cost_per_question:  {r['cost_per_question']:.3f}")
    for cov in (0.7, 0.8, 0.9):
        v = r[f"sel_acc@{cov:.0%}"]
        label = f"sel_acc@{cov:.0%}"
        print(f"{label}:        {v:.3f}" if v is not None else f"{label}:        —")
    if r["over_abstention"] is not None:
        print(f"over_abstention:    {r['over_abstention']:.3f}")
    return 0


def _threshold_cmd(args: argparse.Namespace) -> int:
    rows = load_rows(args.dev_file)
    thr = choose_threshold(rows, c_wrong=args.c_wrong, c_abstain=args.c_abstain)
    gated = gate(rows, thr)
    r_base = _report(rows)
    r_gated = _report(gated)
    print(f"optimal threshold:  {thr}")
    print(f"dev coverage:       {r_base['coverage']:.3f} → {r_gated['coverage']:.3f}")
    print(f"dev cost/question:  {r_base['cost_per_question']:.3f} → {r_gated['cost_per_question']:.3f}")
    return 0


def _compare_cmd(args: argparse.Namespace) -> int:
    trained = load_rows(args.trained)
    gated = load_rows(args.gated)
    dev_trained = load_rows(args.dev_trained) if args.dev_trained else trained
    dev_gated = load_rows(args.dev_gated) if args.dev_gated else gated

    try:
        result = compare(dev_trained, trained, dev_gated, gated, n_boot=args.n_boot)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    ci_lo, ci_hi = result.ci
    print(f"diff (trained − gated): {result.diff:+.4f}")
    print(f"95% CI:                 [{ci_lo:+.4f}, {ci_hi:+.4f}]  ({result.n_clusters} clusters)")
    print(f"matched coverage:       {result.matched_coverage:.3f}")
    print(f"verdict:                {result.verdict}")

    if args.require_win:
        arm = args.require_win.upper()
        if result.verdict != arm:
            print(
                f"\n--require-win {arm}: arm {arm} did not significantly beat the other "
                f"(CI [{ci_lo:+.4f}, {ci_hi:+.4f}] crosses 0 or favours the other arm)",
                file=sys.stderr,
            )
            return 1
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="abstaingate",
        description="Compare abstention strategies: train, gate, or both?",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # --- report ---
    rp = sub.add_parser("report", help="print stats for one arm (JSONL or CSV)")
    rp.add_argument("file", help="JSONL or CSV file with rows for one arm")

    # --- threshold ---
    tp = sub.add_parser("threshold", help="find the optimal gate threshold on dev rows")
    tp.add_argument("dev_file", help="open-loop dev rows (JSONL or CSV)")
    tp.add_argument("--c-wrong", type=float, default=4.0, metavar="N",
                    help="cost of shipping a wrong answer (default 4)")
    tp.add_argument("--c-abstain", type=float, default=1.0, metavar="N",
                    help="cost of abstaining (default 1)")

    # --- compare ---
    cp = sub.add_parser(
        "compare",
        help="compare trained vs gated at equal coverage (exit 1 if --require-win arm did not win)",
    )
    cp.add_argument("trained", help="test rows for the trained arm (JSONL or CSV)")
    cp.add_argument("gated", help="test rows for the gated arm (JSONL or CSV)")
    cp.add_argument("--dev-trained", metavar="FILE",
                    help="open-loop dev rows for trained (default: same as test; less rigorous)")
    cp.add_argument("--dev-gated", metavar="FILE",
                    help="open-loop dev rows for gated (default: same as test; less rigorous)")
    cp.add_argument("--n-boot", type=int, default=2000, metavar="N",
                    help="bootstrap resamples (default 2000)")
    cp.add_argument("--require-win", choices=["A", "B"], metavar="ARM",
                    help="exit 1 if ARM (A=trained, B=gated) did not significantly beat the other")

    args = parser.parse_args(argv)
    dispatch = {"report": _report_cmd, "threshold": _threshold_cmd, "compare": _compare_cmd}
    sys.exit(dispatch[args.cmd](args))
