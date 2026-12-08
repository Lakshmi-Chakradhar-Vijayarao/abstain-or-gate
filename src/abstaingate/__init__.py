"""abstaingate: compare abstention strategies and pick the right one for your task.

Quick start:

    from abstaingate import load_rows, choose_threshold, compare

    trained = load_rows("trained.jsonl")
    gated   = load_rows("gated.jsonl")

    result = compare(trained, trained, gated, gated)   # same file as dev + test for a first run
    print(result.verdict)   # "A" | "B" | "no detectable difference"
"""

__version__ = "0.2.0"

from abstaingate.core.recommend import CompareResult, choose_threshold, compare
from abstaingate.io import load_rows

__all__ = ["load_rows", "choose_threshold", "compare", "CompareResult"]
