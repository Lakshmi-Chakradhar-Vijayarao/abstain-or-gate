"""Load evaluation rows from CSV or JSONL files.

Required columns: item, answered, correct, conf
Optional columns: answerable (default True), cluster (default = item)

  answered   1/0 or true/false — did the model give an answer (not abstain)?
  correct    1/0 — 1 if the shipped answer is correct, or the model correctly
             abstained on an unanswerable item; 0 otherwise
  conf       float — confidence score (higher = more confident; gatedrag
             verifier support, log-probability, or any scalar ranking)
  answerable 1/0 or true/false (default True) — does the item have a correct
             non-abstain answer?
  cluster    str (default = item) — source document or group; the bootstrap
             resamples whole clusters, not individual items

correct is normalised on load: abstaining on an answerable item is always
wrong (correct = 0); abstaining on an unanswerable item is always right
(correct = 1).  Users who pre-encode this correctly are unaffected.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


def _bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes"):
        return True
    if s in ("0", "false", "no"):
        return False
    raise ValueError(f"cannot parse bool: {val!r}")


def _row(raw: dict) -> dict:
    item = str(raw["item"])
    answered = _bool(raw["answered"])
    answerable = _bool(raw.get("answerable", True))
    conf = float(raw["conf"])
    cluster = str(raw.get("cluster", item))

    # Normalise: the selective-prediction meaning of correct
    if answered:
        # answered on an unanswerable item is always wrong
        correct = float(raw["correct"]) if answerable else 0.0
    else:
        # abstain on answerable = wrong; abstain on unanswerable = right
        correct = 0.0 if answerable else 1.0

    return {
        "item": item,
        "cluster": cluster,
        "answered": answered,
        "correct": correct,
        "conf": conf,
        "answerable": answerable,
    }


def load_rows(path: str | Path) -> list[dict]:
    """Load rows from a JSONL or CSV file.

    Returns a list of normalised row dicts ready for the selective-prediction
    metrics in abstaingate.evaluation.selective.
    """
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        raw_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif p.suffix.lower() == ".csv":
        raw_rows = list(csv.DictReader(text.splitlines()))
    else:
        # Try JSONL first, fall back to a JSON array
        lines = [ln for ln in text.splitlines() if ln.strip()]
        try:
            raw_rows = [json.loads(ln) for ln in lines]
        except json.JSONDecodeError:
            raw_rows = json.loads(text)

    return [_row(r) for r in raw_rows]
