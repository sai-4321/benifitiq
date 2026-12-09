"""Turn thumbs-down feedback into eval candidates.

    python scripts/export_feedback.py            # append new candidates to evals/candidates.jsonl
    python scripts/export_feedback.py --summary  # just print the feedback summary

Each candidate is a golden-set row with needs_labeling=true: a person fills in expected_keywords (and fixes
expected_route / expected_sources / member_id if needed), removes the needs_labeling, bad_answer and
feedback_comment fields, then moves the row into evals/golden_dataset.jsonl. From then on, every eval run
checks that the bad answer doesn't come back.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.feedback import export_candidates, get_feedback_store  # noqa: E402

GOLDEN = ROOT / "evals" / "golden_dataset.jsonl"
CANDIDATES = ROOT / "evals" / "candidates.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="store_true", help="print the feedback summary only")
    parser.add_argument("--out", type=Path, default=CANDIDATES)
    args = parser.parse_args()

    store = get_feedback_store()
    print(json.dumps(store.summary(), indent=2))
    if args.summary:
        return 0
    golden_ids = {json.loads(line)["id"] for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()}
    added = export_candidates(store, args.out, golden_ids)
    print(f"Added {added} new candidate(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
