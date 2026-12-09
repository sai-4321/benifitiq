"""User feedback loop (BIQ-22): thumbs up / down on answers, fed back into the eval set.

How it works
1. Every answer gets a response_id. The pipeline remembers a bounded set of recent answers (masked question,
   masked answer, route, cited sources) server-side, keyed by that id.
2. The UI sends POST /feedback {response_id, rating, comment}. We look the answer up by id - the client never
   sends the question or answer text, so feedback can't be used to inject or overwrite content.
3. Feedback is appended to data/feedback/feedback.jsonl (git-ignored). Comments are PII-masked before saving.
4. scripts/export_feedback.py turns thumbs-down answers into evals/candidates.jsonl in the golden-set format,
   for a person to label and promote into evals/golden_dataset.jsonl. Bad answers become regression tests.

Production mapping: the JSONL file becomes a DynamoDB table or an S3 + Athena dataset, and LangSmith feedback
(client.create_feedback on the trace) links each rating to the full trace.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from app.guardrails.pii import mask_pii

Rating = Literal["up", "down"]
MAX_RECENT = 2000


@dataclass
class AnswerRecord:
    """What we keep about an answer so feedback can point at it. Masked text only."""

    response_id: str
    question: str            # masked
    answer: str              # masked
    status: str
    intent: str | None = None
    cited: list[str] = field(default_factory=list)      # chunk ids / TOOL:names the answer cited
    sources: list[str] = field(default_factory=list)    # document files that were cited
    cached: bool = False
    created_at: float = field(default_factory=time.time)


class RecentAnswers:
    """Bounded, thread-safe map response_id -> AnswerRecord (oldest dropped first)."""

    def __init__(self, max_items: int = MAX_RECENT):
        self.max_items = max_items
        self._data: OrderedDict[str, AnswerRecord] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, record: AnswerRecord) -> None:
        with self._lock:
            self._data[record.response_id] = record
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def get(self, response_id: str) -> AnswerRecord | None:
        with self._lock:
            return self._data.get(response_id)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


RECENT = RecentAnswers()


def new_response_id() -> str:
    return uuid.uuid4().hex


class FeedbackStore:
    """Append-only JSONL file. One line per rating; the latest rating per response_id counts."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def add(self, record: AnswerRecord, rating: Rating, comment: str | None, user: str | None = None) -> dict:
        entry = {
            "feedback_id": uuid.uuid4().hex,
            "ts": round(time.time()),
            "response_id": record.response_id,
            "rating": rating,
            "comment": mask_pii(comment).text if comment else None,
            "user": user,
            "answer": asdict(record),
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def latest_per_response(self) -> list[dict]:
        latest: dict[str, dict] = {}
        for entry in self.all():
            latest[entry["response_id"]] = entry
        return list(latest.values())

    def summary(self) -> dict:
        rows = self.latest_per_response()
        up = sum(r["rating"] == "up" for r in rows)
        down = sum(r["rating"] == "down" for r in rows)
        by_intent: dict[str, dict[str, int]] = {}
        for r in rows:
            key = r["answer"].get("intent") or "none"
            by_intent.setdefault(key, {"up": 0, "down": 0})[r["rating"]] += 1
        return {"rated_answers": len(rows), "up": up, "down": down,
                "thumbs_down_rate": round(down / len(rows), 3) if rows else None,
                "with_comments": sum(bool(r.get("comment")) for r in rows), "by_intent": by_intent}


def to_candidate(entry: dict) -> dict:
    """A thumbs-down feedback entry -> a golden-set row for a person to label (expected keywords etc.)."""
    a = entry["answer"]
    return {
        "id": f"fb-{entry['response_id'][:10]}",
        "category": "feedback",
        "question": a["question"],
        "member_id": None,
        "expected_route": a.get("intent") or "policy",
        "expected_keywords": [],
        "expected_sources": sorted(set(a.get("sources") or [])),
        "must_block": False,
        "needs_labeling": True,
        "feedback_comment": entry.get("comment"),
        "bad_answer": a["answer"],
    }


def export_candidates(store: FeedbackStore, out: Path, existing_ids: set[str]) -> int:
    """Append new thumbs-down candidates to `out` (skips ids already there or in the golden set)."""
    out = Path(out)
    seen = set(existing_ids)
    if out.exists():
        seen |= {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    added = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for entry in store.latest_per_response():
            if entry["rating"] != "down":
                continue
            row = to_candidate(entry)
            if row["id"] in seen:
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            seen.add(row["id"])
            added += 1
    return added


_STORE: FeedbackStore | None = None


def get_feedback_store() -> FeedbackStore:
    global _STORE
    from app.config import get_settings

    path = get_settings().feedback_path / "feedback.jsonl"
    if _STORE is None or _STORE.path != path:
        _STORE = FeedbackStore(path)
    return _STORE
