"""Conversation memory for multi-turn chats (BIQ-21).

A care-team member asks "Does M1001 need prior auth for an MRI?" and then "What about their deductible?".
The second question only makes sense with the first one, so each chat has a *session* that remembers:

  * turns      - past questions and answers, stored PII-MASKED only ([MEMBER_ID_1], never M1001)
  * member_id  - the member the chat is about (raw ID, kept server-side, never put in a prompt)
  * mapping    - placeholder -> real value for the whole session, so M1001 is [MEMBER_ID_1] in every turn
  * key facts  - last service and intent, kept even when old turns are trimmed

Context-window management: build_history() keeps the key facts plus the NEWEST turns that fit a token
budget (MEMORY_MAX_TURNS and MEMORY_MAX_TOKENS); older turns are dropped and long answers are clipped. That
keeps prompts small and cheap, and stops an old turn from pulling the answer off-topic.

Production mapping: the in-process store becomes Amazon ElastiCache (Redis) or DynamoDB with a TTL, keyed by
the session ID, so every API container sees the same conversation.
"""
from __future__ import annotations

import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from app.guardrails.pii import MaskResult

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
PLACEHOLDER_RE = re.compile(r"\[([A-Z_]+?)_(\d+)\]")
ANSWER_CLIP_CHARS = 400


def estimate_tokens(text: str) -> int:
    """Rough token count for English text (about 4 characters per token). Good enough for budgeting."""
    return math.ceil(len(text) / 4)


@dataclass
class Turn:
    question: str  # masked
    answer: str    # masked
    intent: str | None = None
    service: str | None = None


@dataclass
class Session:
    id: str
    member_id: str | None = None
    turns: list[Turn] = field(default_factory=list)
    mapping: dict[str, str] = field(default_factory=dict)  # placeholder -> original, whole session
    last_service: str | None = None
    last_intent: str | None = None
    updated_at: float = field(default_factory=time.time)

    def summary(self) -> dict:
        """Safe view for the API: no raw IDs, no text."""
        return {"session_id": self.id, "turns": len(self.turns), "has_member": self.member_id is not None,
                "last_intent": self.last_intent, "last_service": self.last_service,
                "updated_at": round(self.updated_at)}


def remap_to_session(masked: MaskResult, session: Session) -> MaskResult:
    """Renumber this turn's placeholders so the same value keeps the same placeholder for the whole session.

    Turn 1 "M1001" -> [MEMBER_ID_1]; turn 3 "M1002" -> [MEMBER_ID_2] (not [MEMBER_ID_1] again), and a
    repeated "M1001" stays [MEMBER_ID_1]. Without this, history would mix two members under one placeholder.
    """
    reverse = {v: k for k, v in session.mapping.items()}
    renamed: dict[str, str] = {}
    for placeholder, value in masked.mapping.items():
        if value in reverse:
            renamed[placeholder] = reverse[value]
            continue
        label = PLACEHOLDER_RE.fullmatch(placeholder).group(1)
        used = [int(m.group(2)) for p in session.mapping if (m := PLACEHOLDER_RE.fullmatch(p)) and m.group(1) == label]
        new = f"[{label}_{max(used, default=0) + 1}]"
        session.mapping[new] = value
        reverse[value] = new
        renamed[placeholder] = new
    text = PLACEHOLDER_RE.sub(lambda m: renamed.get(m.group(0), m.group(0)), masked.text)
    return MaskResult(text=text, mapping=dict(session.mapping), counts=masked.counts)


def placeholder_for(session: Session, value: str) -> str | None:
    return next((p for p, v in session.mapping.items() if v == value), None)


def ensure_placeholder(session: Session, label: str, value: str) -> str:
    """The session placeholder for a value, creating one if needed (e.g. a member ID sent only in the API
    field, never typed in the question)."""
    existing = placeholder_for(session, value)
    if existing:
        return existing
    used = [int(m.group(2)) for p in session.mapping if (m := PLACEHOLDER_RE.fullmatch(p)) and m.group(1) == label]
    new = f"[{label}_{max(used, default=0) + 1}]"
    session.mapping[new] = value
    return new


def build_history(session: Session, max_turns: int, max_tokens: int) -> str:
    """Key facts + the newest turns that fit the budget, oldest first. Empty string for a new session."""
    if not session.turns:
        return ""
    facts = []
    if session.member_id:
        ph = placeholder_for(session, session.member_id)
        if ph:
            facts.append(f"member in this conversation: {ph}")
    if session.last_service:
        facts.append(f"last service discussed: {session.last_service}")
    header = f"Key facts: {'; '.join(facts)}" if facts else ""

    budget = max_tokens - estimate_tokens(header)
    kept: list[str] = []
    for turn in reversed(session.turns[-max_turns:]):
        answer = turn.answer if len(turn.answer) <= ANSWER_CLIP_CHARS else turn.answer[:ANSWER_CLIP_CHARS] + " ..."
        block = f"User: {turn.question}\nAssistant: {answer}"
        cost = estimate_tokens(block)
        if cost > budget:
            break
        kept.append(block)
        budget -= cost
    parts = ([header] if header else []) + list(reversed(kept))
    return "\n\n".join(parts)


class SessionStore:
    """Thread-safe in-memory sessions with a TTL and a cap (least-recently-used session is evicted first)."""

    def __init__(self, ttl_seconds: int, max_sessions: int):
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions
        self._data: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def _expired(self, s: Session) -> bool:
        return self.ttl > 0 and time.time() - s.updated_at > self.ttl

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            s = self._data.get(session_id)
            if s is None:
                return None
            if self._expired(s):
                del self._data[session_id]
                return None
            self._data.move_to_end(session_id)
            return s

    def get_or_create(self, session_id: str | None) -> Session:
        if session_id and not SESSION_ID_RE.match(session_id):
            raise ValueError("session_id must be 8-64 letters, digits, '-' or '_'")
        existing = self.get(session_id) if session_id else None
        if existing:
            return existing
        s = Session(id=session_id or uuid.uuid4().hex)
        with self._lock:
            self._data[s.id] = s
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)
        return s

    def add_turn(self, session: Session, turn: Turn) -> None:
        with self._lock:
            session.turns.append(turn)
            # Keep a little more than the prompt needs; older turns can never reach the prompt anyway.
            del session.turns[:-20]
            session.last_intent = turn.intent or session.last_intent
            session.last_service = turn.service or session.last_service
            session.updated_at = time.time()

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._data.pop(session_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


_STORE: SessionStore | None = None
_STORE_LOCK = threading.Lock()


def get_session_store() -> SessionStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            from app.config import get_settings

            s = get_settings()
            _STORE = SessionStore(s.memory_ttl_seconds, s.memory_max_sessions)
        return _STORE
