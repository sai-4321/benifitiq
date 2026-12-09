"""Append-only, tamper-evident audit log (BIQ-23).

Answers the compliance question "who accessed which member's data, with which tool, and who approved it?".

Each line of data/audit/audit.jsonl is one event: ask, access_denied, approve, reject, feedback, audit_read.

* No PHI in the log: member IDs are stored as a salted hash ("member_ref"), so an auditor can see that the
  same member was accessed by three users without the log itself exposing the ID. Questions are not logged.
* Tamper evidence (hash chain): every entry stores the hash of the previous entry and its own hash. Editing or
  deleting any line breaks the chain, and verify() reports the first broken line.

Production mapping: CloudWatch Logs / S3 with Object Lock (WORM storage) and AWS CloudTrail for the AWS-level
calls; the hash chain idea is the same one CloudTrail log-file integrity validation uses.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from pathlib import Path

GENESIS = "0" * 64


def member_ref(member_id: str | None, salt: str) -> str | None:
    """Stable, non-reversible reference to a member for the audit trail."""
    if not member_id:
        return None
    return "mh_" + hmac.new(salt.encode(), member_id.encode(), hashlib.sha256).hexdigest()[:16]


def _digest(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: Path, salt: str):
        self.path = Path(path)
        self.salt = salt
        self._lock = threading.Lock()
        self._last_hash: str | None = None
        self._seq: int | None = None

    def _load_tail(self) -> None:
        self._last_hash, self._seq = GENESIS, 0
        if self.path.exists():
            last = None
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        last = line
            if last:
                entry = json.loads(last)
                self._last_hash, self._seq = entry["hash"], entry["seq"]

    def write(self, event: str, user: str, role: str, *, member_id: str | None = None, **details) -> dict:
        with self._lock:
            if self._last_hash is None:
                self._load_tail()
            entry = {"seq": self._seq + 1, "ts": round(time.time(), 3), "event": event, "user": user, "role": role,
                     "member_ref": member_ref(member_id, self.salt),
                     **{k: v for k, v in details.items() if v is not None}, "prev_hash": self._last_hash}
            entry["hash"] = _digest(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._last_hash, self._seq = entry["hash"], entry["seq"]
            return entry

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def tail(self, limit: int = 50) -> list[dict]:
        return self.entries()[-limit:]

    def verify(self) -> dict:
        """Recompute the chain. Returns {"ok": bool, "entries": n, "first_bad_seq": seq or None}."""
        prev = GENESIS
        rows = self.entries()
        for row in rows:
            if row.get("prev_hash") != prev or row.get("hash") != _digest(row):
                return {"ok": False, "entries": len(rows), "first_bad_seq": row.get("seq")}
            prev = row["hash"]
        return {"ok": True, "entries": len(rows), "first_bad_seq": None}


_LOG: AuditLog | None = None
_LOG_LOCK = threading.Lock()


def get_audit_log() -> AuditLog:
    global _LOG
    from app.config import get_settings

    s = get_settings()
    path = s.audit_path / "audit.jsonl"
    with _LOG_LOCK:
        if _LOG is None or _LOG.path != path:
            salt = s.audit_salt.get_secret_value()
            if not salt or "paste-your" in salt:
                salt = "benefitiq-demo-salt"  # demo only - set AUDIT_SALT so member refs can't be brute-forced
            _LOG = AuditLog(path, salt)
        return _LOG


def audit(event: str, principal, **details) -> None:
    """Best-effort write: an audit failure is logged loudly but never breaks the user's request."""
    try:
        get_audit_log().write(event, principal.user_id, principal.role, **details)
    except Exception as exc:  # noqa: BLE001
        from app.core.logging_config import get_logger

        get_logger(__name__).error("AUDIT WRITE FAILED (%s): %s", event, exc)
