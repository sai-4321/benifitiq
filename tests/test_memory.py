"""BIQ-21: multi-turn memory - session placeholders, trimming, follow-up rewriting, PHI safety. No AWS calls."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app import pipeline
from app.core.memory import (
    Session,
    SessionStore,
    Turn,
    build_history,
    ensure_placeholder,
    estimate_tokens,
    get_session_store,
    remap_to_session,
)
from app.guardrails.pii import mask_pii
from tests.test_graph_routing import MEMBER_ANSWER, POLICY_ANSWER
from tests.test_pipeline import all_prompts, spy

ROUTE_MEMBER = {"intent": "member", "service": "mri", "reason": "member"}
ROUTE_POLICY = {"intent": "policy", "service": None, "reason": "general"}
DEDUCTIBLE_ANSWER = {
    "answer": "[MEMBER_ID_1]'s plan has a $250 deductible.",
    "citations": [{"chunk_id": "TOOL:get_plan_benefits", "source": "get_plan_benefits", "page": 0, "quote": "250"}],
    "confidence": 0.95, "needs_human_review": True,
}


# ---------------------------------------------------------------- placeholders
def test_same_value_keeps_its_placeholder_across_turns():
    s = Session(id="test-session-1")
    t1 = remap_to_session(mask_pii("Does M1001 need prior auth?"), s)
    t2 = remap_to_session(mask_pii("Compare M1002 with M1001"), s)
    assert t1.text == "Does [MEMBER_ID_1] need prior auth?"
    assert t2.text == "Compare [MEMBER_ID_2] with [MEMBER_ID_1]"   # not two different [MEMBER_ID_1]s
    assert s.mapping == {"[MEMBER_ID_1]": "M1001", "[MEMBER_ID_2]": "M1002"}


def test_ensure_placeholder_for_id_sent_only_in_the_api_field():
    s = Session(id="test-session-2")
    assert ensure_placeholder(s, "MEMBER_ID", "M1003") == "[MEMBER_ID_1]"
    assert ensure_placeholder(s, "MEMBER_ID", "M1003") == "[MEMBER_ID_1]"
    assert ensure_placeholder(s, "MEMBER_ID", "M1004") == "[MEMBER_ID_2]"


# ---------------------------------------------------------------- trimming
def make_session(n_turns: int, answer_len: int = 40) -> Session:
    s = Session(id="trim-session", member_id="M1001", mapping={"[MEMBER_ID_1]": "M1001"}, last_service="mri")
    s.turns = [Turn(question=f"question {i}", answer=f"answer {i} " + "x" * answer_len) for i in range(n_turns)]
    return s


def test_new_session_has_no_history():
    assert build_history(Session(id="empty-session"), 4, 800) == ""


def test_history_keeps_key_facts_and_newest_turns_in_order():
    h = build_history(make_session(6), max_turns=3, max_tokens=800)
    assert h.startswith("Key facts: member in this conversation: [MEMBER_ID_1]; last service discussed: mri")
    assert "question 0" not in h and "question 2" not in h        # older than max_turns -> dropped
    assert h.index("question 3") < h.index("question 4") < h.index("question 5")


def test_history_respects_the_token_budget():
    s = make_session(6, answer_len=300)
    h = build_history(s, max_turns=6, max_tokens=250)
    assert estimate_tokens(h) <= 250
    assert "question 5" in h            # the newest turn always wins
    assert "question 0" not in h        # the oldest is trimmed first


def test_long_answers_are_clipped():
    h = build_history(make_session(1, answer_len=2000), max_turns=4, max_tokens=2000)
    assert h.endswith(" ...") and len(h) < 800


def test_history_never_contains_raw_member_ids():
    s = Session(id="phi-session", member_id="M1001")
    masked = remap_to_session(mask_pii("Does M1001 need prior auth?"), s)
    s.turns.append(Turn(question=masked.text, answer="[MEMBER_ID_1] needs prior auth."))
    assert "M1001" not in build_history(s, 4, 800)


# ---------------------------------------------------------------- store
def test_store_expires_idle_sessions(monkeypatch):
    store = SessionStore(ttl_seconds=60, max_sessions=10)
    s = store.get_or_create("abcdefgh")
    assert store.get("abcdefgh") is s
    s.updated_at = time.time() - 61
    assert store.get("abcdefgh") is None


def test_store_evicts_least_recently_used():
    store = SessionStore(ttl_seconds=0, max_sessions=2)
    store.get_or_create("session-a")
    store.get_or_create("session-b")
    store.get("session-a")                # a is now the most recent
    store.get_or_create("session-c")      # evicts b
    assert store.get("session-b") is None and store.get("session-a") and len(store) == 2


def test_store_rejects_bad_session_ids():
    with pytest.raises(ValueError):
        SessionStore(60, 10).get_or_create("../../etc")


def test_store_keeps_at_most_20_turns():
    store = SessionStore(60, 10)
    s = store.get_or_create("cap-turns")
    for i in range(25):
        store.add_turn(s, Turn(question=f"q{i}", answer="a", service="mri" if i == 3 else None))
    assert len(s.turns) == 20 and s.turns[0].question == "q5" and s.last_service == "mri"


# ---------------------------------------------------------------- end to end
@pytest.fixture
def fresh_sessions():
    get_session_store().clear()
    yield
    get_session_store().clear()


def test_follow_up_reuses_the_member_and_is_rewritten(wire_graph, fresh_sessions):
    llm = spy(wire_graph(
        ROUTE_MEMBER, MEMBER_ANSWER,                                           # turn 1: router, summarizer
        {"question": "What is the deductible on [MEMBER_ID_1]'s plan?"},        # turn 2: contextualize
        {"intent": "member", "service": None, "reason": "deductible"}, DEDUCTIBLE_ANSWER,
    ))
    first, _ = pipeline.ask("Does M1004 need prior auth for an MRI?", auto_approve=True)
    assert first.session_id and first.standalone_question is None   # first question: nothing to rewrite

    second, debug = pipeline.ask("What about their deductible?", session_id=first.session_id, auto_approve=True,
                                 include_debug=True)
    assert second.session_id == first.session_id
    assert second.standalone_question == "What is the deductible on [MEMBER_ID_1]'s plan?"
    assert debug["state"]["member_id"] == "M1004"                  # the member came from the session
    assert second.intent == "member" and "$250" in second.answer.answer
    assert "M1004" in second.answer.answer                         # unmasked for the user
    sent = all_prompts(llm)
    assert "M1004" not in sent                                     # ... but never sent to Claude
    assert "<history>" in sent and "Key facts: member in this conversation: [MEMBER_ID_1]" in sent


def test_follow_ups_skip_the_cache(wire_graph, fresh_sessions):
    wire_graph(ROUTE_POLICY, POLICY_ANSWER,
               {"question": "How often are screening mammograms covered?"}, ROUTE_POLICY, POLICY_ANSWER)
    first, _ = pipeline.ask("How often are screening mammograms covered?")
    # Same text as a follow-up: it must NOT be served from cache, because history can change its meaning.
    second, _ = pipeline.ask("How often are screening mammograms covered?", session_id=first.session_id)
    assert not second.cached and second.status == "completed"


def test_contextualize_failure_falls_back_to_the_question(wire_graph, fresh_sessions):
    wire_graph(ROUTE_POLICY, POLICY_ANSWER, "garbage", "more garbage", "still garbage", ROUTE_POLICY, POLICY_ANSWER)
    first, _ = pipeline.ask("How often are screening mammograms covered?", use_cache=False)
    second, debug = pipeline.ask("and for men?", session_id=first.session_id, use_cache=False, include_debug=True)
    assert second.status == "completed" and second.standalone_question is None
    assert any(e.startswith("contextualize_error") for e in debug["state"]["errors"])


def test_session_api(wire_graph, fresh_sessions):
    wire_graph(ROUTE_POLICY, POLICY_ANSWER)
    with TestClient(pipeline_app()) as client:
        body = client.post("/ask", json={"question": "How often are screening mammograms covered?",
                                         "use_cache": False}).json()
        sid = body["session_id"]
        info = client.get(f"/sessions/{sid}").json()
        assert info == {**info, "session_id": sid, "turns": 1, "has_member": False}
        assert "question" not in str(info).lower().replace("session", "")   # summary carries no text
        assert client.delete(f"/sessions/{sid}").status_code == 204
        assert client.get(f"/sessions/{sid}").status_code == 404
        assert client.get("/sessions/bad").status_code == 422          # pattern-validated
        bad = client.post("/ask", json={"question": "hello there", "session_id": "../x"})
        assert bad.status_code == 422


def pipeline_app():
    from app.api.main import app

    return app
