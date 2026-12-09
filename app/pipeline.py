"""The end-to-end request pipeline, shared by the FastAPI app and the eval script.

ask():     session -> PII mask -> injection check -> cache -> LangGraph -> (pause for review | answer) -> unmask
           -> remember the (masked) turn for follow-up questions
approve(): resume a paused run with the reviewer's decision
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from langgraph.types import Command
from langsmith import traceable

from app.agents.graph import get_graph
from app.agents.prompts import PROMPT_VERSION
from app.config import get_settings
from app.core.audit import audit
from app.core.cache import get_cache, make_key
from app.core.feedback import RECENT, AnswerRecord, new_response_id
from app.core.logging_config import get_logger
from app.core.memory import Turn, build_history, ensure_placeholder, get_session_store, remap_to_session
from app.core.tracing import redact_inputs, sum_usage
from app.guardrails import check_injection, extract_member_id, mask_pii, unmask
from app.guardrails.access import Principal, default_principal
from app.guardrails.llm_classifier import claude_injection_classifier
from app.llm_factory import active_provider_label
from app.schemas import AnswerJSON, AskResponse, SourceRef

log = get_logger(__name__)


@dataclass
class PendingRun:
    mapping: dict[str, str]
    masked_question: str
    pii_counts: dict[str, int]
    started: float
    created_at: float = field(default_factory=time.time)
    member_id: str | None = None  # for the audit trail of the approval (hashed there, never logged raw)


@dataclass
class Metrics:
    requests: int = 0
    cache_hits: int = 0
    blocked: int = 0
    pending_created: int = 0
    approvals: int = 0
    rejections: int = 0
    errors: int = 0
    total_latency_ms: int = 0
    total_cost_usd: float = 0.0
    total_tokens: int = 0

    def snapshot(self) -> dict:
        avg = self.total_latency_ms / self.requests if self.requests else 0
        return {**self.__dict__, "avg_latency_ms": round(avg), "total_cost_usd": round(self.total_cost_usd, 5),
                "pending_now": len(PENDING)}


PENDING: dict[str, PendingRun] = {}
METRICS = Metrics()
_LOCK = threading.Lock()


def _unmask_answer(answer: dict, mapping: dict[str, str]) -> AnswerJSON:
    a = AnswerJSON.model_validate(answer)
    return a.model_copy(update={
        "answer": unmask(a.answer, mapping),
        "follow_up_questions": [unmask(q, mapping) for q in a.follow_up_questions],
    })


def _sources(state: dict) -> list[SourceRef]:
    return [SourceRef(chunk_id=c["id"], source=c["source"], page=c["page"], score=c.get("rrf_score", 0.0),
                      rerank_score=c.get("rerank_score"), filter_match=c.get("filter_match", True))
            for c in state.get("retrieved") or []]


def _build_response(state: dict, thread_id: str, run: PendingRun, *, cached: bool = False) -> AskResponse:
    usage = sum_usage(state.get("usage") or [])
    paused = bool(state.get("__interrupt__"))
    raw = state.get("draft") if paused else state.get("final") or state.get("draft")
    decision = state.get("review_decision") or {}
    return AskResponse(
        status="pending_approval" if paused else "completed",
        thread_id=thread_id,
        intent=state.get("intent"),
        answer=_unmask_answer(raw, run.mapping) if raw else None,
        review_reasons=state.get("review_reasons") or [],
        reviewer=decision.get("reviewer"),
        masked_question=run.masked_question,
        pii_found=run.pii_counts,
        sources_considered=_sources(state),
        doc_filter=state.get("doc_filter"),
        cached=cached,
        latency_ms=int((time.perf_counter() - run.started) * 1000),
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        cost_usd=usage["cost_usd"],
        provider=active_provider_label(),
        message="Waiting for supervisor approval." if paused else None,
    )


def _finish(resp: AskResponse, masked_question: str, state: dict | None = None, *, count: bool = True) -> AskResponse:
    """Give the answer a response_id and remember it (masked) so the user can rate it via POST /feedback."""
    resp = resp.model_copy(update={"response_id": new_response_id()})
    raw = (state or {}).get("final") or (state or {}).get("draft") or {}
    text = raw.get("answer") or (resp.answer.answer if resp.answer else resp.message or "")
    cited = [c.chunk_id for c in resp.answer.citations] if resp.answer else []
    sources = [c.source for c in resp.answer.citations if c.page > 0] if resp.answer else []
    RECENT.add(AnswerRecord(response_id=resp.response_id, question=masked_question, answer=mask_pii(text).text,
                            status=resp.status, intent=resp.intent, cited=cited, sources=sources,
                            cached=resp.cached))
    if count:
        _record(resp)
    return resp


def _record(resp: AskResponse) -> None:
    with _LOCK:
        METRICS.requests += 1
        METRICS.total_latency_ms += resp.latency_ms
        METRICS.total_cost_usd += resp.cost_usd
        METRICS.total_tokens += resp.input_tokens + resp.output_tokens


def _audit_ask(principal: Principal, resp: AskResponse, member_id: str | None, state: dict | None = None) -> None:
    """One audit event per question: who asked, which member (hashed), which tools ran, what was denied."""
    state = state or {}
    calls = (state.get("tool_results") or {}).get("tool_calls") or []
    audit("ask", principal, member_id=member_id, status=resp.status, route=resp.intent,
          tools=[c["tool"] for c in calls if not c.get("error")] or None,
          denied=[e.split(": ", 1)[1] for e in state.get("errors") or [] if e.startswith("access_denied")] or None,
          response_id=resp.response_id, thread_id=resp.thread_id, cached=resp.cached or None)


def _remember(session, masked_question: str, state: dict, resp: AskResponse) -> None:
    """Store the turn (masked text only) so the next question in this session can be a follow-up."""
    raw = state.get("final") or state.get("draft") or {}
    answer = raw.get("answer") or (mask_pii(resp.answer.answer).text if resp.answer else "")
    if answer:
        get_session_store().add_turn(session, Turn(question=masked_question, answer=answer,
                                                   intent=resp.intent, service=state.get("service")))


@traceable(name="benefitiq_ask", run_type="chain", process_inputs=redact_inputs)
def ask(question: str, member_id: str | None = None, *, use_cache: bool = True, auto_approve: bool = False,
        include_debug: bool = False, session_id: str | None = None,
        principal: Principal | None = None) -> tuple[AskResponse, dict]:
    """Returns (response, debug). debug holds raw state for the eval script; the API ignores it.

    session_id: pass the one returned by the previous answer to ask a follow-up; None starts a new session.
    principal: who is asking (role decides which member tools may run); None = DEFAULT_ROLE.
    """
    s = get_settings()
    started = time.perf_counter()
    principal = principal or default_principal()

    # 0. Session: a follow-up without a member ID reuses the member from earlier in the conversation.
    session = get_session_store().get_or_create(session_id)
    member_id = member_id or extract_member_id(question)
    if member_id:
        session.member_id = member_id
    else:
        member_id = session.member_id

    # 1. PII / PHI masking first - nothing after this line (classifier, LLM, cache, logs) sees raw identifiers.
    #    Placeholders are numbered per SESSION, so M1001 is [MEMBER_ID_1] in every turn of this chat.
    masked = remap_to_session(mask_pii(question), session)
    if member_id:
        ensure_placeholder(session, "MEMBER_ID", member_id)
        masked.mapping = dict(session.mapping)
    history = build_history(session, s.memory_max_turns, s.memory_max_tokens)
    run = PendingRun(mapping=masked.mapping, masked_question=masked.text, pii_counts=masked.counts,
                     started=started, member_id=member_id)

    # 2. Prompt-injection guard (rules always; Claude classifier if INJECTION_LLM_CHECK=true)
    inj = check_injection(masked.text, classifier=claude_injection_classifier if s.injection_llm_check else None)
    if inj.blocked:
        resp = AskResponse(status="blocked", message="This request was blocked by the safety filter "
                           f"({', '.join(inj.reasons)}). Please ask a benefits or coverage question.",
                           pii_found=masked.counts, latency_ms=int((time.perf_counter() - started) * 1000),
                           session_id=session.id)
        with _LOCK:
            METRICS.blocked += 1
        resp = _finish(resp, masked.text)
        _audit_ask(principal, resp, member_id)
        return resp, {"blocked_reasons": inj.reasons}

    # 3. Cache (only general policy answers are ever stored; never for follow-ups, which depend on history)
    key = make_key(masked.text, active_provider_label(), PROMPT_VERSION, s.retrieval_top_k,
                   retrieval=f"filter={s.metadata_filtering}|rerank={s.reranker}")
    cacheable = use_cache and not member_id and not history
    if cacheable:
        hit = get_cache().get(key)
        if hit:
            resp = AskResponse.model_validate(hit).model_copy(update={
                "cached": True, "latency_ms": int((time.perf_counter() - started) * 1000),
                "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "thread_id": None,
                "session_id": session.id})
            with _LOCK:
                METRICS.cache_hits += 1
            _remember(session, masked.text, {}, resp)
            resp = _finish(resp, masked.text)
            _audit_ask(principal, resp, member_id)
            return resp, {}

    # 4. Run the multi-agent graph
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "run_name": "benefitiq_graph"}
    graph = get_graph()
    try:
        state = graph.invoke({"question": masked.text, "member_id": member_id, "history": history,
                              "role": principal.role, "allowed_tools": sorted(principal.tools)}, config)
        if state.get("__interrupt__") and auto_approve:
            state = graph.invoke(Command(resume={"approved": True, "reviewer": "auto-eval", "note": None}), config)
    except Exception as exc:  # noqa: BLE001 - never leak a stack trace to the user
        log.exception("Graph failed")
        with _LOCK:
            METRICS.errors += 1
        resp = AskResponse(status="error", message=f"Something went wrong: {type(exc).__name__}. Please retry.",
                           latency_ms=int((time.perf_counter() - started) * 1000), session_id=session.id)
        resp = _finish(resp, masked.text)
        _audit_ask(principal, resp, member_id)
        return resp, {"exception": repr(exc)}

    resp = _build_response(state, thread_id, run)
    rewritten = state.get("question") if state.get("question") != masked.text else None
    resp = resp.model_copy(update={"session_id": session.id, "standalone_question": rewritten})
    if resp.status == "pending_approval":
        PENDING[thread_id] = run
        with _LOCK:
            METRICS.pending_created += 1
    elif cacheable and resp.intent in ("policy", "out_of_scope") and not state.get("errors"):
        get_cache().set(key, resp.model_dump(exclude={"session_id", "standalone_question"}))
    _remember(session, masked.text, state, resp)
    resp = _finish(resp, masked.text, state)
    _audit_ask(principal, resp, member_id, state)
    debug = {"state": state} if include_debug else {}
    return resp, debug


@traceable(name="benefitiq_approve", run_type="chain")
def approve(thread_id: str, approved: bool, reviewer: str, note: str | None = None,
            principal: Principal | None = None) -> AskResponse:
    """Resume a paused run. The API checks the caller may approve (supervisor) before calling this."""
    run = PENDING.pop(thread_id, None)
    if run is None:
        raise KeyError(thread_id)
    run.started = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id}}
    state = get_graph().invoke(
        Command(resume={"approved": approved, "reviewer": reviewer, "note": note}), config
    )
    with _LOCK:
        if approved:
            METRICS.approvals += 1
        else:
            METRICS.rejections += 1
    resp = _finish(_build_response(state, thread_id, run), run.masked_question, state, count=False)
    audit("approve" if approved else "reject", principal or default_principal(), member_id=run.member_id,
          thread_id=thread_id, reviewer=reviewer, response_id=resp.response_id)
    return resp
