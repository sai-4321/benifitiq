"""The agents. Each function is one LangGraph node: it receives the shared state and
returns only the keys it wants to change.

contextualize -> rewrites a follow-up into a standalone question using the chat history (skipped if none)
router      -> decides the path (policy / member / both / out_of_scope)
retriever   -> hybrid search over Medicare booklets
lookup      -> calls MCP tools for the member's plan data
summarizer  -> writes the JSON answer with citations (validated + retried)
refuse      -> polite out-of-scope answer, no LLM call
human_review-> pauses the graph (interrupt) until a supervisor approves or rejects
"""
from __future__ import annotations

import json
import re

from langgraph.types import interrupt

from app.agents.claims_intent import claims_query
from app.agents.mcp_client import ToolAccessDenied, ToolCallError, run_member_lookup
from app.agents.prompts import CONTEXTUALIZE_SYSTEM, ROUTER_SYSTEM, SUMMARIZER_SYSTEM
from app.agents.state import AgentState
from app.agents.tool_intent import plan_extra_tools
from app.config import get_settings
from app.core.logging_config import get_logger
from app.core.structured_output import StructuredOutputError, invoke_structured
from app.llm_factory import get_llm
from app.rag.filters import infer_categories
from app.rag.hybrid_retriever import get_retriever
from app.schemas import AnswerJSON, Citation, RouteDecision, StandaloneQuestion

log = get_logger(__name__)

# Keyword fallback used only if the router LLM call fails completely.
SERVICE_KEYWORDS = {
    "mri": ["mri", "magnetic resonance"],
    "ct_scan": ["ct scan", "cat scan", "ct "],
    "specialist_visit": ["specialist", "cardiologist", "dermatologist", "orthopedic"],
    "physical_therapy": ["physical therapy", "physiotherapy", " pt "],
    "durable_medical_equipment": ["walker", "wheelchair", "dme", "durable medical", "hospital bed", "oxygen"],
    "home_health": ["home health"],
    "skilled_nursing": ["skilled nursing", "snf"],
    "outpatient_surgery": ["outpatient surgery", "surgery"],
    "sleep_study": ["sleep study", "sleep apnea"],
    "genetic_testing": ["genetic test", "genetic testing"],
}


def heuristic_route(question: str, member_id: str | None) -> RouteDecision:
    q = f" {question.lower()} "
    service = next((svc for svc, words in SERVICE_KEYWORDS.items() if any(w in q for w in words)), None)
    if member_id:
        member_only = re.search(r"\b(copay|deductible|out-of-pocket|oop|status|active|plan type)\b", q)
        return RouteDecision(intent="member" if member_only else "both", service=service, reason="heuristic")
    return RouteDecision(intent="policy", service=service, reason="heuristic")


# ------------------------------------------------------------------ contextualize (BIQ-21)
def contextualize_node(state: AgentState) -> dict:
    """Follow-up -> standalone question, so the router, retriever and summarizer don't need the history.

    "What about their deductible?" + history -> "What is the deductible for [MEMBER_ID_1]'s plan?"
    No history = first question = no LLM call. On any error the original question is used.
    """
    question, history = state["question"], state.get("history") or ""
    if not history:
        return {"original_question": question}
    try:
        result, usage = invoke_structured(
            get_llm(), CONTEXTUALIZE_SYSTEM, f"<history>\n{history}\n</history>\n\n<question>\n{question}\n</question>",
            StandaloneQuestion, node="contextualize",
        )
        rewritten = result.question.strip() or question
        log.info("Follow-up rewritten (%d -> %d chars)", len(question), len(rewritten))
        return {"question": rewritten, "original_question": question, "usage": usage, "trace": ["contextualize"]}
    except Exception as exc:  # noqa: BLE001 - a failed rewrite must not fail the question
        log.warning("Contextualize failed, using the question as asked: %s", exc)
        return {"original_question": question, "errors": [f"contextualize_error: {exc}"[:200]],
                "trace": ["contextualize"]}


# ------------------------------------------------------------------ router
def router_node(state: AgentState) -> dict:
    question, member_id = state["question"], state.get("member_id")
    member_note = "A member ID WAS provided." if member_id else "No member ID was provided."
    try:
        decision, usage = invoke_structured(
            get_llm(), ROUTER_SYSTEM, f"{member_note}\n<question>\n{question}\n</question>", RouteDecision,
            node="router",
        )
        errors: list[str] = []
    except Exception as exc:  # noqa: BLE001 - routing must never take the app down
        log.warning("Router LLM failed, using keyword heuristic: %s", exc)
        decision, usage, errors = heuristic_route(question, member_id), [], [f"router_fallback: {exc}"[:200]]
    # A member's claims-history question ("Has [MEMBER_ID_1] had a mammogram?") reads like a policy question,
    # but answering it needs the member lookup. Upgrade policy -> both so the lookup agent runs too.
    # The same holds for cost, deductible, drug, network and plan-comparison questions about a member (BIQ-24).
    if member_id and decision.intent == "policy" and (claims_query(question)[0] or plan_extra_tools(question)):
        reason = (decision.reason + " (+member lookup)")[:300]
        decision = decision.model_copy(update={"intent": "both", "reason": reason})
    log.info("Route -> %s (service=%s)", decision.intent, decision.service)
    return {"intent": decision.intent, "service": decision.service, "route_reason": decision.reason,
            "usage": usage, "errors": errors, "trace": ["router"]}


# ------------------------------------------------------------------ retriever
def retriever_node(state: AgentState) -> dict:
    s = get_settings()
    categories = infer_categories(state["question"], state.get("service")) if s.metadata_filtering else None
    try:
        hits = get_retriever().retrieve(state["question"], top_k=s.retrieval_top_k, categories=categories)
        return {"retrieved": hits, "doc_filter": categories, "trace": ["retriever"]}
    except Exception as exc:  # noqa: BLE001
        log.error("Retrieval failed: %s", exc)
        return {"retrieved": [], "doc_filter": categories, "errors": [f"retrieval_error: {exc}"[:200]],
                "trace": ["retriever"]}


# ------------------------------------------------------------------ lookup (MCP)
def lookup_node(state: AgentState) -> dict:
    member_id = state.get("member_id")
    if not member_id:
        return {"tool_results": None, "tool_error": "No member ID was provided. Ask the user for the member ID "
                "(format M1234).", "trace": ["lookup"]}
    try:
        wants_claims, claims_service, months = claims_query(state.get("question", ""))
        claims_args = None
        if wants_claims:
            claims_args = {"months": months, **({"service": claims_service} if claims_service else {})}
        allowed = state.get("allowed_tools")
        extras = plan_extra_tools(state.get("question", ""), state.get("service"))
        results = run_member_lookup(member_id, state.get("service"), claims_args=claims_args,
                                    allowed_tools=frozenset(allowed) if allowed is not None else None,
                                    extras=extras or None)
        denied = [f"access_denied: {c['tool']}" for c in results.get("tool_calls", [])
                  if c.get("error") == "not_permitted"]
        return {"tool_results": results, "tool_error": None, "errors": denied, "trace": ["lookup"]}
    except ToolAccessDenied as exc:
        log.info("Lookup denied by role: %s", exc.tool)
        return {"tool_results": None, "tool_error": f"The caller's role ({state.get('role', 'unknown')}) is not "
                "allowed to view member plan data. Answer only the general policy part, and say a care agent "
                "can look up the member's plan.", "errors": [f"access_denied: {exc.tool}"], "trace": ["lookup"]}
    except ToolCallError as exc:
        log.warning("Lookup failed: %s", exc)
        return {"tool_results": None, "tool_error": str(exc)[:300], "errors": [f"lookup_error: {exc}"[:200]],
                "trace": ["lookup"]}


# ------------------------------------------------------------------ summarizer
def _format_context(chunks: list[dict]) -> str:
    if not chunks:
        return "(no policy excerpts were retrieved)"
    return "\n\n".join(
        f"[chunk_id={c['id']} | source={c['source']} | page={c['page']}]\n{c['text']}" for c in chunks
    )


def _format_member_data(state: AgentState) -> str:
    if state.get("tool_error"):
        return f"TOOL ERROR: {state['tool_error']}"
    results = state.get("tool_results")
    if not results:
        return "(no member data requested)"
    # Tool results echo the raw member ID back. Strip it here, at the prompt boundary, so tool data
    # can never undo the PII masking (the question already refers to the member as [MEMBER_ID_n]).
    member = {k: v for k, v in (results.get("member") or {}).items() if k != "member_id"}
    view = {
        "TOOL:get_member_plan": member,
        "TOOL:get_plan_benefits": results.get("benefits"),
    }
    if results.get("prior_auth"):
        view["TOOL:check_prior_auth"] = results["prior_auth"]
    for tool, data in (results.get("extras") or {}).items():
        if data.get("available") is False:
            view[f"TOOL:{tool}"] = {"available": False, "note": (
                "The caller's role is not allowed to use this lookup." if data.get("reason") == "not_permitted"
                else "This lookup is temporarily unavailable.")}
        else:
            view[f"TOOL:{tool}"] = {k: v for k, v in data.items() if k != "member_id"}
    claims = results.get("claims")
    if claims is not None:
        if claims.get("available"):
            view["TOOL:get_claims_summary"] = {k: claims[k] for k in (
                "source", "window", "service_filter", "claims_in_window", "matching_lines", "most_recent", "lines",
                "truncated") if k in claims}
        else:
            view["TOOL:get_claims_summary"] = {"available": False, "note": (
                "This member has not connected Medicare claims (Blue Button), so claims history is unavailable."
                if claims.get("reason") == "not_connected"
                else "The caller's role is not allowed to view claims history (care managers can)."
                if claims.get("reason") == "not_permitted"
                else "Medicare claims history is temporarily unavailable.")}
    return json.dumps(view, indent=2)


def validate_citations(answer: AnswerJSON, state: AgentState) -> tuple[AnswerJSON, int]:
    """Drop citations that point at chunks we never retrieved; fix source/page from the real chunk."""
    by_id = {c["id"]: c for c in state.get("retrieved") or []}
    tool_ids = set()
    if state.get("tool_results"):
        tool_ids = {"TOOL:get_member_plan", "TOOL:get_plan_benefits"}
        if state["tool_results"].get("prior_auth"):
            tool_ids.add("TOOL:check_prior_auth")
        if (state["tool_results"].get("claims") or {}).get("available"):
            tool_ids.add("TOOL:get_claims_summary")
        tool_ids |= {f"TOOL:{t}" for t, d in (state["tool_results"].get("extras") or {}).items()
                     if d.get("available") is not False}
    kept: list[Citation] = []
    dropped = 0
    for cit in answer.citations:
        if cit.chunk_id in by_id:
            real = by_id[cit.chunk_id]
            kept.append(cit.model_copy(update={"source": real["source"], "page": real["page"]}))
        elif cit.chunk_id in tool_ids:
            kept.append(cit.model_copy(update={"source": cit.chunk_id.split(":", 1)[1], "page": 0}))
        else:
            dropped += 1
    return answer.model_copy(update={"citations": kept}), dropped


def summarizer_node(state: AgentState) -> dict:
    s = get_settings()
    user_prompt = (
        f"<question>\n{state['question']}\n</question>\n\n"
        f"<context>\n{_format_context(state.get('retrieved') or [])}\n</context>\n\n"
        f"<member_data>\n{_format_member_data(state)}\n</member_data>"
    )
    errors: list[str] = []
    try:
        answer, usage = invoke_structured(get_llm(), SUMMARIZER_SYSTEM, user_prompt, AnswerJSON, node="summarizer")
    except (StructuredOutputError, Exception) as exc:  # noqa: BLE001
        log.error("Summarizer failed: %s", exc)
        fallback = AnswerJSON(
            answer="I couldn't generate a reliable answer right now. Please try again in a moment, or check "
                   "the Medicare.gov booklets directly.",
            citations=[], confidence=0.0, needs_human_review=False,
        )
        return {"draft": fallback.model_dump(), "review_required": False, "review_reasons": [],
                "errors": [f"summarizer_error: {exc}"[:200]], "trace": ["summarizer"]}

    answer, dropped = validate_citations(answer, state)
    if dropped:
        errors.append(f"dropped_{dropped}_invalid_citations")
    if not answer.citations and answer.confidence > 0.3:
        answer = answer.model_copy(update={"confidence": 0.3})  # uncited answers are never "confident"

    reasons: list[str] = []
    if state.get("intent") in ("member", "both") and state.get("tool_results"):
        reasons.append("Member-specific answer (uses this member's plan data)")
    if answer.confidence < s.hitl_confidence_threshold:
        reasons.append(f"Low confidence ({answer.confidence:.2f} < {s.hitl_confidence_threshold})")
    if answer.needs_human_review:
        reasons.append("Model flagged this answer for review")
    return {"draft": answer.model_dump(), "review_required": bool(reasons), "review_reasons": reasons,
            "usage": usage, "errors": errors, "trace": ["summarizer"]}


# ------------------------------------------------------------------ refuse
def refuse_node(state: AgentState) -> dict:
    answer = AnswerJSON(
        answer="I can only help with health-plan benefits, Medicare coverage, and member plan questions. "
               "Please rephrase your question about coverage, costs, enrollment, or prior authorization.",
        citations=[], confidence=1.0, needs_human_review=False,
    )
    return {"draft": answer.model_dump(), "final": answer.model_dump(), "review_required": False,
            "review_reasons": [], "trace": ["refuse"]}


# ------------------------------------------------------------------ human in the loop
def human_review_node(state: AgentState) -> dict:
    if not state.get("review_required"):
        return {"final": state["draft"], "trace": ["human_review(skipped)"]}

    # Pause here. The API returns "pending_approval"; the graph resumes when
    # /approve calls graph.invoke(Command(resume={...})). Code above this line re-runs
    # on resume, so it must have no side effects.
    decision = interrupt({"draft": state["draft"], "reasons": state.get("review_reasons", [])})

    if decision.get("approved"):
        final = dict(state["draft"])
    else:
        note = decision.get("note") or "no note given"
        final = AnswerJSON(
            answer=f"A reviewer ({decision.get('reviewer', 'unknown')}) did not approve this answer. Reason: {note}. "
                   "Please escalate to a benefits specialist.",
            citations=[], confidence=0.0, needs_human_review=False,
        ).model_dump()
    return {"final": final, "review_decision": decision, "trace": ["human_review"]}
