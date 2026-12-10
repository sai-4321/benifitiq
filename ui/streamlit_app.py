"""BenefitIQ web UI. Talks to the FastAPI backend over HTTP only (no direct imports),
exactly like a real front end would.

Run:  streamlit run ui/streamlit_app.py      -> opens http://localhost:8501
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
ROLES = ["viewer", "care_agent", "care_manager", "supervisor", "auditor"]
TIMEOUT = 180

SAMPLES = [
    ("What does Medicare Part B cover?", ""),
    ("How often does Medicare cover a screening mammogram?", ""),
    ("What is the specialist copay for member M1001?", "M1001"),
    ("Does member M1002 need prior authorization for an MRI?", "M1002"),
    ("Member M1003 needs a walker. Does Medicare cover it and does their plan need prior auth?", "M1003"),
    ("Has member M1001 had a mammogram in the last year?", "M1001"),
    ("How much will member M1002 pay for an MRI, and how much deductible is left?", "M1002"),
    ("Is Ozempic covered for member M1003, and what tier is it?", "M1003"),
    ("Find an in-network cardiologist in Plano for member M1002", "M1002"),
    ("Follow-up: what about their deductible?", ""),
]

st.set_page_config(page_title="BenefitIQ", page_icon="🩺", layout="wide")
st.session_state.setdefault("result", None)
st.session_state.setdefault("question", "")
st.session_state.setdefault("member_id", "")
st.session_state.setdefault("role", "supervisor")    # demo default: can ask, see claims and approve
st.session_state.setdefault("user_id", "demo.user")
st.session_state.setdefault("session_id", None)   # conversation memory lives on the server, keyed by this id
st.session_state.setdefault("conversation", [])   # (question, answer) pairs shown on screen


def call_api(method: str, path: str, **kwargs):
    # Demo identity headers. A real front end sends an SSO token and the API reads the role from its claims.
    headers = {"X-User-Id": st.session_state.user_id or "demo.user", "X-User-Role": st.session_state.role}
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT, headers=headers, **kwargs)
        r.raise_for_status()
        return r.json(), None
    except requests.ConnectionError:
        return None, f"Cannot reach the API at {API_URL}. Is uvicorn running?"
    except requests.HTTPError as exc:
        detail = exc.response.json().get("detail", exc.response.text) if exc.response is not None else str(exc)
        return None, f"API error: {detail}"
    except requests.Timeout:
        return None, "The API took too long to answer. Try again."


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Signed in as (demo)")
    st.selectbox("Role", ROLES, key="role",
                 help="viewer: policy only - care_agent: + member plan tools - care_manager: + claims history - "
                      "supervisor: + approve answers - auditor: audit log only")
    st.text_input("User ID", key="user_id")
    st.header("System status")
    health, err = call_api("GET", "/health")
    if err:
        st.error(err)
    else:
        # A plain if/else, not `a if cond else b` on one line: Streamlit "magic" renders the value of any bare
        # expression, so the one-liner dumped DeltaGenerator's help text into the sidebar.
        if health["status"] == "ok":
            st.success(f"API {health['status']}")
        else:
            st.warning("API degraded")
        st.caption(f"LLM: {health['provider']}  \nEmbeddings: {health['embedding_provider']}  \n"
                   f"Indexed chunks: {health['indexed_chunks']}  \nMember DB: {health['member_db']}  \n"
                   f"LangSmith: {health['langsmith_tracing']}")
    metrics, _ = call_api("GET", "/metrics")
    if metrics:
        st.header("Session metrics")
        c1, c2 = st.columns(2)
        c1.metric("Requests", metrics["requests"])
        c2.metric("Cache hits", metrics["cache_hits"])
        c1.metric("Blocked", metrics["blocked"])
        c2.metric("Pending", metrics["pending_now"])
        st.metric("Avg latency", f"{metrics['avg_latency_ms']} ms")
        st.metric("Total cost", f"${metrics['total_cost_usd']:.4f}")
    st.header("Demo questions")
    for q, mid in SAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state.question = q.removeprefix("Follow-up: ").capitalize() if q.startswith("Follow-up") else q
            st.session_state.member_id = mid
    st.caption("All member data is synthetic. Policy text is from public Medicare.gov booklets.")

# ---------------- main ----------------
st.title("🩺 BenefitIQ - Health Plan Benefits & Policy Assistant")
st.write("Ask a Medicare coverage question, or include a synthetic member ID (M1001-M1050) for plan details. "
         "Follow-up questions remember the conversation.")

if st.session_state.conversation:
    with st.expander(f"Conversation so far ({len(st.session_state.conversation)} turns)", expanded=False):
        for q, a in st.session_state.conversation:
            st.markdown(f"**You:** {q}  \n**BenefitIQ:** {a}")
    if st.button("🔄 New conversation"):
        if st.session_state.session_id:
            call_api("DELETE", f"/sessions/{st.session_state.session_id}")
        st.session_state.session_id, st.session_state.conversation, st.session_state.result = None, [], None
        st.rerun()

with st.form("ask_form"):
    question = st.text_area("Question", key="question", height=90)
    c1, c2 = st.columns([1, 3])
    member_id = c1.text_input("Member ID (optional)", key="member_id", placeholder="M1001")
    use_cache = c2.checkbox("Use response cache", value=True)
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    payload = {"question": question.strip(), "use_cache": use_cache}
    if member_id.strip():
        payload["member_id"] = member_id.strip().upper()
    if st.session_state.session_id:
        payload["session_id"] = st.session_state.session_id
    with st.spinner("Agents working: router -> retriever / MCP lookup -> summarizer ..."):
        data, err = call_api("POST", "/ask", json=payload)
    if err:
        st.error(err)
    st.session_state.result = data
    if data and data.get("session_id"):
        st.session_state.session_id = data["session_id"]
        if data.get("answer"):
            st.session_state.conversation.append((question.strip(), data["answer"]["answer"]))


def render(res: dict) -> None:
    status = res["status"]
    if status == "blocked":
        st.error(f"🛡️ {res['message']}")
        return
    if status == "error":
        st.error(res.get("message", "Error"))
        return

    if status == "pending_approval":
        st.warning("⏸️ Human review required before this answer is released.")
        for r in res["review_reasons"]:
            st.write(f"- {r}")
    elif res.get("cached"):
        st.info("⚡ Served from cache ($0, no LLM call)")

    ans = res.get("answer") or {}
    st.subheader("Draft answer (not yet released)" if status == "pending_approval" else "Answer")
    st.write(ans.get("answer", ""))
    st.progress(min(max(ans.get("confidence", 0.0), 0.0), 1.0), text=f"Confidence {ans.get('confidence', 0):.2f}")
    if res.get("reviewer"):
        st.caption(f"Reviewed by: {res['reviewer']}")

    if ans.get("citations"):
        st.subheader("Citations")
        for c in ans["citations"]:
            where = f"{c['source']} - page {c['page']}" if c["page"] else f"Member tool: {c['source']}"
            st.markdown(f"**{where}**  \n> {c.get('quote', '')}")

    cols = st.columns(5)
    cols[0].metric("Route", res.get("intent") or "-")
    cols[1].metric("Latency", f"{res['latency_ms']} ms")
    cols[2].metric("Tokens", res["input_tokens"] + res["output_tokens"])
    cols[3].metric("Cost", f"${res['cost_usd']:.5f}")
    cols[4].metric("PII masked", sum(res.get("pii_found", {}).values()))

    if res.get("response_id") and status == "completed":
        rated = st.session_state.get("rated", {})
        if res["response_id"] in rated:
            st.caption(f"Thanks for the feedback ({'👍' if rated[res['response_id']] == 'up' else '👎'}).")
        else:
            st.caption("Was this answer helpful?")
            comment = st.text_input("Comment (optional, helps us fix bad answers)", key=f"fb_{res['response_id']}")
            up, down, _ = st.columns([1, 1, 4])
            rating = None
            if up.button("👍", key=f"up_{res['response_id']}"):
                rating = "up"
            if down.button("👎", key=f"down_{res['response_id']}"):
                rating = "down"
            if rating:
                _, err = call_api("POST", "/feedback", json={"response_id": res["response_id"], "rating": rating,
                                                             "comment": comment or None})
                if err:
                    st.error(err)
                else:
                    st.session_state.setdefault("rated", {})[res["response_id"]] = rating
                    st.rerun()

    with st.expander("What the LLM saw (masked question) and retrieved sources"):
        st.code(res.get("masked_question") or "", language=None)
        if res.get("standalone_question"):
            st.caption("Follow-up rewritten with the conversation history:")
            st.code(res["standalone_question"], language=None)
        if res.get("doc_filter"):
            st.caption(f"Metadata filter: searched {', '.join(res['doc_filter'])} booklets")
        for s in res.get("sources_considered", []):
            line = f"{s['chunk_id']}  |  {s['source']} p.{s['page']}  |  RRF {s['score']:.4f}"
            if s.get("rerank_score") is not None:
                line += f"  |  rerank {s['rerank_score']:.2f}"
            if not s.get("filter_match", True):
                line += "  |  (backfill)"
            st.write(line)

    if status == "pending_approval":
        st.divider()
        st.subheader("Supervisor review")
        reviewer = st.text_input("Reviewer name", value="Supervisor")
        note = st.text_input("Note (required when rejecting)")
        a, b = st.columns(2)
        decision = None
        if a.button("✅ Approve", type="primary", use_container_width=True):
            decision = True
        if b.button("❌ Reject", use_container_width=True):
            decision = False
        if decision is not None:
            data, err = call_api("POST", "/approve", json={"thread_id": res["thread_id"], "approved": decision,
                                                         "reviewer": reviewer or "Supervisor", "note": note or None})
            if err:
                st.error(err)
            else:
                st.session_state.result = data
                st.rerun()


if st.session_state.result:
    render(st.session_state.result)


if st.session_state.role == "auditor":
    st.divider()
    st.subheader("🔎 Audit log")
    trail, err = call_api("GET", "/audit", params={"limit": 30})
    if err:
        st.error(err)
    elif trail:
        ok = trail["integrity"]["ok"]
        if ok:
            st.success(f"Hash chain intact ({trail['integrity']['entries']} entries)")
        else:
            st.error(f"Hash chain BROKEN at entry {trail['integrity']['first_bad_seq']}")
        st.dataframe([{k: e.get(k) for k in ("seq", "event", "user", "role", "member_ref", "status", "route",
                                             "tools", "denied", "action")} for e in reversed(trail["entries"])],
                     use_container_width=True)
