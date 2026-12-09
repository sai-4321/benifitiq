"""BIQ-23: role-based tool access (client + MCP server) and the hash-chained audit log. No AWS calls."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import pipeline
from app.agents.mcp_client import ToolAccessDenied, run_member_lookup
from app.core.audit import AuditLog, get_audit_log, member_ref
from app.guardrails.access import (
    ALL_TOOLS,
    PLAN_TOOLS,
    AccessDenied,
    Principal,
    check_tool_allowed,
    tools_from_env,
)
from app.mcp_server import server
from tests.test_graph_routing import MEMBER_ANSWER, POLICY_ANSWER

ROUTE_MEMBER = {"intent": "member", "service": "mri", "reason": "member"}
ROUTE_POLICY = {"intent": "policy", "service": None, "reason": "general"}
NOT_FOUND = {"answer": "I can't view this member's plan with your role.", "citations": [], "confidence": 0.2}


def hdr(role: str, user: str = "test.user") -> dict:
    return {"X-User-Id": user, "X-User-Role": role}


@pytest.fixture
def audit_file(tmp_path, set_settings):
    set_settings(audit_dir=str(tmp_path / "audit"))
    return get_audit_log()


@pytest.fixture
def client():
    from app.api.main import app

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------- roles
def test_role_matrix_is_least_privilege():
    assert Principal("u1", "viewer").tools == frozenset()
    assert Principal("u1", "care_agent").tools == frozenset(PLAN_TOOLS)
    assert "get_claims_summary" in Principal("u1", "care_manager").tools
    assert Principal("u1", "auditor").tools == frozenset()
    assert Principal("u1", "supervisor").can("approve") and not Principal("u1", "care_manager").can("approve")
    assert Principal("u1", "auditor").can("read_audit") and not Principal("u1", "supervisor").can("read_audit")
    with pytest.raises(AccessDenied):
        Principal("u1", "care_agent").require("approve")


@pytest.mark.parametrize("user,role", [("u1", "admin"), ("bad user!", "viewer"), ("", "viewer")])
def test_principal_validation(user, role):
    with pytest.raises(ValueError):
        Principal(user, role)


def test_server_allow_list_defaults_to_deny(monkeypatch):
    monkeypatch.delenv("BENEFITIQ_ALLOWED_TOOLS", raising=False)
    assert tools_from_env() == frozenset()
    monkeypatch.setenv("BENEFITIQ_ALLOWED_TOOLS", "*")
    assert tools_from_env() == frozenset(ALL_TOOLS)
    monkeypatch.setenv("BENEFITIQ_ALLOWED_TOOLS", "get_member_plan, get_plan_benefits")
    assert tools_from_env() == {"get_member_plan", "get_plan_benefits"}
    with pytest.raises(AccessDenied):
        check_tool_allowed("get_claims_summary")


def test_mcp_tool_refuses_when_not_on_the_allow_list(member_db, monkeypatch):
    monkeypatch.setenv("BENEFITIQ_ALLOWED_TOOLS", "get_member_plan")
    assert server.get_member_plan("M1001")["plan_id"] == "PLN-001"
    with pytest.raises(AccessDenied):
        server.get_plan_benefits("PLN-001")


async def test_server_process_enforces_its_own_allow_list(member_db):
    """Defense in depth: even if the agent asked for a tool, the server started for this role refuses it."""
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    from app.agents.mcp_client import _server_params

    async with stdio_client(_server_params(frozenset({"get_member_plan"}))) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            ok = await session.call_tool("get_member_plan", {"member_id": "M1001"})
            denied = await session.call_tool("get_plan_benefits", {"plan_id": "PLN-001"})
    assert not ok.isError
    assert denied.isError and "not allowed" in denied.content[0].text


def test_client_denies_member_tools_before_starting_the_server(member_db):
    with pytest.raises(ToolAccessDenied) as exc:
        run_member_lookup("M1001", allowed_tools=frozenset())
    assert exc.value.tool == "get_member_plan"


def test_care_agent_gets_plan_data_but_not_claims(member_db):
    result = run_member_lookup("M1001", "mri", claims_args={"months": 12}, allowed_tools=frozenset(PLAN_TOOLS))
    assert result["member"]["plan_id"] == "PLN-001" and result["prior_auth"] is not None
    assert result["claims"] == {"available": False, "reason": "not_permitted"}


# ---------------------------------------------------------------- agents + pipeline
def test_viewer_member_question_is_answered_without_member_data(wire_graph, audit_file):
    wire_graph(ROUTE_MEMBER, NOT_FOUND)
    resp, debug = pipeline.ask("Does M1002 need prior auth for an MRI?", principal=Principal("v1", "viewer"),
                               include_debug=True)
    state = debug["state"]
    assert state["tool_results"] is None and "not allowed to view member plan data" in state["tool_error"]
    assert "Member-specific answer" not in " ".join(resp.review_reasons)   # no member data reached the answer
    event = audit_file.entries()[-1]
    assert event["event"] == "ask" and event["role"] == "viewer" and event["denied"] == ["get_member_plan"]


def test_care_agent_claims_question_is_denied_claims_only(wire_graph, audit_file):
    wire_graph(ROUTE_POLICY, MEMBER_ANSWER)
    _, debug = pipeline.ask("Has member M1003 had a mammogram in the last year?",
                            principal=Principal("a1", "care_agent"), include_debug=True, auto_approve=True)
    claims = debug["state"]["tool_results"]["claims"]
    assert claims == {"available": False, "reason": "not_permitted"}
    event = [e for e in audit_file.entries() if e["event"] == "ask"][-1]
    assert event["denied"] == ["get_claims_summary"]
    assert set(event["tools"]) == {"get_member_plan", "get_plan_benefits"}


# ---------------------------------------------------------------- API
def test_only_supervisors_can_approve(client, wire_graph, audit_file):
    wire_graph(ROUTE_MEMBER, MEMBER_ANSWER)
    body = client.post("/ask", json={"question": "Does member M1002 need prior auth for an MRI?"},
                       headers=hdr("care_agent", "agent.1")).json()
    assert body["status"] == "pending_approval"
    payload = {"thread_id": body["thread_id"], "approved": True, "reviewer": "me"}
    assert client.post("/approve", json=payload, headers=hdr("care_agent")).status_code == 403
    assert client.get("/pending", headers=hdr("care_manager")).status_code == 403
    assert client.post("/approve", json=payload, headers=hdr("supervisor", "lead.1")).json()["status"] == "completed"
    events = [(e["event"], e["user"]) for e in audit_file.entries()]
    assert ("access_denied", "test.user") in events and ("approve", "lead.1") in events


def test_audit_endpoint_is_auditor_only_and_reports_integrity(client, wire_graph, audit_file):
    wire_graph(ROUTE_POLICY, POLICY_ANSWER)
    client.post("/ask", json={"question": "How often are screening mammograms covered?", "use_cache": False})
    assert client.get("/audit", headers=hdr("supervisor")).status_code == 403
    body = client.get("/audit", headers=hdr("auditor", "auditor.1")).json()
    assert body["integrity"]["ok"] is True
    events = [(e["event"], e["role"]) for e in body["entries"]]
    assert events[-2:] == [("ask", "care_agent"), ("access_denied", "supervisor")]   # newest last
    assert body["entries"][-2]["user"] == "anonymous"                                  # no header = default role


def test_bad_role_header_is_rejected(client):
    r = client.post("/ask", json={"question": "What does Part B cover?"}, headers=hdr("admin"))
    assert r.status_code == 400 and "unknown role" in r.json()["detail"]


def test_audit_log_never_contains_raw_member_ids(client, wire_graph, audit_file):
    wire_graph(ROUTE_MEMBER, MEMBER_ANSWER)
    client.post("/ask", json={"question": "Patient John Smith M1002 needs an MRI"}, headers=hdr("care_agent"))
    text = audit_file.path.read_text()
    assert "M1002" not in text and "John Smith" not in text and "needs an MRI" not in text
    assert member_ref("M1002", audit_file.salt) in text


# ---------------------------------------------------------------- audit log integrity
def test_hash_chain_detects_edits_and_deletions(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl", salt="s")
    for i in range(4):
        log.write("ask", f"user{i}", "care_agent", member_id="M1001")
    assert log.verify() == {"ok": True, "entries": 4, "first_bad_seq": None}

    lines = log.path.read_text().splitlines()
    edited = json.loads(lines[1])
    edited["user"] = "someone_else"
    log.path.write_text("\n".join([lines[0], json.dumps(edited), *lines[2:]]) + "\n")
    assert log.verify()["first_bad_seq"] == 2

    log.path.write_text("\n".join([lines[0], *lines[2:]]) + "\n")      # delete entry 2
    assert log.verify() == {"ok": False, "entries": 3, "first_bad_seq": 3}


def test_chain_continues_after_restart(tmp_path):
    AuditLog(tmp_path / "a.jsonl", salt="s").write("ask", "u", "viewer")
    reopened = AuditLog(tmp_path / "a.jsonl", salt="s")
    entry = reopened.write("ask", "u", "viewer")
    assert entry["seq"] == 2 and reopened.verify()["ok"]


def test_member_ref_is_stable_salted_and_not_reversible():
    assert member_ref("M1001", "a") == member_ref("M1001", "a")
    assert member_ref("M1001", "a") != member_ref("M1001", "b") != member_ref("M1002", "b")
    assert "1001" not in member_ref("M1001", "a") and member_ref(None, "a") is None
