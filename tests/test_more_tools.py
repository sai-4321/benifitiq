"""BIQ-24: the five new MCP tools, their schemas, the intent rules and the agent wiring. No AWS calls."""
from __future__ import annotations

import sqlite3

import pytest

from app import pipeline
from app.agents.mcp_client import run_member_lookup
from app.agents.tool_intent import drug_in, plan_extra_tools
from app.data.synthetic import build_database
from app.guardrails.access import PLAN_TOOLS
from app.mcp_server import db, server
from tests.test_pipeline import all_prompts, spy


# ---------------------------------------------------------------- data + queries
def test_accumulators(member_db):
    acc = server.get_accumulators("M1002")
    assert (acc["plan_id"], acc["deductible"], acc["deductible_met"], acc["deductible_remaining"]) == \
        ("PLN-002", 500, 137, 363)
    assert acc["oop_remaining"] == acc["oop_max"] - acc["oop_met"]


def test_estimate_copay_service(member_db):
    est = server.estimate_cost("M1001", "specialist_visit")
    assert est["estimated_member_cost"] == 50 and est["how_calculated"].startswith("flat copay")


def test_estimate_deductible_plus_coinsurance(member_db):
    est = server.estimate_cost("M1002", "mri")       # $1200 allowed, $363 deductible left, 10% coinsurance
    assert est["estimated_member_cost"] == 363 + round((1200 - 363) * 0.10)
    assert est["estimated_plan_pays"] == 1200 - est["estimated_member_cost"]
    assert "Estimate" in est["disclaimer"]


def test_estimate_zero_deductible_plan(member_db):
    assert server.estimate_cost("M1004", "mri")["estimated_member_cost"] == 240   # MA-HMO: $0 ded, 20%


def test_estimate_is_capped_by_out_of_pocket_left(tmp_path, monkeypatch):
    path = tmp_path / "m.db"
    build_database(path)
    with sqlite3.connect(path) as con:
        con.execute("UPDATE accumulators SET deductible_met = 0, oop_met = 6450 WHERE member_id = 'M1001'")
    monkeypatch.setenv("MEMBER_DB_PATH", str(path))
    est = db.estimate_cost("M1001", "outpatient_surgery")     # would be $1500 + 20% of $3300, only $50 left
    assert est["estimated_member_cost"] == 50


def test_network_providers(member_db):
    res = server.find_network_providers("PLN-002", "cardiology")
    assert 1 <= res["count"] <= 5 and all(p["specialty"] == "cardiology" for p in res["in_network_providers"])
    flags = [p["accepting_new_patients"] for p in res["in_network_providers"]]
    assert flags == sorted(flags, reverse=True)                   # accepting new patients first
    plano = server.find_network_providers("PLN-002", "cardiology", city="plano")
    assert all(p["city"] == "Plano" for p in plano["in_network_providers"])
    with pytest.raises(db.NotFoundError):
        db.find_network_providers("PLN-999", "cardiology")


def test_network_is_narrower_on_hmo(member_db):
    con = sqlite3.connect(member_db)
    counts = dict(con.execute("SELECT plan_id, SUM(in_network) FROM providers GROUP BY plan_id").fetchall())
    assert counts["PLN-002"] < counts["PLN-001"]


def test_formulary(member_db):
    hit = server.lookup_formulary("PLN-001", "Insulin  Glargine")       # case and spacing normalised
    assert hit["on_formulary"] and hit["tier"] == 3 and hit["copay_30_day"] == 47
    pa = server.lookup_formulary("PLN-001", "semaglutide")
    assert pa["prior_auth_required"] and pa["quantity_limit"]
    miss = server.lookup_formulary("PLN-003", "semaglutide")             # excluded on the EPO
    assert miss["on_formulary"] is False and "exception" in miss["note"]


def test_compare_plans_dedupes(member_db):
    res = server.compare_plans(["PLN-001", "PLN-002", "PLN-001"])
    assert [p["plan_id"] for p in res["plans"]] == ["PLN-001", "PLN-002"]


# ---------------------------------------------------------------- typed schemas
@pytest.mark.parametrize("tool, args", [
    ("estimate_cost", {"member_id": "M1001", "service": "tattoo"}),                # not an allowed service
    ("find_network_providers", {"plan_id": "PLN-001", "specialty": "astrology"}),
    ("find_network_providers", {"plan_id": "PLN-001", "specialty": "cardiology", "limit": 50}),
    ("lookup_formulary", {"plan_id": "PLN-001", "drug_name": "x'; DROP TABLE formulary;--"}),
    ("compare_plans", {"plan_ids": ["PLN-001"]}),                                  # needs 2-4
    ("get_accumulators", {"member_id": "1001"}),
])
async def test_bad_inputs_rejected_by_schema(member_db, tool, args):
    from mcp.server.fastmcp.exceptions import ToolError

    with pytest.raises(ToolError):
        await server.mcp.call_tool(tool, args)


# ---------------------------------------------------------------- intent rules
@pytest.mark.parametrize("question, service, expected", [
    ("How much will [MEMBER_ID_1] pay for an MRI?", "mri", {"estimate_cost": {"service": "mri"}}),
    ("What does a specialist visit cost for [MEMBER_ID_1]?", None, {"estimate_cost": {"service": "specialist_visit"}}),
    ("How much of the deductible has [MEMBER_ID_1] met?", None, {"get_accumulators": {}}),
    ("Is Ozempic covered for [MEMBER_ID_1]?", None, {"lookup_formulary": {"drug_name": "semaglutide"}}),
    ("Find an in-network cardiologist in plano for [MEMBER_ID_1]",
     None, {"find_network_providers": {"specialty": "cardiology", "city": "Plano"}}),
    ("Would another plan be cheaper for [MEMBER_ID_1]?", None, {"compare_plans": {}}),
    ("Does [MEMBER_ID_1] need prior auth for an MRI?", "mri", {}),               # prior auth only: no extras
    ("Is my medication covered?", None, {}),                                    # no drug named
])
def test_plan_extra_tools(question, service, expected):
    assert plan_extra_tools(question, service) == expected


def test_drug_names_whole_words_only():
    assert drug_in("insulin glargine refill") == "insulin glargine"
    assert drug_in("metformins") is None


# ---------------------------------------------------------------- stdio + roles
def test_stdio_lookup_runs_extra_tools(member_db):
    extras = {"estimate_cost": {"service": "mri"}, "get_accumulators": {}, "compare_plans": {},
              "lookup_formulary": {"drug_name": "metformin"}, "find_network_providers": {"specialty": "radiology"}}
    res = run_member_lookup("M1002", "mri", extras=extras, allowed_tools=frozenset(PLAN_TOOLS))
    assert set(res["extras"]) == set(extras)
    assert res["extras"]["compare_plans"]["plans"][0]["plan_id"] == "PLN-002"      # member's own plan first
    assert res["extras"]["lookup_formulary"]["on_formulary"] is True
    called = [c["tool"] for c in res["tool_calls"]]
    assert called[:3] == ["get_member_plan", "get_plan_benefits", "check_prior_auth"] and len(called) == 8


def test_extra_tool_not_permitted_is_reported_not_fatal(member_db):
    res = run_member_lookup("M1002", extras={"estimate_cost": {"service": "mri"}},
                            allowed_tools=frozenset({"get_member_plan", "get_plan_benefits"}))
    assert res["extras"]["estimate_cost"] == {"available": False, "reason": "not_permitted"}
    assert res["member"]["plan_id"] == "PLN-002"


# ---------------------------------------------------------------- agents end to end
COST_ANSWER = {
    "answer": "An MRI would cost [MEMBER_ID_1] about $447 (estimate): $363 left on the deductible plus 10%.",
    "citations": [{"chunk_id": "TOOL:estimate_cost", "source": "estimate_cost", "page": 0, "quote": "447"},
                  {"chunk_id": "TOOL:get_accumulators", "source": "get_accumulators", "page": 0, "quote": "363"},
                  {"chunk_id": "TOOL:lookup_formulary", "source": "x", "page": 0, "quote": "not called"}],
    "confidence": 0.9, "needs_human_review": True,
}


def test_cost_question_upgrades_route_and_cites_new_tools(wire_graph):
    llm = spy(wire_graph({"intent": "policy", "service": "mri", "reason": "cost"}, COST_ANSWER))
    resp, debug = pipeline.ask("How much will M1002 pay for an MRI, and how much deductible is left?",
                               auto_approve=True, include_debug=True)
    state = debug["state"]
    assert state["intent"] == "both"                                   # policy -> both: member lookup needed
    assert set(state["tool_results"]["extras"]) == {"estimate_cost", "get_accumulators"}
    cited = [c.chunk_id for c in resp.answer.citations]
    assert cited == ["TOOL:estimate_cost", "TOOL:get_accumulators"]   # the uncalled tool's citation is dropped
    prompts = all_prompts(llm)
    assert '"estimated_member_cost": 447' in prompts and "M1002" not in prompts
