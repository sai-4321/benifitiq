"""MCP tool server: exposes 9 typed, read-only tools over the Model Context Protocol.

    member + plan     get_member_plan, get_plan_benefits, check_prior_auth, get_accumulators
    cost + access     estimate_cost, find_network_providers, lookup_formulary, compare_plans
    claims history    get_claims_summary (CMS Blue Button sandbox)

Least privilege (BIQ-23): every tool checks the BENEFITIQ_ALLOWED_TOOLS allow-list this server process was
started with (the agent sets it from the caller's role). Unset = no tools at all; "*" = all tools.

Why MCP instead of letting the agent query the database?
- The agent can only call these tools - no free-form SQL, no other tables.
- Every input has a typed schema (regex pattern / allowed values). Bad input is
  rejected by the server BEFORE any code runs.
- Any MCP client (Claude Desktop, VS Code, another agent) can reuse the same tools.

Run standalone (it talks over stdin/stdout):  python -m app.mcp_server.server
"""
from __future__ import annotations

from typing import Annotated, Literal

import requests
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from app.data.synthetic import SERVICE_COSTS, SPECIALTIES
from app.guardrails.access import check_tool_allowed
from app.integrations import bluebutton, claims
from app.mcp_server import db
from app.schemas import Service

mcp = FastMCP("benefitiq-member-tools", log_level="WARNING")

MemberId = Annotated[str, Field(pattern=r"^M\d{4}$", description="Synthetic member ID, e.g. M1001")]
PlanId = Annotated[str, Field(pattern=r"^PLN-\d{3}$", description="Plan ID, e.g. PLN-002")]
ServiceText = Annotated[str | None, Field(default=None, max_length=40, pattern=r"^[A-Za-z][A-Za-z \-]*$",
                                          description="Optional service to look for, e.g. 'mammogram', 'flu shot'")]
Months = Annotated[int, Field(default=24, ge=1, le=60, description="Look-back window in months")]
CostService = Literal[tuple(SERVICE_COSTS)]  # type: ignore[valid-type]
Specialty = Literal[SPECIALTIES]  # type: ignore[valid-type]
DrugName = Annotated[str, Field(min_length=3, max_length=40, pattern=r"^[A-Za-z][A-Za-z0-9 \-]*$",
                                description="Drug name, generic or brand, e.g. 'metformin', 'insulin glargine'")]
City = Annotated[str | None, Field(default=None, max_length=30, pattern=r"^[A-Za-z][A-Za-z \-]*$",
                                   description="Optional city to narrow the search, e.g. 'Plano'")]
Limit = Annotated[int, Field(default=5, ge=1, le=10, description="Maximum providers to return")]
PlanIds = Annotated[list[PlanId], Field(min_length=2, max_length=4, description="2-4 plan IDs to compare")]


def _http_session() -> requests.Session:
    """Factory so tests can swap in a fake session (no network)."""
    return requests.Session()


@mcp.tool()
def get_member_plan(member_id: MemberId) -> dict:
    """Return the member's plan ID, plan name, plan type, coverage start and status (active/inactive)."""
    check_tool_allowed("get_member_plan")
    return db.get_member_plan(member_id)


@mcp.tool()
def get_plan_benefits(plan_id: PlanId) -> dict:
    """Return cost-sharing for a plan: deductible, copays (PCP, specialist, ER, urgent care),
    out-of-pocket maximum, coinsurance percent and whether referrals are required."""
    check_tool_allowed("get_plan_benefits")
    return db.get_plan_benefits(plan_id)


@mcp.tool()
def check_prior_auth(plan_id: PlanId, service: Service) -> dict:
    """Return whether a service needs prior authorization on a plan, with notes."""
    check_tool_allowed("check_prior_auth")
    return db.check_prior_auth(plan_id, service)


@mcp.tool()
def get_accumulators(member_id: MemberId) -> dict:
    """Return how much of the deductible and out-of-pocket maximum the member has met this plan year,
    and how much is left."""
    check_tool_allowed("get_accumulators")
    return db.get_accumulators(member_id)


@mcp.tool()
def estimate_cost(member_id: MemberId, service: CostService) -> dict:
    """Estimate what the member would pay for one in-network service (copay, or the remaining deductible
    plus coinsurance), using the plan's cost-sharing and what the member has met so far this year."""
    check_tool_allowed("estimate_cost")
    return db.estimate_cost(member_id, service)


@mcp.tool()
def find_network_providers(plan_id: PlanId, specialty: Specialty, city: City = None, limit: Limit = 5) -> dict:
    """List in-network providers for a plan and specialty (those accepting new patients first)."""
    check_tool_allowed("find_network_providers")
    return db.find_network_providers(plan_id, specialty, city, limit)


@mcp.tool()
def lookup_formulary(plan_id: PlanId, drug_name: DrugName) -> dict:
    """Return whether a drug is on the plan's formulary, with tier, 30-day copay, prior authorization and
    quantity limits."""
    check_tool_allowed("lookup_formulary")
    return db.lookup_formulary(plan_id, drug_name)


@mcp.tool()
def compare_plans(plan_ids: PlanIds) -> dict:
    """Compare cost-sharing (deductible, copays, out-of-pocket maximum, coinsurance) for 2-4 plans."""
    check_tool_allowed("compare_plans")
    return db.compare_plans(plan_ids)


@mcp.tool()
def get_claims_summary(member_id: MemberId, service: ServiceText = None, months: Months = 24) -> dict:
    """Return the member's recent Medicare claim lines from CMS Blue Button (synthetic sandbox data):
    service date, claim type, procedure/drug code and description only. Optionally filter by a service
    such as 'mammogram' or 'flu shot'. Fails with a clear message if the member hasn't connected Blue Button."""
    check_tool_allowed("get_claims_summary")
    try:
        with _http_session() as session:
            return claims.get_claims_summary(session, member_id, service=service, months=months)
    except bluebutton.BlueButtonError as exc:
        raise ValueError(str(exc)) from exc


if __name__ == "__main__":
    mcp.run()  # stdio transport by default
