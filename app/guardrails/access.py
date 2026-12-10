"""Role-based access control (BIQ-23): each role reaches only the tools and actions it needs (least privilege).

    role          member tools                                   claims history   approve   read audit log
    viewer        -                                              -                -         -
    care_agent    plan, benefits, prior auth, accumulators,      -                -         -
                  cost estimate, network, formulary, compare
    care_manager  same as care_agent                             yes              -         -
    supervisor    same as care_agent                             yes              yes       -
    auditor       -                                              -                -         yes

Policy questions (Medicare booklets) are open to every role - they hold no member data.

Enforced in TWO places (defense in depth):
  1. the lookup agent only calls tools allowed for the caller's role (app/agents/mcp_client.py), and
  2. the MCP server process for that request is started with BENEFITIQ_ALLOWED_TOOLS and refuses anything
     else (app/mcp_server/server.py) - so even a bug in the agent can't reach a tool the role doesn't have.

Who the caller is: the X-User-Id / X-User-Role headers. That is a stand-in for real authentication - in
production these come from verified identity-provider claims (Amazon Cognito / corporate SSO JWT), never from
headers the client can set.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal, get_args

Role = Literal["viewer", "care_agent", "care_manager", "supervisor", "auditor"]
ROLES: tuple[str, ...] = get_args(Role)
Action = Literal["approve", "read_audit"]

PLAN_TOOLS = ("get_member_plan", "get_plan_benefits", "check_prior_auth", "get_accumulators", "estimate_cost",
              "find_network_providers", "lookup_formulary", "compare_plans")
CLAIMS_TOOL = "get_claims_summary"
ALL_TOOLS = (*PLAN_TOOLS, CLAIMS_TOOL)

ROLE_TOOLS: dict[str, frozenset[str]] = {
    "viewer": frozenset(),
    "care_agent": frozenset(PLAN_TOOLS),
    "care_manager": frozenset(ALL_TOOLS),
    "supervisor": frozenset(ALL_TOOLS),
    "auditor": frozenset(),
}
ROLE_ACTIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset(),
    "care_agent": frozenset(),
    "care_manager": frozenset(),
    "supervisor": frozenset({"approve"}),
    "auditor": frozenset({"read_audit"}),
}

USER_ID_RE = re.compile(r"^[A-Za-z0-9._@-]{1,64}$")
ALLOWED_TOOLS_ENV = "BENEFITIQ_ALLOWED_TOOLS"


class AccessDenied(PermissionError):
    pass


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}; use one of {', '.join(ROLES)}")
        if not USER_ID_RE.match(self.user_id):
            raise ValueError("user id must be 1-64 letters, digits, '.', '_', '@' or '-'")

    @property
    def tools(self) -> frozenset[str]:
        return ROLE_TOOLS[self.role]

    def can(self, action: Action) -> bool:
        return action in ROLE_ACTIONS[self.role]

    def require(self, action: Action) -> None:
        if not self.can(action):
            raise AccessDenied(f"role '{self.role}' is not allowed to {action.replace('_', ' ')}")


def default_principal() -> Principal:
    from app.config import get_settings

    return Principal(user_id="anonymous", role=get_settings().default_role)


# ---------------------------------------------------------------- MCP server side
def tools_from_env() -> frozenset[str]:
    """The allow-list for this MCP server process. Unset or empty = NO tools (default deny); '*' = all."""
    raw = os.environ.get(ALLOWED_TOOLS_ENV, "").strip()
    if raw == "*":
        return frozenset(ALL_TOOLS)
    return frozenset(t.strip() for t in raw.split(",") if t.strip())


def check_tool_allowed(name: str) -> None:
    if name not in tools_from_env():
        raise AccessDenied(f"tool '{name}' is not allowed for this request")
