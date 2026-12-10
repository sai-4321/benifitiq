"""MCP client used by the Lookup agent.

It starts the MCP server as a child process (stdio transport), opens ONE session,
calls the tools it needs in order, then closes. In production the server would run
as its own container and we would connect over streamable HTTP instead of stdio.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys

from langsmith import traceable
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import PROJECT_ROOT, get_settings
from app.core.logging_config import get_logger
from app.guardrails.access import ALL_TOOLS, ALLOWED_TOOLS_ENV

log = get_logger(__name__)


class ToolCallError(RuntimeError):
    pass


class ToolAccessDenied(ToolCallError):
    """The caller's role may not use a tool this lookup needs."""

    def __init__(self, tool: str):
        super().__init__(f"access denied: {tool}")
        self.tool = tool


def _server_params(allowed: frozenset[str]) -> StdioServerParameters:
    env = dict(os.environ)
    env["MEMBER_DB_PATH"] = str(get_settings().member_db)  # absolute path for the child process
    env[ALLOWED_TOOLS_ENV] = ",".join(sorted(allowed))     # the server refuses every other tool
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    return StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server.server"], env=env,
                                 cwd=str(PROJECT_ROOT))


def _parse_result(name: str, result) -> dict:
    if getattr(result, "isError", False):
        text = " ".join(getattr(c, "text", "") for c in result.content)
        raise ToolCallError(f"{name} failed: {text[:300]}")
    structured = getattr(result, "structuredContent", None)
    if structured:
        # FastMCP wraps non-object returns as {"result": ...}; our tools return dicts.
        return structured.get("result", structured) if isinstance(structured, dict) else structured
    for block in result.content:
        if getattr(block, "type", "") == "text":
            return json.loads(block.text)
    raise ToolCallError(f"{name} returned no content")


MEMBER_ARG_TOOLS = {"get_accumulators", "estimate_cost"}         # take member_id
PLAN_ARG_TOOLS = {"find_network_providers", "lookup_formulary"}  # take plan_id
ALL_PLAN_IDS = ("PLN-001", "PLN-002", "PLN-003", "PLN-004")


async def _lookup(member_id: str, service: str | None, claims_args: dict | None = None,
                  allowed: frozenset[str] = frozenset(ALL_TOOLS), extras: dict[str, dict] | None = None) -> dict:
    calls: list[dict] = []
    for needed in ("get_member_plan", "get_plan_benefits"):
        if needed not in allowed:
            raise ToolAccessDenied(needed)  # fail before starting the server: this role sees no member data
    async with stdio_client(_server_params(allowed)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            async def call(name: str, args: dict) -> dict:
                data = _parse_result(name, await session.call_tool(name, args))
                calls.append({"tool": name, "args": args})
                return data

            member = await call("get_member_plan", {"member_id": member_id})
            benefits = await call("get_plan_benefits", {"plan_id": member["plan_id"]})
            prior_auth = None
            if service and "check_prior_auth" in allowed:
                prior_auth = await call("check_prior_auth", {"plan_id": member["plan_id"], "service": service})
            # Extra tools (BIQ-24): optional context, so a failure or a missing permission never fails the lookup.
            extra_results: dict[str, dict] = {}
            for tool, args in (extras or {}).items():
                if tool not in allowed:
                    extra_results[tool] = {"available": False, "reason": "not_permitted"}
                    calls.append({"tool": tool, "args": args, "error": "not_permitted"})
                    continue
                if tool in MEMBER_ARG_TOOLS:
                    full = {"member_id": member_id, **args}
                elif tool in PLAN_ARG_TOOLS:
                    full = {"plan_id": member["plan_id"], **args}
                elif tool == "compare_plans":
                    full = {"plan_ids": [member["plan_id"], *(p for p in ALL_PLAN_IDS if p != member["plan_id"])]}
                else:
                    continue
                try:
                    extra_results[tool] = await call(tool, full)
                except ToolCallError as exc:
                    log.warning("Optional tool %s failed: %s", tool, exc)
                    extra_results[tool] = {"available": False, "reason": "unavailable"}
                    calls.append({"tool": tool, "args": args, "error": "unavailable"})
            claims = None
            if claims_args is not None and "get_claims_summary" not in allowed:
                claims = {"available": False, "reason": "not_permitted"}
                calls.append({"tool": "get_claims_summary", "args": claims_args, "error": "not_permitted"})
            elif claims_args is not None:
                # Claims are optional context: a member who hasn't connected Blue Button (or a sandbox outage)
                # must not fail the plan lookup. The reason is kept generic - no ids reach the prompt.
                try:
                    claims = await call("get_claims_summary", {"member_id": member_id, **claims_args})
                    claims["available"] = True
                except ToolCallError as exc:
                    reason = "not_connected" if "has not connected" in str(exc) else "unavailable"
                    claims = {"available": False, "reason": reason}
                    calls.append({"tool": "get_claims_summary", "args": claims_args, "error": reason})
    return {"member": member, "benefits": benefits, "prior_auth": prior_auth, "claims": claims,
            "extras": extra_results, "tool_calls": calls}


def _run_sync(coro):
    """Run async code from sync code, even if an event loop is already running in this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


@traceable(name="mcp_member_lookup", run_type="tool")
def run_member_lookup(member_id: str, service: str | None = None, timeout: float = 30.0,
                      claims_args: dict | None = None, allowed_tools: frozenset[str] | None = None,
                      extras: dict[str, dict] | None = None) -> dict:
    """Sync entry point used by the LangGraph lookup node. claims_args (service/months) adds Blue Button claims;
    extras ({tool: args}, from tool_intent) adds cost / network / formulary / accumulator / compare lookups.
    allowed_tools = the caller's role permissions (None = all tools, for scripts and tests)."""
    allowed = frozenset(ALL_TOOLS) if allowed_tools is None else frozenset(allowed_tools)
    try:
        return _run_sync(asyncio.wait_for(_lookup(member_id, service, claims_args, allowed, extras),
                                          timeout=timeout))
    except ToolCallError:
        raise
    except Exception as exc:  # noqa: BLE001
        # The MCP client runs inside an asyncio TaskGroup, which wraps errors in an
        # ExceptionGroup. Dig out the real error so the agent gets a clean message.
        leaves = _flatten(exc)
        for leaf in leaves:
            if isinstance(leaf, ToolCallError):
                raise leaf from exc
        msg = "; ".join(f"{type(e).__name__}: {e}" for e in leaves)
        raise ToolCallError(f"MCP lookup failed: {msg[:300]}") from exc


def _flatten(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        out: list[BaseException] = []
        for inner in exc.exceptions:
            out.extend(_flatten(inner))
        return out
    return [exc]
