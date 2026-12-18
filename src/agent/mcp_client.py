"""MCP client wiring via langchain-mcp-adapters.

Connects to:
- the official Filesystem MCP server (stdio, scoped to data/)
- the local custom FastMCP server (stdio)

Only the four whitelisted tools are kept active for the agent:
  list_directory, read_text_file, compute_skill_overlap, save_prep_sheet
"""

from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from src.config import (
    ALLOWED_MCP_TOOLS,
    DATA_DIR,
    FILESYSTEM_MCP_PACKAGE,
    MCP_SERVER_MODULE,
    REPO_ROOT,
)


def _server_env() -> dict[str, str]:
    env: dict[str, str] = {str(k): str(v) for k, v in os.environ.items()}
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_path}" if existing_path else str(REPO_ROOT)
    )
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Keep FastMCP stdio servers quiet: logs belong on stderr only.
    env.setdefault("FASTMCP_SHOW_SERVER_BANNER", "false")
    env.setdefault("FASTMCP_CHECK_FOR_UPDATES", "off")
    env.setdefault("FASTMCP_LOG_LEVEL", "WARNING")
    return env


def build_connections() -> dict[str, Any]:
    """Build stdio connection configs for both MCP servers."""
    if os.name == "nt":
        # On Windows, .cmd shims (npx.cmd) must be launched through cmd /c.
        filesystem_connection: dict[str, Any] = {
            "transport": "stdio",
            "command": "cmd",
            "args": ["/c", "npx", "-y", FILESYSTEM_MCP_PACKAGE, str(DATA_DIR)],
            "cwd": str(REPO_ROOT),
            "env": _server_env(),
        }
    else:
        filesystem_connection = {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", FILESYSTEM_MCP_PACKAGE, str(DATA_DIR)],
            "cwd": str(REPO_ROOT),
            "env": _server_env(),
        }

    resume_jd_connection: dict[str, Any] = {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", MCP_SERVER_MODULE],
        "cwd": str(REPO_ROOT),
        "env": _server_env(),
    }

    return {
        "filesystem": filesystem_connection,
        "resume_jd": resume_jd_connection,
    }


def make_client() -> MultiServerMCPClient:
    return MultiServerMCPClient(build_connections())


def _filter_allowed(all_tools: list[Any]) -> dict[str, Any]:
    available = {tool.name: tool for tool in all_tools}
    filtered = {name: available[name] for name in ALLOWED_MCP_TOOLS if name in available}
    missing = [name for name in ALLOWED_MCP_TOOLS if name not in filtered]
    if missing:
        raise RuntimeError(
            "Failed to load required MCP tools: "
            f"{missing}. Available tools were: {sorted(available)}. "
            "Check Node.js/npx for the Filesystem MCP server and the local FastMCP server."
        )
    # Hard cap: exactly the four whitelisted tools, nothing else.
    assert len(filtered) <= 4, "Agent toolset must be capped at <= 4 tools."
    return filtered


def _unwrap_single_exception(exc: BaseException) -> BaseException:
    """Unwrap nested single-leaf BaseExceptionGroups added by anyio TaskGroup teardown."""
    current = exc
    while isinstance(current, BaseExceptionGroup) and len(current.exceptions) == 1:
        current = current.exceptions[0]
    return current


@asynccontextmanager
async def open_pipeline_tools() -> AsyncIterator[tuple[MultiServerMCPClient, dict[str, Any]]]:
    """Open persistent stdio sessions for both MCP servers and yield the 4 tools.

    Keeping both sessions open for the duration of one pipeline run avoids
    restarting npx/Python MCP servers on every individual tool call.
    """
    client = make_client()
    try:
        async with AsyncExitStack() as stack:
            fs_session = await stack.enter_async_context(client.session("filesystem"))
            local_session = await stack.enter_async_context(client.session("resume_jd"))

            fs_tools = await load_mcp_tools(fs_session, server_name="filesystem")
            local_tools = await load_mcp_tools(local_session, server_name="resume_jd")
            tools = _filter_allowed([*fs_tools, *local_tools])
            yield client, tools
    except BaseExceptionGroup as eg:
        leaf = _unwrap_single_exception(eg)
        if leaf is not eg:
            if leaf.__cause__ is not None:
                raise leaf
            raise leaf from None
        raise


async def load_pipeline_tools() -> tuple[MultiServerMCPClient, dict[str, Any]]:
    """Load tools through the adapter client (each call opens a fresh session)."""
    client = make_client()
    all_tools = await client.get_tools()
    return client, _filter_allowed(all_tools)
