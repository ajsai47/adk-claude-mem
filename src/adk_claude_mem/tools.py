"""Progressive-disclosure Google ADK tools and pinned MCP helper for Claude-Mem."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from google.adk.tools.function_tool import FunctionTool

from .client import (
    DEFAULT_WORKER_URL,
    ClaudeMemClient,
    ClaudeMemError,
    resolve_token,
    resolve_worker_url,
)
from .sanitize import sanitize_metadata, validate_project

PINNED_CLAUDE_MEM_NPX_PACKAGE = "claude-mem@17.18.1"
HOSTED_MCP_URL = "https://cmem.ai/api/mcp"


def _make_client(
    worker_url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> ClaudeMemClient:
    return ClaudeMemClient(
        worker_url=resolve_worker_url(worker_url),
        token=resolve_token(token),
        timeout=timeout,
    )


async def claude_mem_search(
    query: str,
    project: str,
    limit: int = 10,
    observation_type: str | None = None,
) -> dict[str, Any]:
    """Step 1: Search the Claude-Mem index for compact matching observation IDs.

    Falls back to semantic index lookup when query has length >= 3 and keyword
    search returns no matches. Never raises if the local worker is offline.
    """
    clean_project = validate_project(project)
    clean_query = query.strip() if isinstance(query, str) else ""
    if not clean_query:
        return {"ok": True, "project": clean_project, "observations": [], "semantic_ids": []}

    client = _make_client()
    try:
        res = await client.search(
            query=clean_query,
            project=clean_project,
            limit=limit,
            obs_type=observation_type,
        )
        observations = res.get("observations", [])
        semantic_ids: list[int] = []
        semantic_context = ""
        if not observations and len(clean_query) >= 3:
            sem = await client.semantic_context(
                query=clean_query,
                project=clean_project,
                limit=limit,
            )
            semantic_ids = sem.get("ids", [])
            semantic_context = sem.get("context", "")
        return {
            "ok": True,
            "project": clean_project,
            "observations": observations,
            "semantic_ids": semantic_ids,
            "semantic_context": semantic_context,
            "total_results": res.get("totalResults", len(observations)),
        }
    except ClaudeMemError as exc:
        return {
            "ok": False,
            "offline": True,
            "project": clean_project,
            "observations": [],
            "semantic_ids": [],
            "error": str(exc),
        }


async def claude_mem_timeline(
    project: str,
    anchor: int | None = None,
    query: str | None = None,
    depth_before: int = 3,
    depth_after: int = 3,
) -> dict[str, Any]:
    """Step 2: Fetch chronological context around an observation anchor OR query."""
    clean_project = validate_project(project)
    clean_query = query.strip() if isinstance(query, str) and query.strip() else None
    if anchor is not None and clean_query is not None:
        return {
            "ok": False,
            "project": clean_project,
            "error": "anchor and query are mutually exclusive; provide only one.",
        }
    if anchor is None and clean_query is None:
        return {
            "ok": False,
            "project": clean_project,
            "error": "either anchor or query must be provided.",
        }

    client = _make_client()
    try:
        res = await client.timeline(
            project=clean_project,
            anchor=anchor,
            query=clean_query,
            depth_before=depth_before,
            depth_after=depth_after,
        )
        return {
            "ok": True,
            "project": clean_project,
            "text": res.get("text", ""),
            "ids": res.get("ids", []),
        }
    except (ClaudeMemError, ValueError) as exc:
        return {
            "ok": False,
            "offline": isinstance(exc, ClaudeMemError),
            "project": clean_project,
            "text": "",
            "ids": [],
            "error": str(exc),
        }


async def claude_mem_get_observations(
    ids: list[int],
    project: str,
) -> dict[str, Any]:
    """Step 3: Fetch full observations for selected IDs with countAccess=false."""
    clean_project = validate_project(project)
    if not ids:
        return {"ok": True, "project": clean_project, "observations": []}

    client = _make_client()
    try:
        rows = await client.get_observations(ids=ids, project=clean_project)
        return {
            "ok": True,
            "project": clean_project,
            "observations": rows,
        }
    except ClaudeMemError as exc:
        return {
            "ok": False,
            "offline": True,
            "project": clean_project,
            "observations": [],
            "error": str(exc),
        }


async def claude_mem_save_memory(
    text: str,
    project: str,
    title: str | None = None,
) -> dict[str, Any]:
    """Opt-in durable save to Claude-Mem after <private> and secret redaction."""
    clean_project = validate_project(project)
    client = _make_client()
    try:
        res = await client.save_memory(
            text=text,
            project=clean_project,
            title=title,
            metadata={"platformSource": "google-adk"},
        )
        return {"ok": True, "project": clean_project, **res}
    except (ClaudeMemError, ValueError) as exc:
        return {
            "ok": False,
            "offline": isinstance(exc, ClaudeMemError),
            "project": clean_project,
            "error": str(exc),
        }


def build_claude_mem_tools(
    *,
    project: str,
    worker_url: str = DEFAULT_WORKER_URL,
    token: str | None = None,
    timeout: float = 10.0,
    app_name: str | None = None,
    user_id: str | None = None,
) -> list[FunctionTool]:
    """Create project-bound ADK FunctionTool wrappers for progressive disclosure."""
    clean_project = validate_project(project)
    client = ClaudeMemClient(
        worker_url=worker_url,
        token=token,
        timeout=timeout,
    )

    async def search_memory_index(
        query: str,
        limit: int = 10,
        observation_type: str | None = None,
    ) -> dict[str, Any]:
        """Step 1: Search Claude-Mem index for matching observations in this project."""
        clean_query = query.strip() if isinstance(query, str) else ""
        if not clean_query:
            return {"ok": True, "project": clean_project, "observations": [], "semantic_ids": []}
        try:
            res = await client.search(
                query=clean_query,
                project=clean_project,
                limit=limit,
                obs_type=observation_type,
            )
            observations = res.get("observations", [])
            semantic_ids: list[int] = []
            semantic_context = ""
            if not observations and len(clean_query) >= 3:
                sem = await client.semantic_context(
                    query=clean_query,
                    project=clean_project,
                    limit=limit,
                )
                semantic_ids = sem.get("ids", [])
                semantic_context = sem.get("context", "")
            return {
                "ok": True,
                "project": clean_project,
                "observations": observations,
                "semantic_ids": semantic_ids,
                "semantic_context": semantic_context,
                "total_results": res.get("totalResults", len(observations)),
            }
        except ClaudeMemError as exc:
            return {
                "ok": False,
                "offline": True,
                "project": clean_project,
                "observations": [],
                "semantic_ids": [],
                "error": str(exc),
            }

    search_memory_index.__name__ = "claude_mem_search"

    async def timeline_context(
        anchor: int | None = None,
        query: str | None = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> dict[str, Any]:
        """Step 2: Fetch chronological timeline around either an anchor ID or a query."""
        clean_query = query.strip() if isinstance(query, str) and query.strip() else None
        if anchor is not None and clean_query is not None:
            return {
                "ok": False,
                "project": clean_project,
                "error": "anchor and query are mutually exclusive; provide only one.",
            }
        if anchor is None and clean_query is None:
            return {
                "ok": False,
                "project": clean_project,
                "error": "either anchor or query must be provided.",
            }
        try:
            res = await client.timeline(
                project=clean_project,
                anchor=anchor,
                query=clean_query,
                depth_before=depth_before,
                depth_after=depth_after,
            )
            return {
                "ok": True,
                "project": clean_project,
                "text": res.get("text", ""),
                "ids": res.get("ids", []),
            }
        except (ClaudeMemError, ValueError) as exc:
            return {
                "ok": False,
                "offline": isinstance(exc, ClaudeMemError),
                "project": clean_project,
                "text": "",
                "ids": [],
                "error": str(exc),
            }

    timeline_context.__name__ = "claude_mem_timeline"

    async def get_full_observations(ids: list[int]) -> dict[str, Any]:
        """Step 3: Fetch full observation records for specific integer IDs."""
        if not ids:
            return {"ok": True, "project": clean_project, "observations": []}
        try:
            rows = await client.get_observations(ids=ids, project=clean_project)
            return {"ok": True, "project": clean_project, "observations": rows}
        except ClaudeMemError as exc:
            return {
                "ok": False,
                "offline": True,
                "project": clean_project,
                "observations": [],
                "error": str(exc),
            }

    get_full_observations.__name__ = "claude_mem_get_observations"

    async def save_durable_memory(
        text: str,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly save a durable memory note after redacting <private> and secrets."""
        meta: dict[str, Any] = {"platformSource": "google-adk"}
        if isinstance(app_name, str) and app_name.strip():
            meta["adk_app_name"] = app_name.strip()
            meta["app_name"] = app_name.strip()
        if isinstance(user_id, str) and user_id.strip():
            meta["adk_user_id"] = user_id.strip()
            meta["user_id"] = user_id.strip()
        try:
            res = await client.save_memory(
                text=text,
                project=clean_project,
                title=title,
                metadata=sanitize_metadata(meta),
            )
            return {"ok": True, "project": clean_project, **res}
        except (ClaudeMemError, ValueError) as exc:
            return {
                "ok": False,
                "offline": isinstance(exc, ClaudeMemError),
                "project": clean_project,
                "error": str(exc),
            }

    save_durable_memory.__name__ = "claude_mem_save_memory"

    return [
        FunctionTool(search_memory_index),
        FunctionTool(timeline_context),
        FunctionTool(get_full_observations),
        FunctionTool(save_durable_memory),
    ]


def build_claude_mem_mcp_toolset(
    transport: Literal["stdio", "http"] = "stdio",
    *,
    command: str = "npx",
    args: Sequence[str] | None = None,
    env: dict[str, str] | None = None,
    url: str = HOSTED_MCP_URL,
    headers: dict[str, str] | None = None,
    tool_filter: list[str] | None = None,
    timeout: float = 10.0,
) -> Any:
    """Build an ADK McpToolset targeting pinned claude-mem stdio or hosted Streamable HTTP MCP.

    Requires the ``mcp`` extra (``pip install adk-claude-mem[mcp]``).
    """
    try:
        from google.adk.tools.mcp_tool import (
            McpToolset,
            StdioConnectionParams,
            StreamableHTTPConnectionParams,
        )
        from mcp import StdioServerParameters
    except ImportError as exc:  # pragma: no cover - tested when mcp extra missing
        raise ImportError(
            "MCP support requires the 'mcp' package. Install with: pip install adk-claude-mem[mcp]"
        ) from exc

    if transport == "stdio":
        resolved_args = (
            list(args)
            if args is not None
            else ["-y", PINNED_CLAUDE_MEM_NPX_PACKAGE, "mcp"]
        )
        connection_params: Any = StdioConnectionParams(
            server_params=StdioServerParameters(
                command=command,
                args=resolved_args,
                env=env,
            ),
            timeout=timeout,
        )
    elif transport == "http":
        connection_params = StreamableHTTPConnectionParams(
            url=url,
            headers=headers,
            timeout=timeout,
        )
    else:
        raise ValueError(f"Unsupported MCP transport {transport!r}; expected 'stdio' or 'http'")

    return McpToolset(
        connection_params=connection_params,
        tool_filter=tool_filter,
    )
