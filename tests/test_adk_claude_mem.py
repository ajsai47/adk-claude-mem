"""Unit and loopback HTTP mock tests for adk-claude-mem."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from google.adk.events.event import Event
from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions.session import Session
from google.genai import types

from adk_claude_mem import (
    HOSTED_MCP_URL,
    PINNED_CLAUDE_MEM_NPX_PACKAGE,
    ClaudeMemClient,
    ClaudeMemMemoryService,
    build_claude_mem_mcp_toolset,
    build_claude_mem_tools,
    claude_mem_get_observations,
    claude_mem_save_memory,
    claude_mem_search,
    claude_mem_timeline,
    redact_sensitive_text,
    validate_project,
)


class _MockClaudeMemState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.observations: list[dict[str, Any]] = []
        self.next_id: int = 100
        self.semantic_hits: list[dict[str, Any]] = []
        self.timeline_text: str = "## Timeline\n- #101 Initial decision\n- #102 Follow-up"
        self.batch_envelope: str = "array"  # "array" or "object"
        self.required_token: str | None = None

    def add_obs(
        self,
        *,
        obs_id: int,
        project: str,
        title: str,
        narrative: str,
        metadata: dict[str, Any] | str | None = None,
        created_at: str = "2026-12-24T12:00:00Z",
    ) -> None:
        self.observations.append(
            {
                "id": obs_id,
                "project": project,
                "type": "discovery",
                "title": title,
                "subtitle": "Manual memory",
                "narrative": narrative,
                "metadata": metadata,
                "created_at": created_at,
            }
        )


def _start_mock_server(state: _MockClaudeMemState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not state.required_token:
                return True
            x_tok = self.headers.get("X-Claude-Mem-Token")
            auth = self.headers.get("Authorization")
            return x_tok == state.required_token and auth == f"Bearer {state.required_token}"

        def _record(self, method: str, parsed: Any, body: Any = None) -> None:
            state.requests.append(
                {
                    "method": method,
                    "path": parsed.path,
                    "query": parse_qs(parsed.query),
                    "body": body,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                }
            )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            self._record("GET", parsed)

            if parsed.path == "/api/health":
                self._send_json(200, {"status": "ok", "version": "17.18.1"})
                return

            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return

            qs = parse_qs(parsed.query)
            if parsed.path == "/api/search":
                query = (qs.get("query") or [""])[0].lower()
                project = (qs.get("project") or [""])[0]
                matched = []
                for obs in state.observations:
                    if project and obs.get("project") != project:
                        continue
                    hay = f"{obs.get('title', '')} {obs.get('narrative', '')}".lower()
                    if not query or query in hay:
                        matched.append(
                            {
                                "id": obs["id"],
                                "project": obs["project"],
                                "title": obs["title"],
                            }
                        )
                self._send_json(
                    200,
                    {
                        "observations": matched,
                        "sessions": [],
                        "prompts": [],
                        "totalResults": len(matched),
                        "query": query,
                    },
                )
                return

            if parsed.path == "/api/timeline":
                if "anchor" in qs and "query" in qs:
                    self._send_json(400, {"error": "anchor and query are mutually exclusive"})
                    return
                self._send_json(
                    200,
                    {
                        "content": [
                            {"type": "text", "text": state.timeline_text},
                        ]
                    },
                )
                return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw_body)
            self._record("POST", parsed, body)

            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return

            if parsed.path == "/api/context/semantic":
                lines = [
                    f"- #{item['id']} {item['title']}"
                    for item in state.semantic_hits
                ]
                context = "## Relevant Past Work\n" + "\n".join(lines) if lines else ""
                self._send_json(200, {"context": context, "count": len(state.semantic_hits)})
                return

            if parsed.path == "/api/observations/batch":
                ids = set(body.get("ids") or [])
                rows = [obs for obs in state.observations if obs["id"] in ids]
                if state.batch_envelope == "object":
                    self._send_json(200, {"observations": rows})
                else:
                    self._send_json(200, rows)
                return

            if parsed.path == "/api/memory/save":
                allowed_keys = {"text", "title", "project", "metadata", "cwd"}
                extra = set(body.keys()) - allowed_keys
                if extra:
                    self._send_json(400, {"error": f"unexpected keys: {sorted(extra)}"})
                    return
                state.next_id += 1
                obs_id = state.next_id
                meta = body.get("metadata")
                # Mirror real SQLite storage where metadata is serialized JSON string.
                stored_meta = json.dumps(meta) if isinstance(meta, dict) else meta
                state.add_obs(
                    obs_id=obs_id,
                    project=body.get("project", ""),
                    title=body.get("title") or body["text"][:40],
                    narrative=body["text"],
                    metadata=stored_meta,
                )
                self._send_json(
                    200,
                    {
                        "success": True,
                        "id": obs_id,
                        "project": body.get("project", ""),
                        "title": body.get("title") or body["text"][:40],
                    },
                )
                return

            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


@pytest.fixture()
def mock_worker() -> tuple[_MockClaudeMemState, str]:
    state = _MockClaudeMemState()
    server, url = _start_mock_server(state)
    try:
        yield state, url
    finally:
        server.shutdown()
        server.server_close()


def _unused_loopback_url() -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    host, port = server.server_address
    server.server_close()
    return f"http://{host}:{port}"


def test_project_validation_and_redaction() -> None:
    with pytest.raises(ValueError):
        validate_project("")
    with pytest.raises(ValueError):
        validate_project("   ")
    with pytest.raises(ValueError):
        ClaudeMemMemoryService(project="   ")

    raw = (
        "Keep <private>secret password</private> hidden. "
        "Keys: sk-proj-abcdef1234567890, ghp_1234567890abcdef123456, "
        "AIzaSyDummyKey123456789012345, AKIAIOSFODNN7EXAMPLE, "
        "xoxb-1234567890-abcdef, Bearer my.secret.token"
    )
    cleaned = redact_sensitive_text(raw)
    assert "secret password" not in cleaned
    assert "sk-proj-abcdef1234567890" not in cleaned
    assert "ghp_1234567890abcdef123456" not in cleaned
    assert "AIzaSyDummyKey123456789012345" not in cleaned
    assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
    assert "xoxb-1234567890-abcdef" not in cleaned
    assert "my.secret.token" not in cleaned
    assert "[REDACTED_PRIVATE]" in cleaned


async def test_nested_private_tag_redaction_regression(
    mock_worker: tuple[_MockClaudeMemState, str],
) -> None:
    state, url = mock_worker
    nested = "ok <private>outer <private>inner</private> OUTER_LEAK</private> done"
    redacted = redact_sensitive_text(nested)
    assert redacted == "ok [REDACTED_PRIVATE] done"
    assert "OUTER_LEAK" not in redacted
    assert "inner" not in redacted
    assert "</private>" not in redacted

    deep = (
        "start <PRIVATE scope='all'>lvl1 <private>lvl2 "
        "<private>lvl3</private> LEAK2</private> LEAK1</PRIVATE> end"
    )
    deep_redacted = redact_sensitive_text(deep)
    assert deep_redacted == "start [REDACTED_PRIVATE] end"

    client = ClaudeMemClient(worker_url=url)
    await client.save_memory(
        project="proj-alpha",
        text=nested,
        title="Note <private>title_outer <private>title_inner</private> TITLE_LEAK</private>",
        metadata={
            "note": "meta <private>m1 <private>m2</private> META_LEAK</private>",
            "nested_list": ["<private>a <private>b</private> LIST_LEAK</private>"],
        },
    )
    save_reqs = [r for r in state.requests if r["path"] == "/api/memory/save"]
    assert len(save_reqs) == 1
    body = save_reqs[0]["body"]
    assert body["text"] == "ok [REDACTED_PRIVATE] done"
    assert body["title"] == "Note [REDACTED_PRIVATE]"
    assert body["metadata"]["note"] == "meta [REDACTED_PRIVATE]"
    assert body["metadata"]["nested_list"] == ["[REDACTED_PRIVATE]"]
    for leaked in ("OUTER_LEAK", "TITLE_LEAK", "META_LEAK", "LIST_LEAK"):
        assert leaked not in json.dumps(body)


async def test_memory_service_session_events_and_search_isolation(
    mock_worker: tuple[_MockClaudeMemState, str],
) -> None:
    state, url = mock_worker
    state.required_token = "tok-123"
    svc = ClaudeMemMemoryService(project="proj-alpha", worker_url=url, token="tok-123")
    assert isinstance(svc, BaseMemoryService)

    # Session with a thought part (must be skipped), private block, and API key
    session = Session(
        id="sess-1",
        app_name="app-one",
        user_id="alice",
        events=[
            Event(
                invocation_id="inv-1",
                author="user",
                timestamp=1766577600.0,
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part(text="internal reasoning", thought=True),
                        types.Part.from_text(
                            text=(
                                "Decided PostgreSQL for billing "
                                "<private>db_pass=123</private> sk-ant-secret1234567890"
                            )
                        ),
                    ],
                ),
            ),
            Event(
                invocation_id="inv-1",
                author="assistant",
                timestamp=1766577605.0,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="only thought", thought=True)],
                ),
            ),
        ],
    )
    await svc.add_session_to_memory(session)

    # Second tenant in the SAME project + a DIFFERENT project leak injected into mock
    await svc.add_events_to_memory(
        app_name="app-one",
        user_id="bob",
        session_id="sess-2",
        events=[
            Event(
                invocation_id="inv-2",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Decided PostgreSQL for analytics")],
                ),
            )
        ],
        custom_metadata={"user_id": "attacker-spoof", "project": "wrong-project"},
    )
    state.add_obs(
        obs_id=999,
        project="proj-beta",
        title="Cross project leak",
        narrative="Decided PostgreSQL in another project",
        metadata={"adk_app_name": "app-one", "adk_user_id": "alice"},
    )

    # Check saved payloads redacted secrets and kept reserved tenant/project tags
    save_reqs = [r for r in state.requests if r["path"] == "/api/memory/save"]
    assert len(save_reqs) == 2
    assert "internal reasoning" not in save_reqs[0]["body"]["text"]
    assert "db_pass=123" not in save_reqs[0]["body"]["text"]
    assert "sk-ant-secret1234567890" not in save_reqs[0]["body"]["text"]
    assert save_reqs[1]["body"]["metadata"]["adk_user_id"] == "bob"
    assert save_reqs[1]["body"]["metadata"]["project"] == "proj-alpha"

    # Search as alice in app-one: must see ONLY alice's observation, not bob's or proj-beta's
    res = await svc.search_memory(app_name="app-one", user_id="alice", query="PostgreSQL")
    assert isinstance(res, SearchMemoryResponse)
    assert len(res.memories) == 1
    assert "billing" in res.memories[0].content.parts[0].text
    assert res.memories[0].custom_metadata["adk_user_id"] == "alice"
    assert res.memories[0].custom_metadata["project"] == "proj-alpha"

    # Verify wire headers & countAccess: false
    batch_reqs = [r for r in state.requests if r["path"] == "/api/observations/batch"]
    assert len(batch_reqs) == 1
    assert batch_reqs[0]["body"]["countAccess"] is False
    for req in state.requests:
        assert "origin" not in req["headers"]
        assert "referer" not in req["headers"]
        if req["path"] != "/api/health":
            assert req["headers"]["x-claude-mem-token"] == "tok-123"
            assert req["headers"]["authorization"] == "Bearer tok-123"


async def test_add_memory_and_semantic_fallback(
    mock_worker: tuple[_MockClaudeMemState, str],
) -> None:
    state, url = mock_worker
    state.batch_envelope = "object"
    svc = ClaudeMemMemoryService(project="proj-alpha", worker_url=url, require_tenant_tags=True)

    await svc.add_memory(
        app_name="app-one",
        user_id="alice",
        memories=[
            MemoryEntry(
                id="mem-1",
                author="user",
                timestamp="2026-12-24T10:00:00Z",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Switch auth to OAuth 2.1 PKCE")],
                ),
                custom_metadata={"topic": "auth"},
            )
        ],
    )

    # Query that won't match keyword substring, triggering >= 3 semantic fallback
    state.semantic_hits = [{"id": 101, "title": "OAuth 2.1 PKCE"}]
    res = await svc.search_memory(app_name="app-one", user_id="alice", query="login flow")
    assert len(res.memories) == 1
    assert "OAuth 2.1 PKCE" in res.memories[0].content.parts[0].text
    assert any(r["path"] == "/api/context/semantic" for r in state.requests)

    # Query with length < 3 must NOT invoke semantic fallback
    state.requests.clear()
    short_res = await svc.search_memory(app_name="app-one", user_id="alice", query="zz")
    assert short_res.memories == []
    assert not any(r["path"] == "/api/context/semantic" for r in state.requests)


async def test_graceful_offline_fallback() -> None:
    dead_url = _unused_loopback_url()
    svc = ClaudeMemMemoryService(project="proj-alpha", worker_url=dead_url, timeout=0.5)

    res = await svc.search_memory(app_name="app-one", user_id="alice", query="anything")
    assert res == SearchMemoryResponse(memories=[])

    # Writes should also fail gracefully when offline (default raise_on_offline=False)
    await svc.add_memory(
        app_name="app-one",
        user_id="alice",
        memories=[
            MemoryEntry(
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="note")],
                )
            )
        ],
    )


async def test_client_timeline_exclusivity_and_tools(
    mock_worker: tuple[_MockClaudeMemState, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, url = mock_worker
    state.add_obs(
        obs_id=101,
        project="proj-alpha",
        title="Cache decision",
        narrative="Use Redis with 5m TTL",
    )
    client = ClaudeMemClient(worker_url=url)

    # Anchor and query are mutually exclusive
    with pytest.raises(ValueError, match="mutually exclusive"):
        await client.timeline(project="proj-alpha", anchor=101, query="Redis")
    with pytest.raises(ValueError, match="either anchor or query"):
        await client.timeline(project="proj-alpha")

    tl = await client.timeline(project="proj-alpha", anchor=101)
    assert tl["ids"] == [101, 102]
    assert "Initial decision" in tl["text"]

    # Bound FunctionTools
    tools = build_claude_mem_tools(
        project="proj-alpha",
        worker_url=url,
        app_name="app-one",
        user_id="alice",
    )
    assert [t.name for t in tools] == [
        "claude_mem_search",
        "claude_mem_timeline",
        "claude_mem_get_observations",
        "claude_mem_save_memory",
    ]
    search_fn, timeline_fn, get_obs_fn, save_fn = (t.func for t in tools)

    s_out = await search_fn(query="Redis")
    assert s_out["ok"] is True
    assert s_out["observations"][0]["id"] == 101

    bad_tl = await timeline_fn(anchor=101, query="Redis")
    assert bad_tl["ok"] is False

    obs_out = await get_obs_fn(ids=[101])
    assert obs_out["ok"] is True
    assert obs_out["observations"][0]["narrative"] == "Use Redis with 5m TTL"

    save_out = await save_fn(text="Saved note <private>secret</private>", title="Manual")
    assert save_out["ok"] is True
    save_reqs = [r for r in state.requests if r["path"] == "/api/memory/save"]
    assert any("secret" not in r["body"]["text"] for r in save_reqs)

    # Standalone tool functions via env URL
    monkeypatch.setenv("CLAUDE_MEM_WORKER_URL", url)
    standalone_search = await claude_mem_search(query="Redis", project="proj-alpha")
    assert standalone_search["ok"] is True
    standalone_tl = await claude_mem_timeline(project="proj-alpha", query="Redis")
    assert standalone_tl["ok"] is True
    standalone_obs = await claude_mem_get_observations(ids=[101], project="proj-alpha")
    assert standalone_obs["ok"] is True
    standalone_save = await claude_mem_save_memory(text="Standalone note", project="proj-alpha")
    assert standalone_save["ok"] is True


async def test_tools_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_MEM_WORKER_URL", _unused_loopback_url())
    res = await claude_mem_search(query="Redis", project="proj-alpha")
    assert res["ok"] is False
    assert res["offline"] is True
    assert res["observations"] == []


def test_mcp_toolset_builders() -> None:
    stdio_toolset = build_claude_mem_mcp_toolset(transport="stdio")
    assert stdio_toolset._connection_params.server_params.command == "npx"
    assert stdio_toolset._connection_params.server_params.args == [
        "-y",
        PINNED_CLAUDE_MEM_NPX_PACKAGE,
        "mcp",
    ]

    http_toolset = build_claude_mem_mcp_toolset(transport="http")
    assert http_toolset._connection_params.url == HOSTED_MCP_URL

    with pytest.raises(ValueError, match="Unsupported MCP transport"):
        build_claude_mem_mcp_toolset(transport="invalid")  # type: ignore[arg-type]
