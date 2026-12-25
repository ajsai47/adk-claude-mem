# adk-claude-mem

Native [Google Agent Development Kit (ADK)](https://github.com/google/adk-python) `BaseMemoryService`, progressive-disclosure function tools, and pinned MCP helpers backed by [Claude-Mem](https://github.com/thedotmack/claude-mem).

- **Homepage & Documentation:** https://github.com/thedotmack/claude-mem
- **Repository:** https://github.com/ajsai47/adk-claude-mem
- **License:** Apache-2.0

## Why Claude-Mem for Google ADK users

- **Adoption proof:** [`thedotmack/claude-mem`](https://github.com/thedotmack/claude-mem) (Apache-2.0, **124k+ GitHub stars**) is the most widely adopted open-source persistent memory layer for AI agents.
- **Concrete user value:** 3-step progressive disclosure recall (`search` -> `timeline` -> `get_observations`) avoids context bloat, tracks multi-revision decision updates across sessions, enforces strict per-project and per-tenant (`app_name`, `user_id`) isolation, and requires **zero API key** for local SQLite/FTS5 MCP reads (`npx -y claude-mem@17.18.1 mcp` or `https://cmem.ai/api/mcp` via OAuth 2.1 PKCE + RFC 7591 DCR).
- **Sealed held-out benchmark proof** (`gemini-2.5-flash`, `seed=20261222`, 4 unseen workspaces × 64 notes = 256 notes, 72 unseen questions): Claude-Mem Hybrid ranked **#1 overall at 60/72 (83.3%, 87.5% Ret@k, 12/12 prior-decision recall, 12/12 workspace isolation)** vs. **56/72** Mem0 vector-only proxy, **55/72** Cherry Studio memory proxy, **45/72** static monorepo markdown file, and **12/72** 5-turn sliding window.
- *Proxy-baseline caveat:* The Mem0 and Cherry Studio baselines in that sealed evaluation are retrieval proxy reconstructions evaluated on the identical 256-note corpus rather than live external vendor SaaS runs.

## Installation

```bash
pip install adk-claude-mem
```

For MCP toolset support (`build_claude_mem_mcp_toolset`):

```bash
pip install "adk-claude-mem[mcp]"
```

## Quick Start

### 1. Native `BaseMemoryService`

`ClaudeMemMemoryService` implements `google.adk.memory.base_memory_service.BaseMemoryService` (`add_session_to_memory`, `add_events_to_memory`, `add_memory`, and `search_memory`). It requires an explicit non-empty `project` name and isolates entries by `project`, `app_name`, and `user_id`.

```python
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import load_memory
from adk_claude_mem import ClaudeMemMemoryService

memory_service = ClaudeMemMemoryService(
    project="my-adk-project",
    worker_url="http://127.0.0.1:37777",
)

agent = LlmAgent(
    model="gemini-2.5-flash",
    name="memory_assistant",
    instruction="Use load_memory when the user asks about prior work or decisions.",
    tools=[load_memory],
)

runner = Runner(
    agent=agent,
    app_name="my-app",
    session_service=InMemorySessionService(),
    memory_service=memory_service,
)
```

### 2. Progressive-Disclosure ADK Function Tools

Give an agent explicit 3-step recall (`search` -> `timeline` -> `get_observations`) and opt-in durable saving (`claude_mem_save_memory`):

```python
from google.adk.agents import LlmAgent
from adk_claude_mem import build_claude_mem_tools

tools = build_claude_mem_tools(
    project="my-adk-project",
    worker_url="http://127.0.0.1:37777",
)

agent = LlmAgent(
    model="gemini-2.5-flash",
    name="progressive_recall_agent",
    instruction=(
        "Search memory first with claude_mem_search, inspect surrounding context "
        "with claude_mem_timeline, and fetch full records with claude_mem_get_observations."
    ),
    tools=tools,
)
```

### 3. Pinned Claude-Mem MCP Toolset

Connect an ADK agent directly to Claude-Mem's local stdio MCP (`npx -y claude-mem@17.18.1 mcp`) or hosted Streamable HTTP MCP (`https://cmem.ai/api/mcp`):

```python
from adk_claude_mem import build_claude_mem_mcp_toolset

local_mcp = build_claude_mem_mcp_toolset(transport="stdio")
hosted_mcp = build_claude_mem_mcp_toolset(transport="http")
```

## Security & Isolation Guarantees

- **Strict project scoping:** `ClaudeMemMemoryService` fails closed (`ValueError`) if `project` is empty and defensively filters returned rows by `project`.
- **Cross-tenant isolation:** Every write tags `adk_app_name` and `adk_user_id` in metadata (overriding any colliding user keys), and `search_memory` filters out observations belonging to any other `app_name` or `user_id`.
- **Pre-write redaction:** `<private>...</private>` blocks and common secret/API key patterns (`sk-...`, `ghp_...`, `AIza...`, `AKIA...`, `Bearer ...`, `xox[bpas]-...`, PEM private keys) are redacted before sending payloads to `POST /api/memory/save`.
- **Read hygiene:** Automated batch fetches always pass `countAccess: false` so recall does not inflate relevance counters, and no browser `Origin`/`Referer` headers are emitted.
- **Graceful offline fallback:** When the local Claude-Mem worker (`http://127.0.0.1:37777`) is offline, `search_memory` returns `SearchMemoryResponse(memories=[])` instead of crashing agent runs.

## Development

```bash
uv venv --clear --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,mcp]"
.venv/bin/ruff check src tests
.venv/bin/pytest -v
uv build
```
