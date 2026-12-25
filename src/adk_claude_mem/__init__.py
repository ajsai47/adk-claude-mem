"""Native Google ADK BaseMemoryService and progressive-disclosure tools for Claude-Mem."""

from .client import (
    DEFAULT_WORKER_URL,
    ClaudeMemClient,
    ClaudeMemError,
    ClaudeMemOfflineError,
)
from .memory_service import ClaudeMemMemoryService
from .sanitize import redact_sensitive_text, validate_project
from .tools import (
    HOSTED_MCP_URL,
    PINNED_CLAUDE_MEM_NPX_PACKAGE,
    build_claude_mem_mcp_toolset,
    build_claude_mem_tools,
    claude_mem_get_observations,
    claude_mem_save_memory,
    claude_mem_search,
    claude_mem_timeline,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_WORKER_URL",
    "HOSTED_MCP_URL",
    "PINNED_CLAUDE_MEM_NPX_PACKAGE",
    "ClaudeMemClient",
    "ClaudeMemError",
    "ClaudeMemOfflineError",
    "ClaudeMemMemoryService",
    "build_claude_mem_mcp_toolset",
    "build_claude_mem_tools",
    "claude_mem_get_observations",
    "claude_mem_save_memory",
    "claude_mem_search",
    "claude_mem_timeline",
    "redact_sensitive_text",
    "validate_project",
]
