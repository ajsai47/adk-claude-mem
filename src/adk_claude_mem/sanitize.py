"""Input validation, project/tenant isolation, and secret redaction helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

_PRIVATE_INNERMOST_RE = re.compile(
    r"<private\b[^>]*>(?:(?!</?private\b).)*?</private\s*>",
    re.IGNORECASE | re.DOTALL,
)
_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-~+/]+=*", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{12,}\b")
_GH_TOKEN_RE = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})\b")
_GOOGLE_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_SLACK_TOKEN_RE = re.compile(r"\bxox[bpas]-[0-9A-Za-z-]{10,}\b")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")


def validate_project(project: str) -> str:
    """Validate and normalize a required non-empty Claude-Mem project name."""
    if not isinstance(project, str) or not project.strip():
        raise ValueError("project must be a non-empty string")
    return project.strip()


def validate_non_empty_str(value: str, field_name: str) -> str:
    """Validate and normalize a required non-empty string argument."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def validate_worker_url(worker_url: str) -> str:
    """Validate an HTTP(S) Claude-Mem worker base URL and strip trailing slash."""
    if not isinstance(worker_url, str) or not worker_url.strip():
        raise ValueError("worker_url must be a non-empty HTTP(S) URL")
    cleaned = worker_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid worker_url: {worker_url!r}")
    return cleaned


def redact_sensitive_text(text: str) -> str:
    """Redact <private> blocks (including nested tags) and secret patterns."""
    if not text:
        return text
    cleaned = text
    while True:
        cleaned, replacements = _PRIVATE_INNERMOST_RE.subn("[REDACTED_PRIVATE]", cleaned)
        if replacements == 0:
            break
    cleaned = _PEM_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SK_KEY_RE.sub("[REDACTED_API_KEY]", cleaned)
    cleaned = _GH_TOKEN_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _GOOGLE_KEY_RE.sub("[REDACTED_API_KEY]", cleaned)
    cleaned = _AWS_KEY_RE.sub("[REDACTED_AWS_KEY]", cleaned)
    cleaned = _SLACK_TOKEN_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _HF_TOKEN_RE.sub("[REDACTED_TOKEN]", cleaned)
    return cleaned


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {
            redact_sensitive_text(str(k)): _sanitize_value(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    return redact_sensitive_text(str(value))


def sanitize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a JSON-safe, redacted copy of optional metadata."""
    if not metadata:
        return {}
    return {
        redact_sensitive_text(str(k)): _sanitize_value(v)
        for k, v in metadata.items()
    }


def parse_row_metadata(raw_metadata: Any) -> dict[str, Any]:
    """Parse observation metadata stored as either a dict or a JSON string."""
    if isinstance(raw_metadata, Mapping):
        return dict(raw_metadata)
    if isinstance(raw_metadata, str) and raw_metadata.strip():
        try:
            parsed = json.loads(raw_metadata)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def matches_project(row: Mapping[str, Any], expected_project: str) -> bool:
    """Return True unless the observation explicitly belongs to another project."""
    meta = parse_row_metadata(row.get("metadata"))
    for candidate in (row.get("project"), meta.get("project")):
        if isinstance(candidate, str) and candidate.strip():
            if candidate.strip() != expected_project:
                return False
    return True


def matches_tenant(
    row: Mapping[str, Any],
    *,
    app_name: str,
    user_id: str,
    require_tenant_tags: bool = False,
) -> bool:
    """Defensively enforce ADK app_name/user_id tenant isolation on returned rows."""
    meta = parse_row_metadata(row.get("metadata"))
    row_app = meta.get("adk_app_name") or meta.get("app_name") or row.get("app_name")
    row_user = meta.get("adk_user_id") or meta.get("user_id") or row.get("user_id")

    if isinstance(row_app, str) and row_app.strip():
        if row_app.strip() != app_name:
            return False
    elif require_tenant_tags:
        return False

    if isinstance(row_user, str) and row_user.strip():
        if row_user.strip() != user_id:
            return False
    elif require_tenant_tags:
        return False

    return True
