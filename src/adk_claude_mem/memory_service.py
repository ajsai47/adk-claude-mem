"""Google ADK BaseMemoryService implementation backed by Claude-Mem."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types
from typing_extensions import override

from .client import DEFAULT_WORKER_URL, ClaudeMemClient, ClaudeMemError
from .sanitize import (
    matches_project,
    matches_tenant,
    parse_row_metadata,
    redact_sensitive_text,
    sanitize_metadata,
    validate_non_empty_str,
    validate_project,
)

if TYPE_CHECKING:
    from google.adk.events.event import Event
    from google.adk.sessions.session import Session

logger = logging.getLogger(__name__)


def _extract_visible_text(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    texts = [
        part.text.strip()
        for part in content.parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    ]
    return "\n".join(text for text in texts if text)


def _format_iso_timestamp(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float)) and value > 0:
        seconds = value / 1000.0 if value > 1e11 else float(value)
        return datetime.fromtimestamp(seconds, tz=UTC).isoformat()
    return None


def _render_observation_text(row: Mapping[str, Any]) -> str:
    title = row.get("title")
    narrative = row.get("narrative") or row.get("text")
    subtitle = row.get("subtitle")
    facts = row.get("facts")

    lines: list[str] = []
    if isinstance(title, str) and title.strip():
        lines.append(title.strip())
    if isinstance(subtitle, str) and subtitle.strip() and subtitle.strip() != "Manual memory":
        lines.append(subtitle.strip())
    if isinstance(narrative, str) and narrative.strip():
        if not lines or narrative.strip() != lines[0]:
            lines.append(narrative.strip())
    if isinstance(facts, list):
        clean_facts = [str(f).strip() for f in facts if isinstance(f, str) and f.strip()]
        if clean_facts:
            lines.extend(f"- {fact}" for fact in clean_facts)
    return "\n".join(lines).strip()


class ClaudeMemMemoryService(BaseMemoryService):
    """ADK BaseMemoryService storing and recalling memories via Claude-Mem.

    Requires an explicit non-empty ``project`` name at initialization so all
    reads and writes are isolated to that Claude-Mem project, and scopes every
    record with ``app_name`` and ``user_id`` metadata to prevent cross-tenant
    leakage across ADK apps and users.
    """

    def __init__(
        self,
        *,
        project: str,
        worker_url: str = DEFAULT_WORKER_URL,
        token: str | None = None,
        timeout: float = 10.0,
        search_limit: int = 10,
        require_tenant_tags: bool = False,
        raise_on_offline: bool = False,
        client: ClaudeMemClient | None = None,
    ) -> None:
        self.project = validate_project(project)
        self.search_limit = max(1, int(search_limit))
        self.require_tenant_tags = bool(require_tenant_tags)
        self.raise_on_offline = bool(raise_on_offline)
        self.client = client or ClaudeMemClient(
            worker_url=worker_url,
            token=token,
            timeout=timeout,
        )

    def _build_tenant_metadata(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str | None = None,
        author: str | None = None,
        timestamp: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        merged = sanitize_metadata(extra)
        if session_id:
            merged["session_id"] = session_id
        if author:
            merged["author"] = author
        if timestamp:
            merged["timestamp"] = timestamp
        # Reserved routing/tenant keys always take precedence over user metadata.
        merged.update(
            {
                "platformSource": "google-adk",
                "project": self.project,
                "adk_app_name": app_name,
                "adk_user_id": user_id,
                "app_name": app_name,
                "user_id": user_id,
            }
        )
        return merged

    async def _save_item(
        self,
        *,
        text: str,
        title: str,
        metadata: Mapping[str, Any],
    ) -> None:
        clean_text = redact_sensitive_text(text).strip()
        if not clean_text:
            return
        try:
            await self.client.save_memory(
                text=clean_text,
                title=title,
                project=self.project,
                metadata=metadata,
            )
        except ClaudeMemError as exc:
            if self.raise_on_offline:
                raise
            logger.warning("Claude-Mem offline during memory write; skipping: %s", exc)

    @override
    async def add_session_to_memory(self, session: Session) -> None:
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
            session_id=session.id,
        )

    @override
    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        clean_app = validate_non_empty_str(app_name, "app_name")
        clean_user = validate_non_empty_str(user_id, "user_id")

        for event in events:
            raw_text = _extract_visible_text(event.content)
            if not raw_text:
                continue
            clean_text = redact_sensitive_text(raw_text).strip()
            if not clean_text:
                continue

            extra: dict[str, Any] = {}
            if event.custom_metadata:
                extra.update(event.custom_metadata)
            if custom_metadata:
                extra.update(custom_metadata)
            if event.id:
                extra["event_id"] = event.id

            iso_ts = _format_iso_timestamp(event.timestamp)
            author = event.author or None
            first_line = clean_text.splitlines()[0][:72]
            title_prefix = f"[{clean_app}/{clean_user}]"
            title = (
                f"{title_prefix} {author}: {first_line}"
                if author
                else f"{title_prefix} {first_line}"
            )

            metadata = self._build_tenant_metadata(
                app_name=clean_app,
                user_id=clean_user,
                session_id=session_id,
                author=author,
                timestamp=iso_ts,
                extra=extra,
            )
            await self._save_item(text=clean_text, title=title, metadata=metadata)

    @override
    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        clean_app = validate_non_empty_str(app_name, "app_name")
        clean_user = validate_non_empty_str(user_id, "user_id")

        for entry in memories:
            raw_text = _extract_visible_text(entry.content)
            if not raw_text:
                continue
            clean_text = redact_sensitive_text(raw_text).strip()
            if not clean_text:
                continue

            extra: dict[str, Any] = {}
            if entry.custom_metadata:
                extra.update(entry.custom_metadata)
            if custom_metadata:
                extra.update(custom_metadata)
            if entry.id:
                extra["memory_id"] = entry.id

            iso_ts = _format_iso_timestamp(entry.timestamp)
            author = entry.author or None
            first_line = clean_text.splitlines()[0][:72]
            title_prefix = f"[{clean_app}/{clean_user}]"
            title = (
                f"{title_prefix} {author}: {first_line}"
                if author
                else f"{title_prefix} {first_line}"
            )

            metadata = self._build_tenant_metadata(
                app_name=clean_app,
                user_id=clean_user,
                author=author,
                timestamp=iso_ts,
                extra=extra,
            )
            await self._save_item(text=clean_text, title=title, metadata=metadata)

    @override
    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        clean_app = validate_non_empty_str(app_name, "app_name")
        clean_user = validate_non_empty_str(user_id, "user_id")
        if not isinstance(query, str) or not query.strip():
            return SearchMemoryResponse(memories=[])

        fetch_limit = max(self.search_limit * 3, 20)
        try:
            observations = await self.client.progressive_search(
                query=query.strip(),
                project=self.project,
                limit=fetch_limit,
            )
        except ClaudeMemError as exc:
            if self.raise_on_offline:
                raise
            logger.warning("Claude-Mem offline during search_memory; returning empty: %s", exc)
            return SearchMemoryResponse(memories=[])

        entries: list[MemoryEntry] = []
        for row in observations:
            if not matches_project(row, self.project):
                continue
            if not matches_tenant(
                row,
                app_name=clean_app,
                user_id=clean_user,
                require_tenant_tags=self.require_tenant_tags,
            ):
                continue

            rendered = _render_observation_text(row)
            if not rendered:
                continue

            row_meta = parse_row_metadata(row.get("metadata"))
            obs_id = row.get("id")
            entry_custom_meta = {
                **sanitize_metadata(row_meta),
                "project": self.project,
                "adk_app_name": clean_app,
                "adk_user_id": clean_user,
            }
            if obs_id is not None:
                entry_custom_meta["claude_mem_id"] = obs_id
            if isinstance(row.get("type"), str):
                entry_custom_meta["type"] = row["type"]
            if isinstance(row.get("title"), str):
                entry_custom_meta["title"] = row["title"]

            author = row_meta.get("author") or row.get("author") or "claude-mem"
            timestamp = (
                _format_iso_timestamp(row_meta.get("timestamp"))
                or _format_iso_timestamp(row.get("created_at"))
                or _format_iso_timestamp(row.get("created_at_epoch"))
            )
            entries.append(
                MemoryEntry(
                    id=str(obs_id) if obs_id is not None else None,
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=rendered)],
                    ),
                    author=str(author) if author else None,
                    timestamp=timestamp,
                    custom_metadata=entry_custom_meta,
                )
            )
            if len(entries) >= self.search_limit:
                break

        return SearchMemoryResponse(memories=entries)
