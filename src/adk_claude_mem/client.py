"""Async HTTP client for the verified Claude-Mem local worker API."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from .sanitize import (
    matches_project,
    redact_sensitive_text,
    sanitize_metadata,
    validate_project,
    validate_worker_url,
)

DEFAULT_WORKER_URL = "http://127.0.0.1:37777"
_OBS_ID_RE = re.compile(r"#(\d+)\b")


class ClaudeMemError(Exception):
    """Base error raised by ClaudeMemClient."""


class ClaudeMemOfflineError(ClaudeMemError):
    """Raised when the Claude-Mem local worker cannot be reached or fails."""


def resolve_token(token: str | None = None) -> str | None:
    """Return explicit token or CLAUDE_MEM_TOKEN from the environment."""
    candidate = token if token is not None else os.environ.get("CLAUDE_MEM_TOKEN")
    if isinstance(candidate, str) and candidate.strip():
        return candidate.strip()
    return None


def resolve_worker_url(worker_url: str | None = None) -> str:
    """Return explicit worker_url, CLAUDE_MEM_WORKER_URL, or the default."""
    candidate = worker_url or os.environ.get("CLAUDE_MEM_WORKER_URL") or DEFAULT_WORKER_URL
    return validate_worker_url(candidate)


def parse_observation_ids_from_text(text: str) -> list[int]:
    """Extract unique positive #<id> observation IDs in order of appearance."""
    if not isinstance(text, str) or not text:
        return []
    seen: set[int] = set()
    ids: list[int] = []
    for raw in _OBS_ID_RE.findall(text):
        obs_id = int(raw)
        if obs_id > 0 and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


class ClaudeMemClient:
    """Minimal async client covering verified Claude-Mem local worker HTTP routes."""

    def __init__(
        self,
        *,
        worker_url: str = DEFAULT_WORKER_URL,
        token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.worker_url = validate_worker_url(worker_url)
        self.token = resolve_token(token)
        self.timeout = float(timeout)

    def _headers(self, *, has_json_body: bool = False) -> dict[str, str]:
        # Never emit Origin, Referer, or Sec-Fetch-* browser headers.
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "claude-mem-adk/0.1.0",
        }
        if has_json_body:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["X-Claude-Mem-Token"] = self.token
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
    ) -> Any:
        headers = self._headers(has_json_body=json_body is not None)
        try:
            async with httpx.AsyncClient(
                base_url=self.worker_url,
                timeout=self.timeout,
                trust_env=False,
            ) as client:
                response = await client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise ClaudeMemOfflineError(
                f"Claude-Mem worker unavailable at {self.worker_url}: {exc}"
            ) from exc

        if response.status_code >= 500:
            raise ClaudeMemOfflineError(
                f"Claude-Mem worker returned HTTP {response.status_code} on {path}"
            )
        if response.status_code >= 400:
            raise ClaudeMemError(
                f"Claude-Mem worker rejected {method} {path} with HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
        return response.json()

    async def health(self) -> dict[str, Any]:
        """Probe GET /api/health."""
        data = await self._request("GET", "/api/health")
        return data if isinstance(data, dict) else {"status": "unknown", "raw": data}

    async def search(
        self,
        *,
        query: str,
        project: str,
        limit: int = 10,
        obs_type: str | None = None,
    ) -> dict[str, Any]:
        """Step 1 index discovery via GET /api/search?format=json."""
        clean_project = validate_project(project)
        params: dict[str, Any] = {
            "format": "json",
            "project": clean_project,
            "limit": max(1, int(limit)),
        }
        if isinstance(query, str) and query.strip():
            params["query"] = query.strip()
        if isinstance(obs_type, str) and obs_type.strip():
            params["type"] = obs_type.strip()

        data = await self._request("GET", "/api/search", params=params)
        if not isinstance(data, dict):
            return {"observations": [], "sessions": [], "prompts": [], "totalResults": 0}
        observations = data.get("observations")
        if isinstance(observations, list):
            data = {
                **data,
                "observations": [
                    row
                    for row in observations
                    if isinstance(row, Mapping) and matches_project(row, clean_project)
                ],
            }
        return data

    async def semantic_context(
        self,
        *,
        query: str,
        project: str,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 1b semantic fallback via POST /api/context/semantic (query len >= 3)."""
        clean_project = validate_project(project)
        clean_query = query.strip() if isinstance(query, str) else ""
        if len(clean_query) < 3:
            return {"context": "", "count": 0, "ids": []}

        data = await self._request(
            "POST",
            "/api/context/semantic",
            json_body={
                "q": clean_query,
                "project": clean_project,
                "limit": max(1, int(limit)),
                "format": "index",
            },
        )
        if not isinstance(data, dict):
            return {"context": "", "count": 0, "ids": []}
        context = data.get("context") if isinstance(data.get("context"), str) else ""
        ids = parse_observation_ids_from_text(context)
        return {
            "context": context,
            "count": data.get("count", len(ids)),
            "ids": ids,
        }

    async def timeline(
        self,
        *,
        project: str,
        anchor: int | None = None,
        query: str | None = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> dict[str, Any]:
        """Step 2 chronological context via GET /api/timeline."""
        clean_project = validate_project(project)
        clean_query = query.strip() if isinstance(query, str) and query.strip() else None

        if anchor is not None and clean_query is not None:
            raise ValueError("anchor and query are mutually exclusive")
        if anchor is None and clean_query is None:
            raise ValueError("either anchor or query must be provided")

        params: dict[str, Any] = {
            "project": clean_project,
            "depth_before": max(0, int(depth_before)),
            "depth_after": max(0, int(depth_after)),
        }
        if anchor is not None:
            if int(anchor) <= 0:
                raise ValueError("anchor must be a positive integer")
            params["anchor"] = int(anchor)
        else:
            params["query"] = clean_query

        data = await self._request("GET", "/api/timeline", params=params)
        text = ""
        if isinstance(data, dict) and isinstance(data.get("content"), list):
            parts = [
                item.get("text", "")
                for item in data["content"]
                if isinstance(item, Mapping) and isinstance(item.get("text"), str)
            ]
            text = "\n".join(part for part in parts if part)
        elif isinstance(data, dict) and isinstance(data.get("text"), str):
            text = data["text"]
        return {
            "text": text,
            "ids": parse_observation_ids_from_text(text),
            "raw": data,
        }

    async def get_observations(
        self,
        *,
        ids: Sequence[int],
        project: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Step 3 full observations via POST /api/observations/batch (countAccess=False)."""
        clean_project = validate_project(project)
        seen: set[int] = set()
        clean_ids: list[int] = []
        for raw_id in ids:
            obs_id = int(raw_id)
            if obs_id > 0 and obs_id not in seen:
                seen.add(obs_id)
                clean_ids.append(obs_id)
        if not clean_ids:
            return []

        effective_limit = max(1, int(limit)) if limit is not None else len(clean_ids)
        data = await self._request(
            "POST",
            "/api/observations/batch",
            json_body={
                "ids": clean_ids,
                "project": clean_project,
                "countAccess": False,
                "limit": effective_limit,
            },
        )

        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict) and isinstance(data.get("observations"), list):
            rows = data["observations"]
        else:
            rows = []

        return [
            dict(row)
            for row in rows
            if isinstance(row, Mapping) and matches_project(row, clean_project)
        ]

    async def save_memory(
        self,
        *,
        text: str,
        project: str,
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        """Explicit opt-in save via POST /api/memory/save with prior redaction."""
        clean_project = validate_project(project)
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        clean_text = redact_sensitive_text(text).strip()
        if not clean_text:
            raise ValueError("text must be non-empty")

        payload: dict[str, Any] = {
            "text": clean_text,
            "project": clean_project,
        }
        if isinstance(title, str) and title.strip():
            clean_title = redact_sensitive_text(title).strip()
            if clean_title:
                payload["title"] = clean_title
        if metadata:
            clean_meta = sanitize_metadata(metadata)
            if "project" in clean_meta:
                clean_meta["project"] = clean_project
            payload["metadata"] = clean_meta
        if isinstance(cwd, str) and cwd.strip():
            payload["cwd"] = cwd.strip()

        data = await self._request("POST", "/api/memory/save", json_body=payload)
        return data if isinstance(data, dict) else {"success": True, "raw": data}

    async def progressive_search(
        self,
        *,
        query: str,
        project: str,
        limit: int = 10,
        obs_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run Step 1 search -> Step 1b semantic fallback (len >= 3) -> Step 3 batch fetch."""
        clean_project = validate_project(project)
        clean_query = query.strip() if isinstance(query, str) else ""
        if not clean_query:
            return []

        search_res = await self.search(
            query=clean_query,
            project=clean_project,
            limit=limit,
            obs_type=obs_type,
        )
        candidate_ids: list[int] = []
        for row in search_res.get("observations", []):
            raw_id = row.get("id") if isinstance(row, Mapping) else None
            if isinstance(raw_id, int) and raw_id > 0 and raw_id not in candidate_ids:
                candidate_ids.append(raw_id)

        if not candidate_ids and len(clean_query) >= 3:
            semantic_res = await self.semantic_context(
                query=clean_query,
                project=clean_project,
                limit=limit,
            )
            candidate_ids = semantic_res.get("ids", [])

        if not candidate_ids:
            return []

        return await self.get_observations(
            ids=candidate_ids[: max(1, int(limit))],
            project=clean_project,
            limit=limit,
        )
