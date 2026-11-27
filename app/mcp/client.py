"""Genuine MCP Client communicating with the MCP Server via Streamable HTTP."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Optional, Type, TypeVar

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ValidationError

from app.database.models import MCPTraceEntry
from app.mcp.schemas import (
    GetDocumentSectionInput,
    RequestHumanApprovalInput,
    SaveResearchReportInput,
    SearchKnowledgeBaseInput,
)

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

INPUT_SCHEMA_MAP: dict[str, Type[BaseModel]] = {
    "search_knowledge_base": SearchKnowledgeBaseInput,
    "get_document_section": GetDocumentSectionInput,
    "request_human_approval": RequestHumanApprovalInput,
    "save_research_report": SaveResearchReportInput,
}

SENSITIVE_KEYS = {"api_key", "token", "secret", "password", "authorization", "cookie"}


class MCPClientError(RuntimeError):
    """Raised when an MCP tool call fails after exhausting retries."""

    def __init__(self, message: str, trace: Optional[MCPTraceEntry] = None) -> None:
        super().__init__(message)
        self.trace = trace


def redact_sensitive_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Redact potentially sensitive fields and overly long report bodies for execution logs."""
    redacted: dict[str, Any] = {}
    for key, value in data.items():
        lowered = key.lower()
        if any(secret in lowered for secret in SENSITIVE_KEYS):
            redacted[key] = "***REDACTED***"
        elif key == "report_content" and isinstance(value, str) and len(value) > 180:
            redacted[key] = f"{value[:180]}... [truncated {len(value)} chars]"
        elif isinstance(value, dict):
            redacted[key] = redact_sensitive_dict(value)
        else:
            redacted[key] = value
    return redacted


class ResearchMCPClient:
    """Async MCP client using the official MCP SDK Streamable HTTP transport."""

    def __init__(
        self,
        server_url: str,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        retry_base_delay: float = 0.5,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, max_retries)
        self.retry_base_delay = max(0.05, retry_base_delay)

    @property
    def health_url(self) -> str:
        if self.server_url.endswith("/mcp"):
            return f"{self.server_url[:-4]}/health"
        return f"{self.server_url}/health"

    async def check_health(self) -> dict[str, Any]:
        """Verify both MCP server HTTP health and live MCP tool discovery."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(self.health_url)
                resp.raise_for_status()
                http_health = resp.json()
        except Exception as exc:
            return {
                "available": False,
                "server_url": self.server_url,
                "tools": [],
                "error": f"MCP server unreachable at {self.server_url}: {exc}",
            }

        try:
            tools = await self.discover_tools()
            return {
                "available": True,
                "server_url": self.server_url,
                "transport": http_health.get("transport", "streamable-http"),
                "tools": tools,
                "knowledge_base": http_health.get("knowledge_base", {}),
                "error": None,
            }
        except Exception as exc:
            return {
                "available": False,
                "server_url": self.server_url,
                "tools": [],
                "error": f"MCP tool discovery failed: {exc}",
            }

    async def discover_tools(self) -> list[dict[str, Any]]:
        """Discover registered tools and their schemas over the live MCP protocol."""

        async def _discover() -> list[dict[str, Any]]:
            async with streamable_http_client(self.server_url) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_result = await session.list_tools()
                    discovered: list[dict[str, Any]] = []
                    for tool in tools_result.tools:
                        read_only = bool(
                            tool.annotations.readOnlyHint
                            if tool.annotations and tool.annotations.readOnlyHint is not None
                            else False
                        )
                        discovered.append(
                            {
                                "name": tool.name,
                                "description": tool.description or "",
                                "read_only": read_only,
                                "input_schema": tool.inputSchema,
                            }
                        )
                    return discovered

        return await asyncio.wait_for(_discover(), timeout=self.timeout_seconds)

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        output_model: Type[TModel],
        simulate_timeout: bool = False,
        simulate_malformed: bool = False,
    ) -> tuple[TModel, MCPTraceEntry]:
        """Invoke an MCP tool over Streamable HTTP with Pydantic validation, timeout, and backoff retries."""
        input_schema = INPUT_SCHEMA_MAP.get(tool_name)
        if input_schema is not None:
            validated_args = input_schema.model_validate(arguments).model_dump(mode="json")
        else:
            validated_args = dict(arguments)

        redacted_args = redact_sensitive_dict(validated_args)
        started = time.perf_counter()
        last_error: Optional[str] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                raw_payload = await asyncio.wait_for(
                    self._invoke_once(
                        tool_name=tool_name,
                        arguments=validated_args,
                        simulate_timeout=simulate_timeout,
                        simulate_malformed=simulate_malformed,
                    ),
                    timeout=self.timeout_seconds,
                )
                parsed = output_model.model_validate(raw_payload)
                duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                preview = parsed.model_dump_json()[:240]
                trace = MCPTraceEntry(
                    tool_name=tool_name,
                    arguments=redacted_args,
                    status="SUCCESS",
                    attempts=attempt,
                    duration_ms=duration_ms,
                    result_preview=preview,
                )
                return parsed, trace
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "MCP tool '%s' failed on attempt %d/%d: %s",
                    tool_name,
                    attempt,
                    self.max_retries,
                    last_error,
                )
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    await asyncio.sleep(delay)

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        failed_trace = MCPTraceEntry(
            tool_name=tool_name,
            arguments=redacted_args,
            status="FAILED",
            attempts=self.max_retries,
            duration_ms=duration_ms,
            error=last_error,
        )
        raise MCPClientError(
            f"MCP tool '{tool_name}' failed after {self.max_retries} attempts: {last_error}",
            trace=failed_trace,
        )

    async def _invoke_once(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        simulate_timeout: bool = False,
        simulate_malformed: bool = False,
    ) -> dict[str, Any]:
        if simulate_timeout:
            await asyncio.sleep(0.05)
            raise asyncio.TimeoutError(f"Simulated MCP tool timeout for '{tool_name}'")

        async with streamable_http_client(self.server_url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)

        if simulate_malformed:
            raise ValidationError.from_exception_data(
                "SimulatedMalformedMCPResponse",
                [{"type": "missing", "loc": ("simulated_corrupt_payload",), "msg": "Malformed MCP payload", "input": {}}],
            )

        if result.isError:
            error_texts = [
                getattr(block, "text", str(block)) for block in (result.content or [])
            ]
            raise RuntimeError("MCP server returned tool error: " + " | ".join(error_texts))

        if result.structuredContent is not None and isinstance(result.structuredContent, dict):
            # FastMCP sometimes wraps primitive/dict returns under 'result' or directly as dict
            if set(result.structuredContent.keys()) == {"result"} and isinstance(
                result.structuredContent["result"], dict
            ):
                return result.structuredContent["result"]
            return result.structuredContent

        for block in result.content or []:
            text = getattr(block, "text", None)
            if text:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
        raise ValueError(f"MCP tool '{tool_name}' returned empty or non-JSON content")
