"""Local Ollama LLM client with model discovery, graceful errors, and Pydantic output validation."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached or has no usable model."""


class StructuredOutputError(ValueError):
    """Raised when an LLM fails to produce valid Pydantic-validated JSON after retries."""


class OllamaService:
    """Async client for local Ollama inference with structured Pydantic validation."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "llama3.2:latest",
        fallback_models: Optional[list[str]] = None,
        timeout_seconds: float = 240.0,
        temperature: float = 0.1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.configured_model = model
        self.fallback_models = fallback_models or ["llama3.2:3b", "llama3.2:latest", "qwen2.5:3b"]
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self._resolved_model: Optional[str] = None

    async def check_health(self) -> dict[str, Any]:
        """Inspect Ollama reachability and installed local models."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            return {
                "available": False,
                "base_url": self.base_url,
                "configured_model": self.configured_model,
                "active_model": None,
                "installed_models": [],
                "error": f"Ollama unreachable at {self.base_url}: {exc}",
            }

        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        active = self._pick_model(models)
        self._resolved_model = active
        return {
            "available": active is not None,
            "base_url": self.base_url,
            "configured_model": self.configured_model,
            "active_model": active,
            "installed_models": models,
            "error": None if active else "No Ollama models installed. Run: ollama pull llama3.2:3b",
        }

    def _pick_model(self, installed_models: list[str]) -> Optional[str]:
        if not installed_models:
            return None
        if self.configured_model in installed_models:
            return self.configured_model
        # Handle llama3.2:3b <-> llama3.2:latest aliasing gracefully
        for candidate in self.fallback_models:
            if candidate in installed_models:
                return candidate
        base_prefix = self.configured_model.split(":")[0]
        for model in installed_models:
            if model.startswith(base_prefix):
                return model
        return installed_models[0]

    async def resolve_active_model(self) -> str:
        """Verify Ollama is reachable and return the active local model name."""
        health = await self.check_health()
        if not health["available"] or not health["active_model"]:
            raise OllamaUnavailableError(
                health.get("error")
                or f"Ollama is unavailable at {self.base_url}. Start Ollama and pull a model."
            )
        return str(health["active_model"])

    @staticmethod
    def _extract_json_text(raw_text: str, allow_repair: bool = True) -> str:
        """Extract and optionally repair JSON object from raw model output."""
        text = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        else:
            first_brace = text.find("{")
            last_brace = text.rfind("}")
            if first_brace != -1 and last_brace > first_brace:
                text = text[first_brace : last_brace + 1]

        if not allow_repair:
            return text

        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            cleaned = re.sub(r",\s*([}\]])", r"\1", text)
            try:
                json.loads(cleaned)
                return cleaned
            except json.JSONDecodeError:
                try:
                    from json_repair import repair_json  # type: ignore

                    repaired = repair_json(cleaned)
                    if isinstance(repaired, str) and repaired.strip().startswith("{"):
                        return repaired
                except Exception:
                    pass
                return cleaned

    async def generate_raw_json(
        self,
        system_prompt: str,
        user_prompt: str,
        simulate_failure: bool = False,
        simulate_malformed: bool = False,
    ) -> str:
        """Call Ollama /api/chat requesting JSON output."""
        if simulate_failure:
            raise OllamaUnavailableError("Simulated Ollama connection failure")
        if simulate_malformed:
            return "{malformed_json: [this is intentionally invalid structured output"

        model_name = self._resolved_model or await self.resolve_active_model()
        payload = {
            "model": model_name,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "num_ctx": 2048,
                "num_predict": 1400,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        import time

        started = time.perf_counter()
        logger.info("Sending Ollama chat request (model=%s, prompt_chars=%d)", model_name, len(user_prompt))
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            detail = str(exc) or repr(exc)
            raise OllamaUnavailableError(
                f"Ollama chat request failed ({self.base_url}, model={model_name}): "
                f"{type(exc).__name__}: {detail}"
            ) from exc

        elapsed = time.perf_counter() - started
        logger.info("Ollama response received in %.2fs (model=%s)", elapsed, model_name)

        message = body.get("message") or {}
        content = message.get("content", "")
        if not content:
            raise StructuredOutputError("Ollama returned an empty response body")
        return str(content)

    @staticmethod
    def _compact_schema_spec(response_model: Type[BaseModel]) -> str:
        """Build a concise JSON field specification including nested object keys."""
        schema = response_model.model_json_schema()
        defs = schema.get("$defs", {})

        def describe(prop: dict[str, Any]) -> str:
            if "enum" in prop:
                return "|".join(f'"{v}"' for v in prop["enum"])
            if "$ref" in prop:
                ref_name = prop["$ref"].split("/")[-1]
                ref_schema = defs.get(ref_name, {})
                if "enum" in ref_schema:
                    return "|".join(f'"{v}"' for v in ref_schema["enum"])
                if "properties" in ref_schema:
                    inner = ", ".join(f'"{k}": {describe(v)}' for k, v in ref_schema["properties"].items())
                    return "{ " + inner + " }"
            if prop.get("type") == "array":
                items = prop.get("items", {})
                return f"[{describe(items)}]"
            return f"<{prop.get('type', 'string')}>"

        props = schema.get("properties", {})
        fields = [f'"{k}": {describe(v)}' for k, v in props.items()]
        return "{ " + ", ".join(fields) + " }"

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[TModel],
        max_retries: int = 2,
        simulate_failure: bool = False,
        simulate_malformed: bool = False,
    ) -> TModel:
        """Invoke Ollama and strictly validate JSON output against a Pydantic model with retries."""
        compact_spec = self._compact_schema_spec(response_model)
        augmented_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT REQUIREMENT:\n"
            "Return ONLY a single valid JSON object with these top-level keys (keep values concise): "
            f"{compact_spec}"
        )

        last_error: Optional[str] = None
        current_prompt = user_prompt

        for attempt in range(1, max_retries + 2):
            raw = await self.generate_raw_json(
                system_prompt=augmented_system,
                user_prompt=current_prompt,
                simulate_failure=simulate_failure,
                simulate_malformed=simulate_malformed,
            )
            extracted = self._extract_json_text(raw, allow_repair=not simulate_malformed)
            try:
                return response_model.model_validate_json(extracted)
            except (ValidationError, json.JSONDecodeError) as exc:
                last_error = f"Attempt {attempt} validation failed: {exc}"
                logger.warning("Structured output validation failure (%s): %s", response_model.__name__, exc)
                current_prompt = (
                    f"{user_prompt}\n\n"
                    f"Your previous JSON output failed Pydantic schema validation:\n{exc}\n"
                    "Fix the JSON structure and field types and return ONLY valid JSON."
                )

        raise StructuredOutputError(
            f"Failed to produce valid {response_model.__name__} after {max_retries + 1} attempts. "
            f"Last error: {last_error}"
        )
