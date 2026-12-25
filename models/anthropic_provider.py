import time
from typing import Any, Optional

import httpx

from models.base import CHEAP_MODEL, ModelResponse, Provider, ProviderError
from models.config import ProviderConfig
from models.pricing import calculate_cost, estimate_tokens, get_spec

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
SYSTEM_PROMPT = "Answer the question accurately and concisely."


class AnthropicProvider(Provider):
    def __init__(self, config: ProviderConfig, client: Optional[Any] = None) -> None:
        if not config.api_key:
            raise ProviderError("API key is missing")
        self._config = config
        self._client = client

    def __repr__(self) -> str:
        return "AnthropicProvider(cheap=%r, strong=%r)" % (
            self._config.cheap_model, self._config.strong_model)

    def _http(self) -> Any:
        if self._client is None:
            self._client = httpx.Client()
        return self._client

    def generate(self, prompt: str, model_name: str) -> ModelResponse:
        spec = get_spec(model_name)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ProviderError("Prompt must be a non-empty string")
        real_model = (
            self._config.cheap_model if model_name == CHEAP_MODEL else self._config.strong_model
        )
        body = {
            "model": real_model,
            "max_tokens": self._config.max_output_tokens,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "x-api-key": self._config.api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }
        start = time.perf_counter()
        try:
            resp = self._http().post(
                API_URL, headers=headers, json=body, timeout=self._config.timeout_seconds)
        except httpx.TimeoutException:
            raise ProviderError("Request timed out after %ss" % self._config.timeout_seconds)
        except httpx.HTTPError as exc:
            raise ProviderError("Network error: %s" % type(exc).__name__)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        data = self._parse(resp)
        answer = self._answer_text(data)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_tok = self._count(usage.get("input_tokens"), estimate_tokens(prompt))
        out_tok = self._count(usage.get("output_tokens"), estimate_tokens(answer))
        return ModelResponse(
            answer=answer,
            model_name=model_name,
            estimated_input_tokens=in_tok,
            estimated_output_tokens=out_tok,
            latency_ms=latency_ms,
            estimated_cost=calculate_cost(spec, in_tok, out_tok),
        )

    @staticmethod
    def _count(value: Any, fallback: int) -> int:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return fallback

    @staticmethod
    def _parse(resp: Any) -> dict:
        status = resp.status_code
        try:
            data = resp.json()
        except ValueError:
            data = None
        if status != 200:
            detail = ""
            if isinstance(data, dict) and isinstance(data.get("error"), dict):
                detail = str(data["error"].get("message", ""))[:200]
            if status in (401, 403):
                raise ProviderError("Authentication failed (HTTP %d); check LLM_API_KEY" % status)
            if status == 429:
                raise ProviderError("Rate limited or quota exceeded (HTTP 429)")
            raise ProviderError("API error HTTP %d%s" % (status, ": " + detail if detail else ""))
        if not isinstance(data, dict):
            raise ProviderError("Malformed response: body is not a JSON object")
        return data

    @staticmethod
    def _answer_text(data: dict) -> str:
        content = data.get("content")
        if not isinstance(content, list) or not content:
            raise ProviderError("Malformed response: missing content")
        parts = [
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        answer = "".join(parts).strip()
        if not answer:
            raise ProviderError("Malformed response: no text in content")
        return answer
