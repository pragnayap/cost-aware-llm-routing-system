import io

import httpx
import pytest

from models import (
    CHEAP_MODEL,
    STRONG_MODEL,
    AnthropicProvider,
    ConfigError,
    InvalidModelError,
    MockProvider,
    ModelResponse,
    Provider,
    ProviderError,
    load_config,
    provider_from_env,
)
from models.anthropic_provider import API_URL, API_VERSION
from models.pricing import calculate_cost, get_spec
from models.smoke_test import main

KEY = "sk-test-SECRET-123"
ENV = {"LLM_MODE": "anthropic", "LLM_API_KEY": KEY}


class FakeResponse:
    def __init__(self, status_code=200, payload=None, bad_json=False):
        self.status_code = status_code
        self._payload = payload
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if self.error:
            raise self.error
        return self.response


def ok_payload(text="Paris", input_tokens=12, output_tokens=3):
    return {
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def make(client, env=None):
    return AnthropicProvider(load_config(env or ENV), client=client)


def test_successful_response_fields_and_request():
    client = FakeClient(FakeResponse(200, ok_payload()))
    resp = make(client).generate("What is the capital of France?", CHEAP_MODEL)
    assert isinstance(resp, ModelResponse)
    assert resp.answer == "Paris"
    assert resp.model_name == CHEAP_MODEL
    assert (resp.estimated_input_tokens, resp.estimated_output_tokens) == (12, 3)
    assert resp.estimated_cost == calculate_cost(get_spec(CHEAP_MODEL), 12, 3)
    assert resp.latency_ms >= 0
    call = client.calls[0]
    assert call["url"] == API_URL
    assert call["headers"]["x-api-key"] == KEY
    assert call["headers"]["anthropic-version"] == API_VERSION
    assert call["json"]["model"] == "claude-haiku-5-5"
    assert call["json"]["max_tokens"] == 300
    assert call["json"]["messages"] == [{"role": "user", "content": "What is the capital of France?"}]
    assert call["timeout"] == 30.0


def test_is_a_provider_and_strong_model_uses_strong_name():
    client = FakeClient(FakeResponse(200, ok_payload()))
    provider = make(client)
    assert isinstance(provider, Provider)
    resp = provider.generate("hi", STRONG_MODEL)
    assert resp.model_name == STRONG_MODEL
    assert client.calls[0]["json"]["model"] == "claude-sonnet-5-5"


def test_env_settings_are_applied():
    env = dict(ENV, LLM_CHEAP_MODEL="my-cheap", LLM_STRONG_MODEL="my-strong",
               LLM_TIMEOUT_SECONDS="5", LLM_MAX_OUTPUT_TOKENS="50")
    client = FakeClient(FakeResponse(200, ok_payload()))
    make(client, env).generate("hi", CHEAP_MODEL)
    call = client.calls[0]
    assert call["json"]["model"] == "my-cheap"
    assert call["json"]["max_tokens"] == 50
    assert call["timeout"] == 5.0


def test_missing_usage_falls_back_to_estimates():
    client = FakeClient(FakeResponse(200, {"content": [{"type": "text", "text": "x" * 40}]}))
    resp = make(client).generate("y" * 20, CHEAP_MODEL)
    assert (resp.estimated_input_tokens, resp.estimated_output_tokens) == (5, 10)


@pytest.mark.parametrize("env", [
    {"LLM_MODE": "anthropic"},
    {"LLM_MODE": "anthropic", "LLM_API_KEY": ""},
    {"LLM_MODE": "anthropic", "LLM_API_KEY": "   "},
])
def test_missing_api_key_fails_clearly(env):
    with pytest.raises(ConfigError) as exc:
        load_config(env)
    assert "LLM_API_KEY" in str(exc.value)
    with pytest.raises(ConfigError):
        provider_from_env(env)


def test_provider_refuses_to_build_without_key():
    from models.config import ProviderConfig
    with pytest.raises(ProviderError):
        AnthropicProvider(ProviderConfig(mode="anthropic"))


def test_timeout_is_a_provider_error():
    client = FakeClient(error=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderError, match="timed out"):
        make(client).generate("hi", CHEAP_MODEL)


def test_network_error_is_a_provider_error():
    client = FakeClient(error=httpx.ConnectError("down"))
    with pytest.raises(ProviderError, match="Network error"):
        make(client).generate("hi", CHEAP_MODEL)


@pytest.mark.parametrize("status,fragment", [
    (401, "Authentication failed"),
    (403, "Authentication failed"),
    (429, "Rate limited"),
    (500, "HTTP 500"),
    (400, "bad request body"),
])
def test_http_errors(status, fragment):
    payload = {"error": {"type": "x", "message": "bad request body"}}
    client = FakeClient(FakeResponse(status, payload))
    with pytest.raises(ProviderError, match=fragment):
        make(client).generate("hi", CHEAP_MODEL)


def test_error_response_with_unreadable_body():
    client = FakeClient(FakeResponse(502, bad_json=True))
    with pytest.raises(ProviderError, match="HTTP 502"):
        make(client).generate("hi", CHEAP_MODEL)


@pytest.mark.parametrize("response", [
    FakeResponse(200, bad_json=True),
    FakeResponse(200, ["not", "an", "object"]),
    FakeResponse(200, {}),
    FakeResponse(200, {"content": []}),
    FakeResponse(200, {"content": "text"}),
    FakeResponse(200, {"content": [{"type": "image"}]}),
    FakeResponse(200, {"content": [{"type": "text", "text": 5}]}),
    FakeResponse(200, {"content": [{"type": "text", "text": "   "}]}),
])
def test_malformed_responses(response):
    with pytest.raises(ProviderError, match="Malformed"):
        make(FakeClient(response)).generate("hi", CHEAP_MODEL)


def test_invalid_usage_values_are_ignored():
    payload = {"content": [{"type": "text", "text": "Paris"}],
               "usage": {"input_tokens": "many", "output_tokens": -4}}
    resp = make(FakeClient(FakeResponse(200, payload))).generate("hello", CHEAP_MODEL)
    assert resp.estimated_input_tokens == 2 and resp.estimated_output_tokens == 2


def test_invalid_model_and_prompt_make_no_request():
    client = FakeClient(FakeResponse(200, ok_payload()))
    provider = make(client)
    with pytest.raises(InvalidModelError):
        provider.generate("hi", "gpt-4")
    for bad in ("", "  ", None):
        with pytest.raises(ProviderError):
            provider.generate(bad, CHEAP_MODEL)
    assert client.calls == []


def test_api_key_never_appears_in_errors_or_reprs():
    config = load_config(ENV)
    assert KEY not in repr(config)
    provider = make(FakeClient(FakeResponse(401, {"error": {"message": "invalid"}})))
    assert KEY not in repr(provider)
    with pytest.raises(ProviderError) as exc:
        provider.generate("hi", CHEAP_MODEL)
    assert KEY not in str(exc.value)


def test_mock_is_the_default():
    assert load_config({}).mode == "mock"
    assert isinstance(provider_from_env({}), MockProvider)
    assert isinstance(provider_from_env({"LLM_MODE": "mock", "LLM_API_KEY": KEY}), MockProvider)


def test_real_provider_built_from_env_makes_no_request_on_construction():
    assert isinstance(provider_from_env(ENV, client=FakeClient()), AnthropicProvider)


@pytest.mark.parametrize("env,name", [
    ({"LLM_MODE": "openai"}, "LLM_MODE"),
    ({"LLM_TIMEOUT_SECONDS": "abc"}, "LLM_TIMEOUT_SECONDS"),
    ({"LLM_TIMEOUT_SECONDS": "0"}, "LLM_TIMEOUT_SECONDS"),
    ({"LLM_MAX_OUTPUT_TOKENS": "0"}, "LLM_MAX_OUTPUT_TOKENS"),
    ({"LLM_MAX_OUTPUT_TOKENS": "1.5"}, "LLM_MAX_OUTPUT_TOKENS"),
    ({"LLM_MAX_OUTPUT_TOKENS": "999999"}, "LLM_MAX_OUTPUT_TOKENS"),
])
def test_invalid_config_values(env, name):
    with pytest.raises(ConfigError, match=name):
        load_config(env)


def test_network_is_blocked_during_tests():
    import socket
    sock = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="network access is disabled"):
            sock.connect(("127.0.0.1", 9))
    finally:
        sock.close()


# ---- smoke-test CLI ----

def run_cli(argv, env, client=None):
    out = io.StringIO()
    code = main(argv, env=env, client=client, out=out)
    return code, out.getvalue()


def test_cli_without_run_flag_makes_no_call():
    client = FakeClient(FakeResponse(200, ok_payload()))
    code, text = run_cli([], ENV, client)
    assert code == 0 and "No API call made" in text
    assert client.calls == []


def test_cli_runs_with_explicit_flag():
    client = FakeClient(FakeResponse(200, ok_payload("Paris")))
    code, text = run_cli(["--run", "--model", STRONG_MODEL], ENV, client)
    assert code == 0
    assert "answer: Paris" in text and "strong_model" in text
    assert len(client.calls) == 1
    assert KEY not in text


def test_cli_missing_key_and_mock_mode():
    client = FakeClient(FakeResponse(200, ok_payload()))
    code, text = run_cli(["--run"], {"LLM_MODE": "anthropic"}, client)
    assert code == 2 and "LLM_API_KEY" in text
    code, text = run_cli(["--run"], {"LLM_MODE": "mock"}, client)
    assert code == 2 and "mock" in text
    assert client.calls == []


def test_cli_reports_provider_failure_without_key():
    client = FakeClient(FakeResponse(401, {"error": {"message": "invalid x-api-key"}}))
    code, text = run_cli(["--run"], ENV, client)
    assert code == 2 and "Authentication failed" in text
    assert KEY not in text
