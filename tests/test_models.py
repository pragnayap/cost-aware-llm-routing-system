import dataclasses

import pytest

from models import (
    CHEAP_MODEL,
    MODEL_NAMES,
    STRONG_MODEL,
    InvalidModelError,
    MockProvider,
    ModelResponse,
    Provider,
    ProviderError,
    get_provider,
)
from models.pricing import (
    MODEL_SPECS,
    calculate_cost,
    calculate_latency_ms,
    estimate_tokens,
)

PROMPT = "What is the capital of France?"
FIELDS = [
    "answer",
    "model_name",
    "estimated_input_tokens",
    "estimated_output_tokens",
    "latency_ms",
    "estimated_cost",
]


@pytest.fixture
def provider():
    return MockProvider()


def test_provider_is_abstraction(provider):
    assert isinstance(provider, Provider)
    assert isinstance(get_provider("mock"), Provider)


def test_cheap_and_strong_models(provider):
    cheap = provider.generate(PROMPT, CHEAP_MODEL)
    strong = provider.generate(PROMPT, STRONG_MODEL)
    assert cheap.model_name == CHEAP_MODEL
    assert strong.model_name == STRONG_MODEL
    assert cheap.answer != strong.answer
    assert strong.estimated_cost > cheap.estimated_cost
    assert strong.latency_ms > cheap.latency_ms


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_response_fields(provider, model):
    resp = provider.generate(PROMPT, model)
    assert isinstance(resp, ModelResponse)
    assert [f.name for f in dataclasses.fields(resp)] == FIELDS
    assert isinstance(resp.answer, str) and resp.answer
    assert isinstance(resp.estimated_input_tokens, int)
    assert isinstance(resp.estimated_output_tokens, int)
    assert resp.latency_ms > 0
    assert resp.estimated_cost > 0


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_deterministic(model):
    a = MockProvider().generate(PROMPT, model)
    b = MockProvider().generate(PROMPT, model)
    c = MockProvider().generate(PROMPT, model)
    assert a == b == c


def test_different_prompts_differ(provider):
    a = provider.generate("question one", CHEAP_MODEL)
    b = provider.generate("question two", CHEAP_MODEL)
    assert a.answer != b.answer


def test_token_estimates(provider):
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("x" * 400) == 100
    resp = provider.generate("x" * 400, CHEAP_MODEL)
    assert resp.estimated_input_tokens == 100
    assert resp.estimated_output_tokens == estimate_tokens(resp.answer)


def test_latency_calculation(provider):
    spec = MODEL_SPECS[CHEAP_MODEL]
    assert calculate_latency_ms(spec, 0) == spec.base_latency_ms
    assert calculate_latency_ms(spec, 10) == spec.base_latency_ms + 10 * spec.ms_per_output_token
    resp = provider.generate(PROMPT, CHEAP_MODEL)
    assert resp.latency_ms == calculate_latency_ms(spec, resp.estimated_output_tokens)


def test_cost_calculation(provider):
    spec = MODEL_SPECS[STRONG_MODEL]
    # 1000 input + 1000 output tokens = one input unit + one output unit
    assert calculate_cost(spec, 1000, 1000) == pytest.approx(
        spec.input_cost_per_1k + spec.output_cost_per_1k
    )
    assert calculate_cost(spec, 0, 0) == 0
    resp = provider.generate(PROMPT, STRONG_MODEL)
    assert resp.estimated_cost == calculate_cost(
        spec, resp.estimated_input_tokens, resp.estimated_output_tokens
    )


@pytest.mark.parametrize("bad", ["gpt-4", "", "CHEAP_MODEL", None])
def test_invalid_model_names(provider, bad):
    with pytest.raises(InvalidModelError):
        provider.generate(PROMPT, bad)


@pytest.mark.parametrize("bad_prompt", ["", "   ", None])
def test_provider_error_on_bad_prompt(provider, bad_prompt):
    with pytest.raises(ProviderError):
        provider.generate(bad_prompt, CHEAP_MODEL)


def test_provider_error_simulated_failure():
    p = MockProvider(failing_models=[STRONG_MODEL])
    with pytest.raises(ProviderError):
        p.generate(PROMPT, STRONG_MODEL)
    assert p.generate(PROMPT, CHEAP_MODEL).model_name == CHEAP_MODEL


def test_unsupported_provider_mode():
    with pytest.raises(ValueError):
        get_provider("openai")
