import pytest
from fastapi.testclient import TestClient

from api.main import DEFAULT_ROUTING_METHOD, create_app
from evaluation.dataset import load_validated_dataset
from evaluation.runner import METHODS
from models import CHEAP_MODEL, STRONG_MODEL, ModelResponse, Provider, ProviderError
from models.anthropic_provider import AnthropicProvider

KEY = "sk-test-SECRET-123"
ROWS = load_validated_dataset()
HARD = next(r for r in ROWS if r["difficulty"] == "hard")
EASY = ROWS[0]


class FailingProvider(Provider):
    def generate(self, prompt, model_name):
        raise ProviderError("upstream unavailable")


class FixedProvider(Provider):
    def __init__(self):
        self.calls = []

    def generate(self, prompt, model_name):
        self.calls.append((prompt, model_name))
        return ModelResponse("canned", model_name, 7, 2, 12.5, 0.003)


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(env={}))


def test_health_mock_default(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["ready"] is True
    assert body["provider_mode"] == "mock"
    assert body["routing_methods"] == METHODS
    assert body["default_routing_method"] == DEFAULT_ROUTING_METHOD


def test_route_valid_request_default_method(client):
    r = client.post("/route", json={"question": EASY["question"]})
    assert r.status_code == 200
    body = r.json()
    assert body["routing_method"] == DEFAULT_ROUTING_METHOD
    assert body["selected_model"] in (CHEAP_MODEL, STRONG_MODEL)
    assert body["answer"] and body["provider_mode"] == "mock"
    assert body["estimated_cost"] > 0 and body["estimated_latency_ms"] > 0
    assert body["estimated_input_tokens"] > 0 and body["estimated_output_tokens"] > 0
    assert body["question"] == EASY["question"]


@pytest.mark.parametrize("method,model", [("cheap_only", CHEAP_MODEL), ("strong_only", STRONG_MODEL)])
def test_route_fixed_methods(client, method, model):
    body = client.post("/route", json={"question": HARD["question"], "routing_method": method}).json()
    assert body["selected_model"] == model and body["routing_method"] == method


@pytest.mark.parametrize("method", METHODS)
def test_route_every_method(client, method):
    r = client.post("/route", json={"question": HARD["question"], "routing_method": method})
    assert r.status_code == 200 and r.json()["routing_method"] == method


def test_route_matches_existing_router_and_provider(client):
    from evaluation.router_comparison import make_split
    from evaluation.runner import build_method_routers
    from models.simulated import provider_from_dataset
    routers = build_method_routers(make_split(ROWS)[0])
    for row in ROWS[::9]:
        expected_model = routers["rule_based"].route_question(row["question"])
        expected = provider_from_dataset(ROWS).generate(row["question"], expected_model)
        body = client.post("/route", json={"question": row["question"], "routing_method": "rule_based"}).json()
        assert body["selected_model"] == expected_model
        assert body["answer"] == expected.answer
        assert body["estimated_cost"] == expected.estimated_cost
        assert body["estimated_latency_ms"] == expected.latency_ms


def test_route_is_deterministic(client):
    payload = {"question": "Why is the sky blue?", "routing_method": "rule_based"}
    assert client.post("/route", json=payload).json() == client.post("/route", json=payload).json()


def test_route_unknown_question_gets_placeholder_answer(client):
    r = client.post("/route", json={"question": "  A brand new question?  "})
    assert r.status_code == 200 and r.json()["question"] == "A brand new question?"


@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "   "},
    {"question": "\n\t"},
    {},
    {"question": None},
    {"question": 42},
    {"question": ["a"]},
    {"question": "x" * 2001},
])
def test_route_invalid_questions_rejected(client, payload):
    r = client.post("/route", json=payload)
    assert r.status_code == 422
    assert "detail" in r.json()


def test_route_whitespace_error_message_is_clear(client):
    detail = client.post("/route", json={"question": "   "}).json()["detail"]
    assert "empty" in str(detail).lower()


def test_route_unknown_method(client):
    r = client.post("/route", json={"question": "Hi?", "routing_method": "magic"})
    assert r.status_code == 422
    assert "magic" in r.json()["detail"] and "rule_based" in r.json()["detail"]


def test_route_not_json_and_wrong_verb(client):
    assert client.post("/route", content="not json").status_code == 422
    assert client.get("/route").status_code == 405


def test_provider_error_becomes_502_without_fallback():
    app = create_app(env={}, provider=FailingProvider())
    r = TestClient(app).post("/route", json={"question": "Hi?", "routing_method": "strong_only"})
    assert r.status_code == 502
    assert "upstream unavailable" in r.json()["detail"]


def test_injected_provider_is_called_once_with_selected_model():
    provider = FixedProvider()
    c = TestClient(create_app(env={}, provider=provider))
    body = c.post("/route", json={"question": "Hi?", "routing_method": "cheap_only"}).json()
    assert provider.calls == [("Hi?", CHEAP_MODEL)]
    assert body["answer"] == "canned" and body["estimated_cost"] == 0.003 and body["estimated_latency_ms"] == 12.5


# ---- /score ----

def test_score_with_explicit_expected_answer(client):
    r = client.post("/score", json={"question": "What is the capital of France?",
                                    "answer": "The capital is Paris.", "expected_answer": "Paris"})
    assert r.status_code == 200
    body = r.json()
    assert body["correctness"] == 1.0 and body["overall"] == 1.0
    for k in ("correctness", "relevance", "completeness", "overall"):
        assert 0.0 <= body[k] <= 1.0
    assert "weights" in body["details"]


def test_score_matches_scoring_function(client):
    from evaluation.scoring import score_answer
    row = ROWS[18]
    answer = "Lists are mutable but tuples are immutable."
    body = client.post("/score", json={"question": row["question"], "answer": answer,
                                       "expected_answer": row["expected_answer"],
                                       "required_information": row["required_information"]}).json()
    expected = score_answer(row["question"], row["expected_answer"], row["required_information"], answer)
    assert (body["correctness"], body["relevance"], body["completeness"], body["overall"]) == (
        expected.correctness, expected.relevance, expected.completeness, expected.overall)


def test_score_uses_dataset_fields_for_dataset_questions(client):
    row = ROWS[3]
    body = client.post("/score", json={"question": row["question"], "answer": row["expected_answer"]}).json()
    assert body["correctness"] == 1.0


def test_score_incorrect_and_empty_answers(client):
    payload = {"question": "What is the capital of France?", "expected_answer": "Paris"}
    assert client.post("/score", json=dict(payload, answer="Lyon")).json()["correctness"] == 0.0
    empty = client.post("/score", json=dict(payload, answer=""))
    assert empty.status_code == 200 and empty.json()["overall"] == 0.0


@pytest.mark.parametrize("payload", [
    {"question": "Some new question?", "answer": "x"},
    {"question": "Q?", "answer": "x", "required_information": ["a"]},
    {"question": "Q?", "answer": "x", "expected_answer": "   "},
    {"question": "Q?", "answer": "x", "expected_answer": "y", "required_information": []},
    {"question": "   ", "answer": "x", "expected_answer": "y"},
    {"question": "Q?", "expected_answer": "y"},
    {"question": "Q?", "answer": None, "expected_answer": "y"},
    {"question": "Q?", "answer": 5, "expected_answer": "y"},
    {"question": "Q?", "answer": "x", "expected_answer": "y", "required_information": "z"},
    {"question": "Q?", "answer": "x", "expected_answer": "y", "required_information": [""]},
])
def test_score_invalid_input_rejected(client, payload):
    assert client.post("/score", json=payload).status_code == 422


# ---- configuration and secrets ----

def test_missing_api_key_is_reported_not_fatal():
    c = TestClient(create_app(env={"LLM_MODE": "anthropic"}))
    health = c.get("/health").json()
    assert health["ready"] is False and health["status"] == "degraded"
    assert health["provider_mode"] == "anthropic" and "LLM_API_KEY" in health["detail"]
    r = c.post("/route", json={"question": "Hi?"})
    assert r.status_code == 503 and "LLM_API_KEY" in r.json()["detail"]
    assert c.post("/score", json={"question": "Q?", "answer": "x", "expected_answer": "x"}).status_code == 200


@pytest.mark.parametrize("env,fragment", [
    ({"LLM_MODE": "openai"}, "LLM_MODE"),
    ({"LLM_TIMEOUT_SECONDS": "abc"}, "LLM_TIMEOUT_SECONDS"),
])
def test_invalid_configuration_is_reported(env, fragment):
    c = TestClient(create_app(env=env))
    health = c.get("/health").json()
    assert health["ready"] is False and fragment in health["detail"]
    assert c.post("/route", json={"question": "Hi?"}).status_code == 503
    if "LLM_MODE" in env:
        assert health["provider_mode"] == "invalid"


def test_health_and_responses_never_contain_the_key():
    class Recorder:
        def post(self, url, headers=None, json=None, timeout=None):
            raise AssertionError("must not be called in this test")

    env = {"LLM_MODE": "anthropic", "LLM_API_KEY": KEY}
    app = create_app(env=env, client=Recorder())
    c = TestClient(app)
    health = c.get("/health")
    assert health.json()["ready"] is True and health.json()["provider_mode"] == "anthropic"
    assert KEY not in health.text and KEY not in repr(app.state.routing)
    assert isinstance(app.state.routing["provider"], AnthropicProvider)
    bad = TestClient(create_app(env={"LLM_MODE": "anthropic"}))
    assert KEY not in bad.get("/health").text


def test_real_provider_http_errors_surface_as_502_without_key():
    class Unauthorized:
        def post(self, url, headers=None, json=None, timeout=None):
            class R:
                status_code = 401

                @staticmethod
                def json():
                    return {"error": {"message": "invalid x-api-key"}}
            return R()

    app = create_app(env={"LLM_MODE": "anthropic", "LLM_API_KEY": KEY}, client=Unauthorized())
    r = TestClient(app).post("/route", json={"question": "Hi?", "routing_method": "cheap_only"})
    assert r.status_code == 502 and "Authentication failed" in r.json()["detail"]
    assert KEY not in r.text


def test_mock_mode_makes_no_network_calls(client):
    import socket
    app = client.app
    assert not isinstance(app.state.routing["provider"], AnthropicProvider)
    for method in METHODS:
        assert client.post("/route", json={"question": "Hi there?", "routing_method": method}).status_code == 200
    sock = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="network access is disabled"):
            sock.connect(("127.0.0.1", 9))
    finally:
        sock.close()


def test_default_app_object_is_mock_when_environment_is_empty():
    import api.main
    assert api.main.app.state.routing["mode"] in ("mock", "anthropic", "invalid")
    assert api.main.create_app(env={}).state.routing["mode"] == "mock"
