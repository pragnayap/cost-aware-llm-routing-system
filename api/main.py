import os
from typing import Mapping, Optional

from fastapi import FastAPI, HTTPException

from api.schemas import (
    HealthResponse,
    RouteRequest,
    RouteResponse,
    ScoreRequest,
    ScoreResponse,
)
from evaluation.dataset import load_validated_dataset
from evaluation.router_comparison import make_split
from evaluation.runner import METHODS, build_method_routers
from evaluation.scoring import score_answer
from models.anthropic_provider import AnthropicProvider
from models.base import ModelError, Provider, ProviderError
from models.config import MODE_MOCK, MODES, load_config
from models.simulated import provider_from_dataset

DEFAULT_ROUTING_METHOD = "logistic_regression"


def _provider_mode(env: Mapping[str, str]) -> str:
    mode = (env.get("LLM_MODE") or MODE_MOCK).strip().lower()
    return mode if mode in MODES else "invalid"


def create_app(env: Optional[Mapping[str, str]] = None, provider: Optional[Provider] = None,
               client=None) -> FastAPI:
    env = os.environ if env is None else env
    app = FastAPI(title="Cost-Aware LLM Routing", version="0.1.0")
    rows = load_validated_dataset()
    by_question = {r["question"]: r for r in rows}

    state = {"provider": provider, "routers": None, "error": None,
             "mode": _provider_mode(env)}
    try:
        config = load_config(env)
        if state["provider"] is None:
            state["provider"] = (
                provider_from_dataset(rows) if config.mode == MODE_MOCK
                else AnthropicProvider(config, client=client)
            )
        state["routers"] = build_method_routers(make_split(rows)[0])
    except ModelError as exc:
        state["error"] = str(exc)
    app.state.routing = state

    def require_ready() -> None:
        if state["error"] or state["provider"] is None or state["routers"] is None:
            raise HTTPException(503, "Service not ready: %s" % (state["error"] or "not configured"))

    @app.get("/health", response_model=HealthResponse)
    def health():
        ready = not state["error"]
        return HealthResponse(
            status="ok" if ready else "degraded",
            provider_mode=state["mode"],
            ready=ready,
            detail=state["error"] or "ready",
            routing_methods=list(METHODS),
            default_routing_method=DEFAULT_ROUTING_METHOD,
        )

    @app.post("/route", response_model=RouteResponse)
    def route(req: RouteRequest):
        require_ready()
        method = req.routing_method or DEFAULT_ROUTING_METHOD
        if method not in METHODS:
            raise HTTPException(422, "Unknown routing_method %r; valid methods: %s" % (method, METHODS))
        question = req.question.strip()
        try:
            model = state["routers"][method].route_question(question)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        try:
            resp = state["provider"].generate(question, model)
        except ProviderError as exc:
            raise HTTPException(502, "Provider error: %s" % exc)
        return RouteResponse(
            question=question,
            routing_method=method,
            selected_model=resp.model_name,
            answer=resp.answer,
            estimated_cost=resp.estimated_cost,
            estimated_latency_ms=resp.latency_ms,
            estimated_input_tokens=resp.estimated_input_tokens,
            estimated_output_tokens=resp.estimated_output_tokens,
            provider_mode=state["mode"],
        )

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest):
        expected, required = req.expected_answer, req.required_information
        if expected is None and required is None:
            row = by_question.get(req.question.strip())
            if row is None:
                raise HTTPException(
                    422, "Provide expected_answer (and optionally required_information), "
                         "or use a question from the fixed evaluation dataset.")
            expected, required = row["expected_answer"], row["required_information"]
        elif expected is None:
            raise HTTPException(422, "required_information needs an expected_answer too")
        elif required is None:
            required = [expected]
        try:
            result = score_answer(req.question.strip(), expected, required, req.answer)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc))
        return ScoreResponse(correctness=result.correctness, relevance=result.relevance,
                             completeness=result.completeness, overall=result.overall,
                             details=result.details)

    return app


def _load_env_file() -> None:
    from dotenv import load_dotenv
    load_dotenv()


_load_env_file()
app = create_app()
