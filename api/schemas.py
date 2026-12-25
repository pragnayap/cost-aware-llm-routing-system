from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

MAX_QUESTION_CHARS = 2000
MAX_ANSWER_CHARS = 20000


class RouteRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    routing_method: Optional[str] = None


class RouteResponse(BaseModel):
    question: str
    routing_method: str
    selected_model: str
    answer: str
    estimated_cost: float
    estimated_latency_ms: float
    estimated_input_tokens: int
    estimated_output_tokens: int
    provider_mode: str


class ScoreRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    answer: str = Field(..., max_length=MAX_ANSWER_CHARS)
    expected_answer: Optional[str] = Field(None, max_length=MAX_ANSWER_CHARS)
    required_information: Optional[List[str]] = None


class ScoreResponse(BaseModel):
    correctness: float
    relevance: float
    completeness: float
    overall: float
    details: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    provider_mode: str
    ready: bool
    detail: str
    routing_methods: List[str]
    default_routing_method: str
