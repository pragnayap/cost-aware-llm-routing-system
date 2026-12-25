import os
from dataclasses import dataclass, field
from typing import Mapping, Optional

from models.base import ModelError

MODE_MOCK = "mock"
MODE_ANTHROPIC = "anthropic"
MODES = (MODE_MOCK, MODE_ANTHROPIC)

DEFAULT_CHEAP_MODEL = "claude-haiku-5-5"
DEFAULT_STRONG_MODEL = "claude-sonnet-5-5"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_OUTPUT_TOKENS = 300


class ConfigError(ModelError, ValueError):
    pass


@dataclass(frozen=True)
class ProviderConfig:
    mode: str = MODE_MOCK
    api_key: Optional[str] = field(default=None, repr=False)
    cheap_model: str = DEFAULT_CHEAP_MODEL
    strong_model: str = DEFAULT_STRONG_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS


def _number(env: Mapping[str, str], name: str, default, cast, low, high):
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = cast(raw.strip())
    except ValueError:
        raise ConfigError("%s must be a number, got %r" % (name, raw))
    if not low <= value <= high:
        raise ConfigError("%s must be between %s and %s" % (name, low, high))
    return value


def load_config(env: Optional[Mapping[str, str]] = None) -> ProviderConfig:
    env = os.environ if env is None else env
    mode = (env.get("LLM_MODE") or MODE_MOCK).strip().lower()
    if mode not in MODES:
        raise ConfigError("LLM_MODE must be one of %s, got %r" % (list(MODES), mode))
    api_key = (env.get("LLM_API_KEY") or "").strip() or None
    if mode != MODE_MOCK and api_key is None:
        raise ConfigError(
            "LLM_MODE=%s requires LLM_API_KEY, which is not set. "
            "Add it to your .env file (see README)." % mode
        )
    return ProviderConfig(
        mode=mode,
        api_key=api_key,
        cheap_model=(env.get("LLM_CHEAP_MODEL") or DEFAULT_CHEAP_MODEL).strip(),
        strong_model=(env.get("LLM_STRONG_MODEL") or DEFAULT_STRONG_MODEL).strip(),
        timeout_seconds=_number(env, "LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, float, 1.0, 300.0),
        max_output_tokens=_number(env, "LLM_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS, int, 1, 4096),
    )
