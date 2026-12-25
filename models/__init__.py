from models.base import (  # noqa: F401
    CHEAP_MODEL,
    MODEL_NAMES,
    STRONG_MODEL,
    InvalidModelError,
    ModelError,
    ModelResponse,
    Provider,
    ProviderError,
)
from models.anthropic_provider import AnthropicProvider  # noqa: F401
from models.config import MODE_MOCK, ConfigError, ProviderConfig, load_config  # noqa: F401
from models.mock_provider import MockProvider  # noqa: F401


def get_provider(mode: str = "mock") -> Provider:
    """Return the mock provider. Real providers are built with provider_from_env()."""
    if mode == "mock":
        return MockProvider()
    raise ValueError("Unsupported provider mode: %r (only 'mock' is available)" % (mode,))


def provider_from_env(env=None, client=None) -> Provider:
    config = load_config(env)
    if config.mode == MODE_MOCK:
        return MockProvider()
    return AnthropicProvider(config, client=client)
