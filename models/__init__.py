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
from models.mock_provider import MockProvider  # noqa: F401


def get_provider(mode: str = "mock") -> Provider:
    """Return the provider for a mode. Only 'mock' exists for now."""
    if mode == "mock":
        return MockProvider()
    raise ValueError("Unsupported provider mode: %r (only 'mock' is available)" % (mode,))
