import socket
import warnings

import pytest

with warnings.catch_warnings():
    # newer Starlette warns that its TestClient prefers httpx2; httpx still works
    warnings.filterwarnings("ignore", message=".*starlette.testclient.*")
    import fastapi.testclient  # noqa: F401


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
