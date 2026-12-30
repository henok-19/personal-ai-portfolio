from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.ollama_service import ollama_service


@pytest.fixture
def client():
    """Provide a test client for the FastAPI application."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def error_client():
    """Provide a client for testing internal server errors."""
    with TestClient(
        app,
        raise_server_exceptions=False
    ) as test_client:
        yield test_client


@pytest.fixture
def mock_ollama_chat():
    """Replace Ollama chat with a controlled mock."""
    with patch.object(
        ollama_service,
        "chat",
        new_callable=AsyncMock
    ) as mock_chat:

        mock_chat.return_value = (
            "This is a mocked AI response."
        )

        yield mock_chat