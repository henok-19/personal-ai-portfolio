import pytest

from app.core.config import settings
from app.core.exceptions import (
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaResponseError,
)


pytestmark = pytest.mark.integration


class TestApplicationRecovery:

    @pytest.mark.parametrize(
        "exception, expected_status, expected_code",
        [
            (
                OllamaConnectionError("Connection failed"),
                503,
                "OLLAMA_UNAVAILABLE"
            ),
            (
                OllamaTimeoutError("Request timed out"),
                504,
                "OLLAMA_TIMEOUT"
            ),
            (
                OllamaResponseError("Invalid response"),
                502,
                "OLLAMA_INVALID_RESPONSE"
            ),
            (
                RuntimeError("Unexpected failure"),
                500,
                "INTERNAL_SERVER_ERROR"
            ),
        ],
        ids=[
            "connection_recovery",
            "timeout_recovery",
            "invalid_response_recovery",
            "internal_error_recovery",
        ]
    )
    def test_application_recovers_after_failure(
        self,
        error_client,
        mock_ollama_chat,
        exception,
        expected_status,
        expected_code
    ):
        user_message = "What is Python?"
        expected_answer = "Python is a programming language."

        mock_ollama_chat.side_effect = [
            exception,
            expected_answer
        ]

        # Request 1: Simulate service failure
        failure_response = error_client.post(
            "/api/v1/chat",
            json={"message": user_message}
        )

        assert failure_response.status_code == expected_status

        assert (
            failure_response.json()["error_code"]
            == expected_code
        )

        # Request 2: Simulate service recovery
        recovery_response = error_client.post(
            "/api/v1/chat",
            json={"message": user_message}
        )

        assert recovery_response.status_code == 200

        assert recovery_response.json() == {
            "answer": expected_answer,
            "model": settings.ollama_model
        }

        assert mock_ollama_chat.await_count == 2

        # Verify the application remains healthy
        health_response = error_client.get("/health")

        assert health_response.status_code == 200
        assert health_response.json() == {
            "status": "healthy"
        }
