import pytest

from app.core.exceptions import (
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaResponseError,
)


pytestmark = pytest.mark.integration


class TestExceptionHandlers:

    @pytest.mark.parametrize(
        "exception, expected_status, expected_code, expected_detail",
        [
            (
                OllamaConnectionError("Internal connection failure"),
                503,
                "OLLAMA_UNAVAILABLE",
                "AI service is currently unavailable."
            ),
            (
                OllamaTimeoutError("Internal timeout failure"),
                504,
                "OLLAMA_TIMEOUT",
                "AI service took too long to respond."
            ),
            (
                OllamaResponseError("Internal response failure"),
                502,
                "OLLAMA_INVALID_RESPONSE",
                "AI service returned an invalid response."
            ),
            (
                RuntimeError("Unexpected internal application failure"),
                500,
                "INTERNAL_SERVER_ERROR",
                "An unexpected error occurred."
            ),
        ],
        ids=[
            "ollama_unavailable",
            "ollama_timeout",
            "ollama_invalid_response",
            "unexpected_internal_error",
        ]
    )
    def test_exception_handling(
        self,
        error_client,
        mock_ollama_chat,
        exception,
        expected_status,
        expected_code,
        expected_detail
    ):
        mock_ollama_chat.side_effect = exception

        response = error_client.post(
            "/api/v1/chat",
            json={"message": "What is Python?"}
        )

        assert response.status_code == expected_status

        assert response.json() == {
            "detail": expected_detail,
            "error_code": expected_code
        }

        assert response.headers["content-type"].startswith(
            "application/json"
        )

        assert str(exception) not in response.text

        mock_ollama_chat.assert_awaited_once_with(
            "What is Python?"
        )