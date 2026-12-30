import pytest

from app.core.config import settings


pytestmark = pytest.mark.integration


class TestChatAPI:

    def test_successful_chat_status(
        self, client, mock_ollama_chat
    ):
        mock_ollama_chat.return_value = "Hello!"

        response = client.post(
            "/api/v1/chat",
            json={"message": "Hello"}
        )

        assert response.status_code == 200

    def test_successful_chat_response_body(
        self, client, mock_ollama_chat
    ):
        expected_answer = "Python is a programming language."

        mock_ollama_chat.return_value = expected_answer

        response = client.post(
            "/api/v1/chat",
            json={"message": "What is Python?"}
        )

        assert response.status_code == 200

        assert response.json() == {
            "answer": expected_answer,
            "model": settings.ollama_model
        }

    def test_chat_response_content_type(
        self, client, mock_ollama_chat
    ):
        mock_ollama_chat.return_value = "Hello!"

        response = client.post(
            "/api/v1/chat",
            json={"message": "Hello"}
        )

        assert response.status_code == 200

        assert response.headers["content-type"].startswith(
            "application/json"
        )

    def test_chat_service_invocation(
        self, client, mock_ollama_chat
    ):
        user_message = "What is Python?"

        mock_ollama_chat.return_value = "Python is a language."

        response = client.post(
            "/api/v1/chat",
            json={"message": user_message}
        )

        assert response.status_code == 200

        mock_ollama_chat.assert_awaited_once_with(
            user_message
        )

    def test_chat_message_whitespace_normalization(
        self, client, mock_ollama_chat
    ):
        mock_ollama_chat.return_value = "Hello!"

        response = client.post(
            "/api/v1/chat",
            json={"message": "   Hello   "}
        )

        assert response.status_code == 200

        mock_ollama_chat.assert_awaited_once_with(
            "Hello"
        )

    @pytest.mark.parametrize(
        "payload, expected_field, expected_error",
        [
            (
                {"message": ""},
                "message",
                "string_too_short"
            ),
            (
                {"message": "   "},
                "message",
                "string_too_short"
            ),
            (
                {},
                "message",
                "missing"
            ),
            (
                {"message": 12345},
                "message",
                "string_type"
            ),
            (
                {"message": None},
                "message",
                "string_type"
            ),
            (
                {"message": "a" * 2001},
                "message",
                "string_too_long"
            ),
            (
                {"message": "Hello", "model": "qwen3:4b"},
                "model",
                "extra_forbidden"
            ),
        ],
        ids=[
            "empty_message",
            "whitespace_message",
            "missing_message",
            "numeric_message",
            "null_message",
            "oversized_message",
            "extra_field",
        ]
    )
    def test_invalid_chat_request(
        self,
        client,
        mock_ollama_chat,
        payload,
        expected_field,
        expected_error
    ):
        response = client.post(
            "/api/v1/chat",
            json=payload
        )

        assert response.status_code == 422

        body = response.json()

        assert body["error_code"] == "VALIDATION_ERROR"

        assert any(
            error["type"] == expected_error
            and error["loc"] == ["body", expected_field]
            for error in body["detail"]
        )

        mock_ollama_chat.assert_not_called()

    def test_validation_error_does_not_expose_input(
        self, client, mock_ollama_chat
    ):
        sensitive_value = "PRIVATE_TEST_VALUE_12345"

        response = client.post(
            "/api/v1/chat",
            json={
                "message": {
                    "private_data": sensitive_value
                }
            }
        )

        assert response.status_code == 422

        body = response.json()

        assert body["error_code"] == "VALIDATION_ERROR"

        assert sensitive_value not in response.text

        for error in body["detail"]:
            assert "input" not in error

        mock_ollama_chat.assert_not_called()