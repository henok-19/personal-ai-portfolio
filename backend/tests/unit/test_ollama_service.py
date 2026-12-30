import asyncio
from unittest.mock import AsyncMock, patch
import httpx
import pytest
from app.services.ollama_service import ollama_service
from app.core.config import settings
from app.core.exceptions import (
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaResponseError,
)

pytestmark = pytest.mark.unit


class TestOllamaService:

    def test_successful_chat_response(self):
        expected_answer = "Python is a programming language."

        mock_response = httpx.Response(
            status_code=200,
            json={
                "message": {
                    "role": "assistant",
                    "content": expected_answer
                },
                "done": True,
                "done_reason": "stop"
            },
            request=httpx.Request(
                "POST",
                "http://127.0.0.1:11434/api/chat"
            )
        )

        with patch(
            "httpx.AsyncClient.post",
            new_callable=AsyncMock
        ) as mock_post:

            mock_post.return_value = mock_response

            answer = asyncio.run(
                ollama_service.chat("What is Python?")
            )

            assert answer == expected_answer

            mock_post.assert_awaited_once()

    def test_chat_request_construction(self):
        user_message = "What is Python?"

        mock_response = httpx.Response(
            status_code=200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Python is a programming language."
                },
                "done": True,
                "done_reason": "stop"
            },
            request=httpx.Request(
                "POST",
                f"{settings.ollama_base_url}/api/chat"
            )
        )

        with patch(
            "httpx.AsyncClient.post",
            new_callable=AsyncMock
        ) as mock_post:

            mock_post.return_value = mock_response

            asyncio.run(
                ollama_service.chat(user_message)
            )

            mock_post.assert_awaited_once()

            args, kwargs = mock_post.await_args

            url = args[0] if args else kwargs["url"]
            payload = kwargs["json"]

            assert url == (
                f"{settings.ollama_base_url}/api/chat"
            )

            assert payload["model"] == settings.ollama_model

            assert payload["stream"] is False

            assert payload["messages"][-1] == {
                "role": "user",
                "content": user_message
            }

    def test_connection_error(self):
        with patch(
            "httpx.AsyncClient.post",
            new_callable=AsyncMock
        ) as mock_post:

            mock_post.side_effect = httpx.ConnectError(
                "Connection refused"
            )

            with pytest.raises(OllamaConnectionError):
                asyncio.run(
                    ollama_service.chat("What is Python?")
                )

            mock_post.assert_awaited_once()

    def test_timeout_error(self):
        with patch(
            "httpx.AsyncClient.post",
            new_callable=AsyncMock
        ) as mock_post:

            mock_post.side_effect = httpx.ReadTimeout(
                "Request timed out"
            )

            with pytest.raises(OllamaTimeoutError):
                asyncio.run(
                    ollama_service.chat("What is Python?")
                )

            mock_post.assert_awaited_once()

    def test_upstream_http_error(self):
        mock_response = httpx.Response(
            status_code=500,
            json={"error": "Internal server error"},
            request=httpx.Request(
                "POST",
                f"{settings.ollama_base_url}/api/chat"
            )
        )

        with patch(
            "httpx.AsyncClient.post",
            new_callable=AsyncMock
        ) as mock_post:

            mock_post.return_value = mock_response

            with pytest.raises(OllamaResponseError):
                asyncio.run(
                    ollama_service.chat("What is Python?")
                )

            mock_post.assert_awaited_once()

    def test_malformed_json_response(self):
        mock_response = httpx.Response(
            status_code=200,
            content="This is not valid JSON",
            headers={"Content-Type": "application/json"},
            request=httpx.Request(
                "POST",
                f"{settings.ollama_base_url}/api/chat"
            )
        )

        with patch(
            "httpx.AsyncClient.post",
            new_callable=AsyncMock
        ) as mock_post:

            mock_post.return_value = mock_response

            with pytest.raises(OllamaResponseError):
                asyncio.run(
                    ollama_service.chat("What is Python?")
                )

            mock_post.assert_awaited_once()

    @pytest.mark.parametrize(
        "payload",
        [
            {"done": True},
            {"message": {}},
            {"message": {"content": ""}},
            {"message": {"content": "   "}},
            {"message": {"content": 12345}},
        ],
        ids=[
            "missing_message",
            "missing_content",
            "empty_content",
            "whitespace_content",
            "invalid_content_type",
        ]
    )
    def test_invalid_response_payload(self, payload):
        mock_response = httpx.Response(
            status_code=200,
            json=payload,
            request=httpx.Request(
                "POST",
                f"{settings.ollama_base_url}/api/chat"
            )
        )

        with patch(
            "httpx.AsyncClient.post",
            new_callable=AsyncMock
        ) as mock_post:

            mock_post.return_value = mock_response

            with pytest.raises(OllamaResponseError):
                asyncio.run(
                    ollama_service.chat("What is Python?")
                )

            mock_post.assert_awaited_once()