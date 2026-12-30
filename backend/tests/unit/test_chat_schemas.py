import json

import pytest
from pydantic import ValidationError

from app.schemas.chat import ChatRequest, ChatResponse


pytestmark = pytest.mark.unit


class TestChatRequest:

    def test_valid_message(self):
        request = ChatRequest(message="What is Python?")

        assert request.message == "What is Python?"

    @pytest.mark.parametrize(
        "payload, expected_error",
        [
            ({"message": ""}, "string_too_short"),
            ({"message": "   "}, "string_too_short"),
            ({}, "missing"),
            ({"message": 12345}, "string_type"),
            ({"message": None}, "string_type"),
            ({"message": "a" * 2001}, "string_too_long"),
            (
                {"message": "Hello", "model": "qwen3:4b"},
                "extra_forbidden"
            ),
        ]
    )
    def test_invalid_message(self, payload, expected_error):
        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(**payload)

        errors = exc_info.value.errors()

        assert any(
            error["type"] == expected_error
            for error in errors
        )

    def test_maximum_message_length(self):
        request = ChatRequest(message="a" * 2000)

        assert len(request.message) == 2000

    def test_minimum_message_length(self):
        request = ChatRequest(message="a")

        assert len(request.message) == 1

    def test_message_whitespace_is_trimmed(self):
        request = ChatRequest(message="  Hello  ")

        assert request.message == "Hello"

class TestChatResponse:

    def test_valid_response(self):
        response = ChatResponse(
            answer="Python is a programming language.",
            model="qwen2.5:3b"
        )

        assert response.answer == "Python is a programming language."
        assert response.model == "qwen2.5:3b"

    @pytest.mark.parametrize(
        "payload, expected_field, expected_error",
        [
            (
                {"model": "qwen2.5:3b"},
                "answer",
                "missing"
            ),
            (
                {"answer": "Hello"},
                "model",
                "missing"
            ),
            (
                {"answer": 12345, "model": "qwen2.5:3b"},
                "answer",
                "string_type"
            ),
            (
                {"answer": "Hello", "model": 12345},
                "model",
                "string_type"
            ),
            (
                {"answer": None, "model": "qwen2.5:3b"},
                "answer",
                "string_type"
            ),
            (
                {"answer": "Hello", "model": None},
                "model",
                "string_type"
            ),
        ]
    )
    def test_invalid_response(
        self,
        payload,
        expected_field,
        expected_error
    ):
        with pytest.raises(ValidationError) as exc_info:
            ChatResponse(**payload)

        errors = exc_info.value.errors()

        assert any(
            error["type"] == expected_error
            and error["loc"] == (expected_field,)
            for error in errors
        )

    def test_dictionary_serialization(self):
        response = ChatResponse(
            answer="Hello",
            model="qwen2.5:3b"
        )

        assert response.model_dump() == {
            "answer": "Hello",
            "model": "qwen2.5:3b"
        }

    def test_json_serialization(self):
        response = ChatResponse(
            answer="Hello",
            model="qwen2.5:3b"
        )

        serialized = response.model_dump_json()

        assert json.loads(serialized) == {
            "answer": "Hello",
            "model": "qwen2.5:3b"
        }