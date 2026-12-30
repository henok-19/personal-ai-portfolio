import pytest


pytestmark = pytest.mark.integration


class TestRouting:

    @pytest.mark.parametrize(
        "method, path",
        [
            ("GET", "/nonexistent"),
            ("POST", "/api/v2/chat"),
            ("POST", "/api/chat"),
        ],
        ids=[
            "nonexistent_endpoint",
            "unsupported_api_version",
            "missing_api_version",
        ]
    )
    def test_unknown_routes(
        self,
        client,
        mock_ollama_chat,
        method,
        path
    ):
        response = client.request(
            method,
            path
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Not Found"

        mock_ollama_chat.assert_not_called()

    @pytest.mark.parametrize(
        "method, path",
        [
            ("GET", "/api/v1/chat"),
            ("PUT", "/api/v1/chat"),
            ("DELETE", "/api/v1/chat"),
            ("POST", "/health"),
        ],
        ids=[
            "get_chat",
            "put_chat",
            "delete_chat",
            "post_health",
        ]
    )
    def test_unsupported_http_methods(
        self,
        client,
        mock_ollama_chat,
        method,
        path
    ):
        response = client.request(
            method,
            path
        )

        assert response.status_code == 405

        assert (
            response.json()["detail"]
            == "Method Not Allowed"
        )

        mock_ollama_chat.assert_not_called()

    def test_allowed_http_method_header(
        self,
        client,
        mock_ollama_chat
    ):
        response = client.get("/api/v1/chat")

        assert response.status_code == 405

        allowed_methods = {
            method.strip()
            for method in response.headers["allow"].split(",")
        }

        assert "POST" in allowed_methods
        assert "GET" not in allowed_methods

        mock_ollama_chat.assert_not_called()