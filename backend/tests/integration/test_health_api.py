import pytest


pytestmark = pytest.mark.integration


class TestHealthAPI:

    def test_health_endpoint_status_code(self, client):
        response = client.get("/health")

        assert response.status_code == 200

    def test_health_endpoint_response_body(self, client):
        response = client.get("/health")

        assert response.json() == {
            "status": "healthy"
        }

    def test_health_endpoint_content_type(self, client):
        response = client.get("/health")

        assert response.headers["content-type"].startswith(
            "application/json"
        )