
import httpx

from app.core.config import settings
from app.core.exceptions import (
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaResponseError,
)


class OllamaService:

    def __init__(self):
        self.base_url = settings.ollama_base_url
        self.model = settings.ollama_model
        self.timeout = settings.ollama_timeout

    async def chat(self, message: str) -> str:

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": message
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 128,
                "num_ctx": 4096
            }
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload
                )

                response.raise_for_status()

        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                "Ollama request timed out."
            ) from exc

        except httpx.RequestError as exc:
            raise OllamaConnectionError(
                "Unable to communicate with Ollama."
            ) from exc

        except httpx.HTTPStatusError as exc:
            raise OllamaResponseError(
                "Ollama returned an unsuccessful response."
            ) from exc

        try:
            data = response.json()
            answer = data["message"]["content"]

            if not isinstance(answer, str) or not answer.strip():
                raise OllamaResponseError(
                    "Ollama returned an empty or invalid answer."
                )

            return answer.strip()

        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaResponseError(
                "Ollama returned an invalid response format."
            ) from exc


ollama_service = OllamaService()
