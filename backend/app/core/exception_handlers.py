
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.core.exceptions import (
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaResponseError,
)


def register_exception_handlers(app: FastAPI) -> None:

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError
    ):
        errors = [
            {
                "type": error["type"],
                "loc": error["loc"],
                "msg": error["msg"]
            }
            for error in exc.errors()
        ]

        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "detail": errors,
                "error_code": "VALIDATION_ERROR"
            }
        )

    @app.exception_handler(OllamaConnectionError)
    async def ollama_connection_handler(
        request: Request,
        exc: OllamaConnectionError
    ):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "AI service is currently unavailable.",
                "error_code": "OLLAMA_UNAVAILABLE"
            }
        )

    @app.exception_handler(OllamaTimeoutError)
    async def ollama_timeout_handler(
        request: Request,
        exc: OllamaTimeoutError
    ):
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={
                "detail": "AI service took too long to respond.",
                "error_code": "OLLAMA_TIMEOUT"
            }
        )

    @app.exception_handler(OllamaResponseError)
    async def ollama_response_handler(
        request: Request,
        exc: OllamaResponseError
    ):
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "detail": "AI service returned an invalid response.",
                "error_code": "OLLAMA_INVALID_RESPONSE"
            }
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request,
        exc: Exception
    ):
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An unexpected error occurred.",
                "error_code": "INTERNAL_SERVER_ERROR"
            }
        )
