
class AppError(Exception):
    """Base exception for application-specific errors."""
    pass


class OllamaError(AppError):
    """Base exception for Ollama-related errors."""
    pass


class OllamaConnectionError(OllamaError):
    """Raised when Ollama cannot be reached."""
    pass


class OllamaTimeoutError(OllamaError):
    """Raised when Ollama exceeds the configured timeout."""
    pass


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an unsuccessful or invalid response."""
    pass
