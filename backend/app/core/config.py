from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):

    # Application configuration
    app_name: str ="Personal AI Portfolio API"
    app_version: str ="0.1.0"
    environment: str ="development"

    # Ollama configuration
    ollama_base_url: str ="http://127.0.0.1:11434"
    ollama_model: str="qwen3:4b"
    ollama_timeout: float = 120.0

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()