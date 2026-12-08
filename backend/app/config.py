from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    GEMINI_API_KEY: str = ""
    LLM_MODEL: str = "gemini-3.5-flash-lite"
    LLM_FALLBACK_MODEL: str = "gemini-3.5-flash"
    EMBED_MODEL: str = "gemini-embedding-001"
    EMBED_DIM: int = 768
    TAVILY_API_KEY: str = ""

    DATA_DIR: Path = BACKEND_DIR.parent / "data"

    CHUNK_SIZE: int = 900
    CHUNK_OVERLAP: int = 150
    TOP_K: int = 4
    MAX_PARALLEL: int = 4
    # Simultaneous Gemini calls. Keep low on the free tier (per-minute limits).
    MAX_CONCURRENT_LLM: int = 3


settings = Settings()
