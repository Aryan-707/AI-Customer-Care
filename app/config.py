from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings

# Load .env into the environment, so Gemini clients also find GOOGLE_API_KEY.
load_dotenv()

# Models that are paid-only on the Gemini Developer API and must not be used under the zero-cost policy.
PAID_ONLY_GEMINI_MODELS = frozenset(
    {
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-4-argon",
        "gemini-3.1-pro-preview",
        "gemini-2.5-pro",
        "gemini-2.5-pro-preview",
        "gemini-pro",
    }
)


class Settings(BaseSettings):
    google_client_id: str = ""
    google_client_secret: str = ""
    google_refresh_token: str = ""
    database_url: str = ""
    google_api_key: str = ""
    classifier_model: str = "google:gemini-3.1-flash-lite"
    agent_model: str = "google:gemini-3.8-flash"
    embedding_model: str = "google:gemini-embedding-001"
    embedding_dimensions: int = 768
    poll_interval_seconds: int = 60
    dashboard_username: str = "admin"
    dashboard_password: str = ""

    @field_validator("classifier_model", "agent_model", "embedding_model")
    @classmethod
    def enforce_free_google_model(cls, value: str) -> str:
        """Restrict configured models to direct Google AI Studio free-tier Gemini models."""
        model = value.strip()
        if not model.startswith("google:"):
            raise ValueError(
                f"Zero-cost policy requires direct Gemini Developer API models ('google:...'), got {value!r}"
            )
        model_id = model.split(":", 1)[1]
        if model_id in PAID_ONLY_GEMINI_MODELS:
            raise ValueError(f"Model {model!r} is not available on the Gemini API free tier.")
        return model


def strip_google_prefix(model: str) -> str:
    """Return the bare Gemini model identifier without the 'google:' provider prefix."""
    return model.split(":", 1)[1] if model.startswith("google:") else model


settings = Settings()
