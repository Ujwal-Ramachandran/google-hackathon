import os
from dotenv import load_dotenv

load_dotenv()

APP_NAME = "ScamSlayer05"

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GOOGLE_CLOUD_PROJECT: str = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()

# Server-level MOCK_MODE: True if MOCK_MODE=true/1/yes, or if GEMINI_API_KEY is absent.
_mock_env = os.getenv("MOCK_MODE", "").strip().lower()
if _mock_env in ("true", "1", "yes"):
    MOCK_MODE: bool = True
elif _mock_env in ("false", "0", "no"):
    MOCK_MODE: bool = not bool(GEMINI_API_KEY)
else:
    MOCK_MODE: bool = not bool(GEMINI_API_KEY)

# All Gemini model & agent IDs in one config file (overridable via env vars).
# Note: gemini-4-argon returns 404 for new API projects ("update your code to use models/gemini-4-carbon"),
# so verdict defaults to gemini-4-carbon with automatic fallback if MODEL_ARGON=gemini-4-argon is set.
MODELS: dict[str, str] = {
    "transcribe_live": os.getenv("MODEL_TRANSCRIBE_LIVE", "gemini-3.5-transcribe-live"),
    "flash_lite": os.getenv("MODEL_FLASH_LITE", "gemini-3.5-flash-lite"),
    "flash_confirm": os.getenv("MODEL_FLASH_CONFIRM", "gemini-3.8-flash"),
    "tts": os.getenv("MODEL_TTS", "gemini-3.8-flash-lite-tts"),
    "link_agent": os.getenv("MODEL_LINK_AGENT", "antigravity-preview-09-2026"),
    "verdict": os.getenv("MODEL_VERDICT", os.getenv("MODEL_ARGON", "gemini-4-carbon")),
}


def resolve_mock_mode(force_mock: bool = False) -> bool:
    """Use Mock Mode if explicitly toggled or if server lacks an API key."""
    return bool(force_mock or MOCK_MODE or not GEMINI_API_KEY)
