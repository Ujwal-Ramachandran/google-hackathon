import hmac
import os
from dotenv import load_dotenv

load_dotenv()

APP_NAME = "ScamSlayer05"

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GOOGLE_CLOUD_PROJECT: str = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
DEMO_PIN: str = os.getenv("DEMO_PIN", "").strip()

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


def verify_pin(candidate_pin: str | None) -> bool:
    """Constant-time check for DEMO_PIN. If no DEMO_PIN is configured, allow live calls when key exists."""
    if not DEMO_PIN:
        return True
    if not candidate_pin:
        return False
    return hmac.compare_digest(candidate_pin.strip(), DEMO_PIN)


def resolve_mock_mode(pin: str | None = None, force_mock: bool = False) -> bool:
    """
    Use Mock Mode whenever:
    1. force_mock is requested by the UI toggle,
    2. Server MOCK_MODE is True or GEMINI_API_KEY is missing, OR
    3. DEMO_PIN is configured and the caller did not supply a valid PIN (protects credits from strangers).
    """
    if force_mock or MOCK_MODE or not GEMINI_API_KEY:
        return True
    if DEMO_PIN and not verify_pin(pin):
        return True
    return False
