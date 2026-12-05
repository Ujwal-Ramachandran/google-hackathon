import asyncio
import base64
import io
import json
import math
import re
import struct
import wave
from typing import Any

from google import genai
from google.genai import types

from config import APP_NAME, DEMO_PIN, GEMINI_API_KEY, MOCK_MODE, MODELS

_client: genai.Client | None = None


def get_genai_client() -> genai.Client:
    """Lazy singleton Google GenAI client configured for v1beta (Interactions, Live, TTS, Managed Agents)."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        _client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options={"api_version": "v1beta"},
        )
    return _client


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            return json.loads(match.group(0))
        raise


async def generate_json(
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    timeout: float = 25.0,
) -> tuple[dict[str, Any], str]:
    """
    Call Gemini Interactions API with strict JSON schema output.
    Returns (parsed_json, actual_model_used). Automatically falls back from gemini-4-argon to gemini-4-carbon if 404.
    """
    client = get_genai_client()

    async def _call(target_model: str) -> Any:
        return await asyncio.wait_for(
            client.aio.interactions.create(
                model=target_model,
                system_instruction=system_prompt,
                input=user_prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
                store=False,
            ),
            timeout=timeout,
        )

    try:
        interaction = await _call(model_id)
        used_model = model_id
    except Exception as exc:
        if "gemini-4-argon" in model_id and ("404" in str(exc) or "not_found" in str(exc).lower()):
            used_model = "gemini-4-carbon"
            interaction = await _call(used_model)
        else:
            raise

    return _extract_json_object(interaction.output_text or "{}"), used_model


async def generate_text(
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 15.0,
) -> str:
    """Fast text generation via Interactions API (used for elderly persona replies)."""
    client = get_genai_client()
    interaction = await asyncio.wait_for(
        client.aio.interactions.create(
            model=model_id,
            system_instruction=system_prompt,
            input=user_prompt,
            store=False,
        ),
        timeout=timeout,
    )
    return (interaction.output_text or "").strip()


async def run_link_agent(urls: list[str], sms_text: str, timeout: float = 40.0) -> dict[str, Any]:
    """
    Invoke the managed Antigravity agent (antigravity-preview-09-2026) in a remote sandbox
    ONLY when an SMS contains at least one URL.
    """
    client = get_genai_client()
    prompt = (
        "You are a fast Singapore anti-phishing URL security agent. "
        "Analyze the URL(s) below extracted from an SMS sent to a Singapore resident. "
        "Check domain authenticity against official Singapore domains (.gov.sg, singpass.gov.sg, dbs.com.sg, "
        "ocbc.com, uob.com.sg, singpost.com), suspicious TLDs (.xyz, .top, .click, .vip, .icu), "
        "typosquatting/hyphens, and URL shorteners. Do NOT spend time installing packages; respond quickly. "
        "Return ONLY valid JSON matching exactly: "
        '{"status": "safe"|"warn"|"danger", "summary": "one concise sentence explaining why"}.\n\n'
        f"URLs: {', '.join(urls)}\n"
        f"SMS context: {sms_text}"
    )
    interaction = await asyncio.wait_for(
        client.aio.interactions.create(
            agent=MODELS["link_agent"],
            input=prompt,
            environment="remote",
        ),
        timeout=timeout,
    )
    return _extract_json_object(interaction.output_text or "{}")


async def synthesize_tts_wav(
    text: str,
    voice: str = "Kore",
    style: str = "urgent, clear, protective spoken alert for an elderly Singaporean listener",
    timeout: float = 20.0,
) -> bytes:
    """Generate a 24kHz WAV spoken warning using gemini-3.8-flash-lite-tts."""
    client = get_genai_client()
    interaction = await asyncio.wait_for(
        client.aio.interactions.create(
            model=MODELS["tts"],
            input=[
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": text,
                            "annotations": [
                                {
                                    "type": "speech_metadata",
                                    "style": style,
                                }
                            ],
                        }
                    ],
                }
            ],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": voice}]},
            store=False,
        ),
        timeout=timeout,
    )
    if not interaction.output_audio or not interaction.output_audio.data:
        raise RuntimeError("TTS model returned no audio data")
    return base64.b64decode(interaction.output_audio.data)


def generate_alert_siren_wav(sample_rate: int = 24000) -> bytes:
    """Synthesize a crisp, unmistakable two-tone warning chime WAV for Mock Mode / instant alert."""
    buf = io.BytesIO()
    tones = [(880.0, 0.16), (0.0, 0.05), (1174.66, 0.18), (0.0, 0.05), (880.0, 0.22)]
    frames = bytearray()
    for freq, dur in tones:
        n_samples = int(sample_rate * dur)
        for i in range(n_samples):
            if freq == 0.0:
                val = 0
            else:
                # Smooth attack/decay envelope
                env = min(1.0, i / (sample_rate * 0.015), (n_samples - i) / (sample_rate * 0.02))
                val = int(14000 * env * math.sin(2.0 * math.pi * freq * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))

    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


SG_SPEECH_VOCABULARY = [
    "Singpass", "PayNow", "ScamShield", "1799", "NRIC", "OTP",
    "DBS", "POSB", "OCBC", "UOB", "SPF", "Singapore Police Force",
    "MAS", "Monetary Authority of Singapore", "CPF", "IRAS", "ICA", "MOH",
    "SingPost", "SingHealth", "Tan Tock Seng", "Tiong Bahru", "HDB",
]


def open_live_transcribe_session():
    """Open an async Live API session with gemini-3.5-transcribe-live for 16kHz PCM audio streaming."""
    client = get_genai_client()
    live_config = types.LiveConnectConfig(
        response_modalities=["TEXT"],
        input_audio_transcription=types.AudioTranscriptionConfig(
            language_codes=[],
            custom_vocabulary=SG_SPEECH_VOCABULARY,
        ),
    )
    return client.aio.live.connect(model=MODELS["transcribe_live"], config=live_config)


def get_public_config(pin: str | None = None, force_mock: bool = False) -> dict[str, Any]:
    """Public configuration safe for the browser (never exposes GEMINI_API_KEY or DEMO_PIN)."""
    from config import resolve_mock_mode, verify_pin

    pin_required = bool(DEMO_PIN)
    pin_unlocked = verify_pin(pin) if pin_required else bool(GEMINI_API_KEY and not MOCK_MODE)
    effective_mock = resolve_mock_mode(pin=pin, force_mock=force_mock)
    return {
        "app_name": APP_NAME,
        "server_mock_mode": MOCK_MODE,
        "has_api_key": bool(GEMINI_API_KEY),
        "pin_required": pin_required,
        "pin_unlocked": pin_unlocked,
        "mock_mode": effective_mock,
        "models": MODELS,
    }
