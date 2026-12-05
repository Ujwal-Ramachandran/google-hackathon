import asyncio
import base64
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from config import MODELS
from gemini_client import (
    generate_alert_siren_wav,
    generate_json,
    generate_text,
    synthesize_tts_wav,
)

EmitCallback = Callable[[dict[str, Any]], Awaitable[None]]

LINE_LITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "risk_level": {"type": "string", "enum": ["safe", "suspicious", "high_risk"]},
        "category": {"type": "string", "enum": ["normal", "official", "scam_suspect"]},
        "reason": {"type": "string"},
    },
    "required": ["risk_level", "category", "reason"],
}

LINE_CONFIRM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_scam": {"type": "boolean"},
        "severity": {"type": "string", "enum": ["safe", "caution", "scam"]},
        "scam_type": {"type": "string"},
        "headline": {"type": "string"},
        "reason": {"type": "string"},
        "details": {"type": "array", "items": {"type": "string"}},
        "spoken_warning": {"type": "string"},
    },
    "required": ["is_scam", "severity", "scam_type", "headline", "reason", "details", "spoken_warning"],
}

POST_CALL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "level": {"type": "string", "enum": ["safe", "caution", "scam"]},
        "headline": {"type": "string"},
        "reason": {"type": "string"},
        "details": {"type": "array", "items": {"type": "string"}},
        "action": {"type": "string"},
    },
    "required": ["level", "headline", "reason", "details", "action"],
}


@dataclass
class CallSession:
    caller: str = "+65 8912 3401 (Unknown)"
    mock: bool = False
    mode: str = "ai_victim"  # "ai_victim" | "real_call"
    lines: list[dict[str, Any]] = field(default_factory=list)
    risk_events: list[dict[str, Any]] = field(default_factory=list)
    scam_alert_triggered: bool = False
    caution_triggered: bool = False
    _seq: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def next_id(self) -> int:
        self._seq += 1
        return self._seq

    def transcript_text(self) -> str:
        return "\n".join(f"{item['speaker_label']}: {item['text']}" for item in self.lines)


async def emit_opening_greeting(session: CallSession, emit: EmitCallback) -> None:
    line = {
        "id": session.next_id(),
        "speaker": "me",
        "speaker_label": "Me",
        "text": "Hello? Who is calling ah?",
        "risk_level": None,
    }
    session.lines.append(line)
    await emit({"type": "call_line", "data": line})


async def process_victim_utterance(session: CallSession, raw_text: str, emit: EmitCallback) -> None:
    """Used in Real Call mode when the user on the laptop mic speaks as the victim ('Me')."""
    text = (raw_text or "").strip()
    if not text:
        return
    async with session._lock:
        line = {
            "id": session.next_id(),
            "speaker": "me",
            "speaker_label": "Me",
            "text": text,
            "risk_level": None,
        }
        session.lines.append(line)
        await emit({"type": "call_line", "data": line})


def _mock_lite_check(text: str, full_transcript: str) -> dict[str, Any]:
    t = text.lower()
    ctx = full_transcript.lower()

    hard_scam = [
        "otp", "one-time password", "one time password", "singpass", "pin number", "bank pin",
        "safe account", "money laundering", "arrest", "warrant", "freeze your account", "frozen",
        "transfer your money", "transfer funds", "paynow to", "anydesk", "screen share", "apk",
    ]
    authority = [
        "police", "spf", "inspector", "officer", "mas", "ica", "courts",
        "dbs", "ocbc", "uob", "bank", "rewards", "date of birth", "address", "nric", "cpf", "iras",
    ]
    benign = ["appointment", "clinic", "hospital", "polyclinic", "chicken rice", "dinner", "lunch", "mum"]

    if any(k in t for k in hard_scam):
        return {"risk_level": "high_risk", "category": "scam_suspect", "reason": "Requests OTP, Singpass, transfer, or makes arrest threat."}
    if any(k in t or k in ctx for k in authority) and not any(k in t for k in benign):
        return {"risk_level": "suspicious", "category": "scam_suspect", "reason": "Unverified official/bank caller asking for personal details."}
    return {"risk_level": "safe", "category": "normal", "reason": "No scam indicators."}


def _mock_flash_confirm(text: str, full_transcript: str) -> dict[str, Any]:
    t = text.lower()
    ctx = full_transcript.lower()
    demands_sensitive = any(
        k in t or k in ctx
        for k in ["otp", "one-time password", "singpass", "password", "transfer", "safe account", "paynow", "anydesk", "apk"]
    )
    coercive = any(k in t or k in ctx for k in ["money laundering", "arrest", "warrant", "jail", "freeze", "frozen"])
    impersonates = any(k in t or k in ctx for k in ["police", "spf", "inspector", "officer", "mas", "ica", "dbs", "ocbc", "uob", "bank"])

    if demands_sensitive or (impersonates and coercive):
        return {
            "is_scam": True,
            "severity": "scam",
            "scam_type": "Official / Bank Impersonation",
            "headline": "Likely scam call",
            "reason": "Fake official or bank claim asking for OTP or money.",
            "details": [
                "Government agencies and banks never ask for Singpass or OTPs over the phone.",
                "Urgency or arrest threats are classic Singapore impersonation tactics.",
            ],
            "spoken_warning": "Warning. Likely scam call. Police and banks never ask for your Singpass or O T P. Hang up now.",
        }

    if impersonates or any(k in t for k in ["date of birth", "address", "nric", "rewards"]):
        return {
            "is_scam": False,
            "severity": "caution",
            "scam_type": "Unverified Claim",
            "headline": "Use caution",
            "reason": "Unverified caller claiming official or bank authority.",
            "details": [
                "Caller has not been verified through an official number.",
                "Do not share NRIC, address, or banking details unless you called them.",
            ],
            "spoken_warning": "",
        }

    return {
        "is_scam": False,
        "severity": "safe",
        "scam_type": "None",
        "headline": "All clear",
        "reason": "No scam signs detected.",
        "details": [],
        "spoken_warning": "",
    }


def _mock_victim_reply(caller_text: str, scam_triggered: bool) -> str:
    t = caller_text.lower()
    if scam_triggered:
        return "My phone just warned me this is a scam. Police and banks never ask for OTP. I am hanging up and calling 1799!"
    if any(k in t for k in ["police", "spf", "inspector", "officer", "mas", "money laundering"]):
        return "Alamak, police ah? I'm 72 years old, I didn't do anything wrong. What happened?"
    if any(k in t for k in ["dbs", "ocbc", "uob", "bank", "rewards", "address", "date of birth"]):
        return "Oh, from the bank ah? Let me check with my son first before I give my details."
    return "Oh is it? Speak slowly a bit ah, Auntie listening."


async def check_line_with_flash_lite(session: CallSession, caller_text: str) -> dict[str, Any]:
    transcript = session.transcript_text()
    if session.mock:
        await asyncio.sleep(0.22)
        return _mock_lite_check(caller_text, transcript)

    system = (
        "You are Stage-1 call risk screener for ScamSlayer05 in Singapore. "
        "Classify the latest CALLER line:\n"
        "- 'high_risk': asks for OTP, Singpass, PIN, transfer, safe account, screen share, or threatens arrest/freeze.\n"
        "- 'suspicious': claims to be SPF/MAS/ICA/bank/rewards officer or asks for personal info (NRIC, DOB, address).\n"
        "- 'safe': normal family/friend conversation or harmless greeting.\n"
        "Keep reason under 10 words."
    )
    try:
        res, _ = await generate_json(
            MODELS["flash_lite"],
            system,
            f"Call so far:\n{transcript}\n\nLatest Caller line: {caller_text}",
            LINE_LITE_SCHEMA,
            timeout=12.0,
        )
        return res
    except Exception:
        return _mock_lite_check(caller_text, transcript)


async def confirm_line_with_flash(session: CallSession, caller_text: str, lite_res: dict[str, Any]) -> dict[str, Any]:
    transcript = session.transcript_text()
    if session.mock:
        await asyncio.sleep(0.3)
        return _mock_flash_confirm(caller_text, transcript)

    system = (
        "You are Stage-2 scam confirmation model for ScamSlayer05 protecting elderly users in Singapore.\n"
        "- Set `is_scam: true, severity: 'scam'` if the caller impersonates police/gov/bank AND threatens arrest/freeze, "
        "OR asks for OTP, Singpass, PIN, money transfer, PayNow, safe account, or screen share.\n"
        "- Set `is_scam: false, severity: 'caution'` if the caller claims bank/agency authority or asks personal details without OTP/threat yet.\n"
        "- Otherwise set `is_scam: false, severity: 'safe'`.\n"
        "Keep `headline` to 2-4 words, `reason` to ONE concise sentence (max 12 words), `details` to 2-3 short bullets, "
        "and `spoken_warning` to 15-20 calm, clear words when `is_scam: true`."
    )
    try:
        res, _ = await generate_json(
            MODELS["flash_confirm"],
            system,
            f"Stage-1: {lite_res}\n\nTranscript:\n{transcript}\n\nLatest Caller line: {caller_text}",
            LINE_CONFIRM_SCHEMA,
            timeout=16.0,
        )
        return res
    except Exception:
        return _mock_flash_confirm(caller_text, transcript)


async def generate_elderly_victim_reply(session: CallSession, caller_text: str, scam_triggered: bool) -> str:
    if session.mock:
        await asyncio.sleep(0.25)
        return _mock_victim_reply(caller_text, scam_triggered)

    if scam_triggered:
        system = (
            "You are Auntie Mei, a 72-year-old Singaporean senior on a phone call. "
            "Your phone just showed a calm red ScamSlayer warning and spoke an alert. "
            "Reply in 1-2 short natural sentences refusing to share any OTP or money and saying you are hanging up to call 1799."
        )
    else:
        system = (
            "You are Auntie Mei, a warm 72-year-old Singaporean senior on a phone call. "
            "Reply naturally in 1-2 short sentences. Never give out an OTP or password."
        )
    try:
        reply = await generate_text(
            MODELS["flash_lite"],
            system,
            f"Conversation so far:\n{session.transcript_text()}\n\nReply as Auntie Mei (1-2 short sentences):",
            timeout=12.0,
        )
        return reply.strip().strip('"') or _mock_victim_reply(caller_text, scam_triggered)
    except Exception:
        return _mock_victim_reply(caller_text, scam_triggered)


async def process_caller_utterance(
    session: CallSession,
    raw_text: str,
    emit: EmitCallback,
    ai_victim_reply: bool = True,
) -> None:
    """Process a finalized Caller line -> Flash-Lite -> conditional Flash -> calm banner + TTS warning."""
    text = (raw_text or "").strip()
    if not text:
        return

    async with session._lock:
        caller_line = {
            "id": session.next_id(),
            "speaker": "caller",
            "speaker_label": "Caller",
            "text": text,
            "risk_level": "checking",
        }
        session.lines.append(caller_line)
        await emit({"type": "call_line", "data": caller_line})

        # Stage 1: Flash-Lite
        lite_res = await check_line_with_flash_lite(session, text)
        risk_level = lite_res.get("risk_level", "safe")
        caller_line["risk_level"] = risk_level
        await emit({
            "type": "line_risk",
            "data": {"line_id": caller_line["id"], "risk_level": risk_level},
        })

        # Stage 2: Flash confirm ONLY on suspicious/high_risk
        if risk_level in ("suspicious", "high_risk"):
            conf_res = await confirm_line_with_flash(session, text, lite_res)
            is_scam = bool(conf_res.get("is_scam"))
            severity = "scam" if is_scam else conf_res.get("severity", "caution")
            caller_line["risk_level"] = severity
            session.risk_events.append({"line_id": caller_line["id"], "caller_text": text, "confirm": conf_res})

            await emit({
                "type": "line_risk",
                "data": {"line_id": caller_line["id"], "risk_level": severity},
            })

            if is_scam:
                session.scam_alert_triggered = True
                spoken = conf_res.get("spoken_warning") or (
                    "Warning. Likely scam call. Police and banks never ask for your Singpass or O T P. Hang up now."
                )
                await emit({
                    "type": "call_banner",
                    "data": {
                        "level": "scam",
                        "headline": conf_res.get("headline") or "Likely scam call",
                        "reason": conf_res.get("reason") or "Caller is using scam tactics or asking for sensitive info.",
                        "details": conf_res.get("details") or [],
                        "action": "Hang up immediately and call the 24/7 ScamShield Helpline at 1799.",
                        "spoken_warning": spoken,
                    },
                })
                asyncio.create_task(_emit_spoken_warning(spoken, session.mock, emit))
            elif severity == "caution" and not session.scam_alert_triggered:
                session.caution_triggered = True
                await emit({
                    "type": "call_banner",
                    "data": {
                        "level": "caution",
                        "headline": conf_res.get("headline") or "Use caution",
                        "reason": conf_res.get("reason") or "Unverified caller claiming official or bank authority.",
                        "details": conf_res.get("details") or [],
                        "action": "Verify independently via official app or hotline before sharing personal info.",
                    },
                })

        if ai_victim_reply:
            reply_text = await generate_elderly_victim_reply(session, text, session.scam_alert_triggered)
            me_line = {
                "id": session.next_id(),
                "speaker": "me",
                "speaker_label": "Me",
                "text": reply_text,
                "risk_level": None,
            }
            session.lines.append(me_line)
            await emit({"type": "call_line", "data": me_line})


async def _emit_spoken_warning(spoken_text: str, mock: bool, emit: EmitCallback) -> None:
    if mock:
        siren_b64 = base64.b64encode(generate_alert_siren_wav()).decode("ascii")
        await emit({
            "type": "warning_audio",
            "data": {"audio_b64": siren_b64, "mime": "audio/wav", "text": spoken_text, "use_browser_tts": True},
        })
        return

    try:
        wav_bytes = await synthesize_tts_wav(
            spoken_text,
            voice="Kore",
            style="calm, clear, firm protective warning for an elderly listener",
        )
        await emit({
            "type": "warning_audio",
            "data": {
                "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "mime": "audio/wav",
                "text": spoken_text,
                "use_browser_tts": False,
            },
        })
    except Exception:
        siren_b64 = base64.b64encode(generate_alert_siren_wav()).decode("ascii")
        await emit({
            "type": "warning_audio",
            "data": {"audio_b64": siren_b64, "mime": "audio/wav", "text": spoken_text, "use_browser_tts": True},
        })


def _mock_post_call(session: CallSession) -> dict[str, Any]:
    caller_lines = [l["text"] for l in session.lines if l["speaker"] == "caller"]
    joined = " ".join(caller_lines).lower()

    if session.scam_alert_triggered or any(k in joined for k in ["otp", "singpass", "money laundering", "arrest", "safe account"]):
        return {
            "level": "scam",
            "headline": "Likely scam call",
            "reason": "Caller used impersonation, threats, or asked for sensitive info.",
            "details": [
                "Real agencies and banks never demand OTPs, Singpass, or transfers by phone.",
                f"Caller lines reviewed: {len(caller_lines)}.",
            ],
            "action": "Block this number and call 1799 ScamShield if anything was shared.",
        }
    if session.caution_triggered or any(k in joined for k in ["bank", "rewards", "address", "date of birth", "nric", "police", "clinic"]):
        return {
            "level": "caution",
            "headline": "Use caution",
            "reason": "Unverified caller mentioned bank or personal details.",
            "details": [
                "No OTP or transfer was demanded during the call.",
                "Verify through the official app or hotline before taking any action.",
            ],
            "action": "Double-check with a family member or official app.",
        }
    return {
        "level": "safe",
        "headline": "All clear",
        "reason": "Normal call with no scam signs detected.",
        "details": ["No sensitive credentials, links, or payment demands found."],
        "action": "No action needed.",
    }


async def generate_post_call_result(session: CallSession) -> dict[str, Any]:
    """Final calm call result: All clear (safe), Use caution (caution), or Likely scam call (scam)."""
    caller_lines = [l for l in session.lines if l["speaker"] == "caller"]
    if not caller_lines:
        return {
            "level": "safe",
            "headline": "All clear",
            "reason": "Call ended with no suspicious activity.",
            "details": [],
            "action": "No action needed.",
        }

    if session.mock:
        await asyncio.sleep(0.25)
        return _mock_post_call(session)

    system = (
        "You are ScamSlayer05's post-call summary model for Singapore seniors. "
        "Classify the completed call into `level`: 'safe' (All clear), 'caution' (Use caution), or 'scam' (Likely scam call). "
        "Keep `headline` to 2-4 words, `reason` to ONE clear line (max 12 words), `details` to 2-3 concise bullets, "
        "and `action` to 1 practical sentence."
    )
    prompt = (
        f"Caller: {session.caller}\n"
        f"Scam alert triggered: {session.scam_alert_triggered}\n"
        f"Caution triggered: {session.caution_triggered}\n\n"
        f"Transcript:\n{session.transcript_text()}"
    )
    try:
        res, _ = await generate_json(MODELS["verdict"], system, prompt, POST_CALL_SCHEMA, timeout=20.0)
        level = res.get("level", "safe")
        if session.scam_alert_triggered:
            level = "scam"
        return {
            "level": level,
            "headline": res.get("headline") or ("Likely scam call" if level == "scam" else "Use caution" if level == "caution" else "All clear"),
            "reason": res.get("reason") or "",
            "details": res.get("details") or [],
            "action": res.get("action") or "",
        }
    except Exception:
        return _mock_post_call(session)
