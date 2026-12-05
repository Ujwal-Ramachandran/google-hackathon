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
        "severity": {"type": "string", "enum": ["safe", "warn", "scam"]},
        "scam_type": {"type": "string"},
        "reason": {"type": "string"},
        "banner_title": {"type": "string"},
        "banner_body": {"type": "string"},
        "spoken_warning": {"type": "string"},
    },
    "required": [
        "is_scam",
        "severity",
        "scam_type",
        "reason",
        "banner_title",
        "banner_body",
        "spoken_warning",
    ],
}

POST_CALL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "outcome": {"type": "string", "enum": ["scam", "official", "normal"]},
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "risk_score": {"type": "integer"},
        "scam_type": {"type": "string"},
        "organization": {"type": "string"},
        "red_flags": {"type": "array", "items": {"type": "string"}},
        "evidence_quotes": {"type": "array", "items": {"type": "string"}},
        "action_items": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "outcome",
        "headline",
        "summary",
        "risk_score",
        "scam_type",
        "organization",
        "red_flags",
        "evidence_quotes",
        "action_items",
    ],
}


@dataclass
class CallSession:
    caller: str = "+65 8912 3401 (Unknown)"
    mock: bool = True
    lines: list[dict[str, Any]] = field(default_factory=list)
    risk_events: list[dict[str, Any]] = field(default_factory=list)
    scam_alert_triggered: bool = False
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
        "speaker_label": "Me (Auntie Mei)",
        "text": "Hello? Who is calling ah?",
        "risk_level": None,
        "confirmed_scam": False,
        "model": "persona-init",
    }
    session.lines.append(line)
    await emit({"type": "call_line", "data": line})


def _mock_lite_check(text: str, full_transcript: str) -> dict[str, Any]:
    t = text.lower()
    ctx = full_transcript.lower()

    hard_scam_terms = [
        "otp", "one-time password", "one time password", "singpass", "pin number", "bank pin",
        "safe account", "safety account", "money laundering", "arrest warrant", "warrant of arrest",
        "freeze your account", "frozen", "transfer your money", "transfer funds", "paynow to",
        "anydesk", "teamviewer", "screen share", "download this apk", "secret investigation",
        "do not tell anyone", "go to the atm", "hand over cash",
    ]
    authority_claims = [
        "police", "spf", "inspector", "officer", "mas", "monetary authority",
        "ica", "immigration", "courts", "supreme court", "dbs security", "ocbc security",
        "uob fraud", "anti-scam centre", "interpol", "ministry of health", "cpf board", "iras",
    ]
    benign_official = [
        "appointment", "clinic", "hospital", "polyclinic", "tan tock seng", "singhealth",
        "outpatient", "reminder", "vaccination", "check-up", "checkup", "town council",
        "no payment", "bring your nric", "pioneer generation", "chas card",
    ]

    has_hard_scam = any(k in t for k in hard_scam_terms)
    has_authority = any(k in t or k in ctx for k in authority_claims)
    has_benign_official = any(k in t for k in benign_official) and not has_hard_scam

    if has_hard_scam:
        return {
            "risk_level": "high_risk",
            "category": "scam_suspect",
            "reason": "Demands OTP/Singpass/transfer or makes coercive legal threat.",
        }
    if has_authority and not has_benign_official:
        return {
            "risk_level": "suspicious",
            "category": "scam_suspect",
            "reason": "Caller claims government/police/bank security authority.",
        }
    if has_benign_official:
        return {
            "risk_level": "safe",
            "category": "official",
            "reason": "Routine clinic/agency reminder with no payment or OTP demand.",
        }
    return {
        "risk_level": "safe",
        "category": "normal",
        "reason": "Everyday conversation — no scam indicators.",
    }


def _mock_flash_confirm(text: str, full_transcript: str, lite_res: dict[str, Any]) -> dict[str, Any]:
    t = text.lower()
    ctx = full_transcript.lower()

    demands_credentials_or_money = any(
        k in t or k in ctx
        for k in [
            "otp", "one-time password", "one time password", "singpass", "password", "pin",
            "transfer", "safe account", "safety account", "paynow", "atm", "anydesk", "apk",
        ]
    )
    coercive_threats = any(
        k in t or k in ctx
        for k in [
            "money laundering", "arrest", "warrant", "jail", "prison", "freeze", "frozen",
            "suspended", "criminal", "court order", "do not tell", "confidential investigation",
        ]
    )
    impersonates_official = any(
        k in t or k in ctx
        for k in ["police", "spf", "inspector", "officer", "mas", "ica", "dbs", "ocbc", "uob", "interpol", "cpf", "iras"]
    )

    if demands_credentials_or_money or (impersonates_official and coercive_threats):
        if any(k in ctx for k in ["police", "spf", "inspector", "officer", "mas", "ica", "interpol"]):
            scam_type = "Government Official Impersonation Scam"
            banner_title = "SCAM CALL: Fake Official / Arrest Threat"
        else:
            scam_type = "Bank / Singpass Phishing Scam"
            banner_title = "SCAM CALL: OTP / Money Transfer Trap"

        return {
            "is_scam": True,
            "severity": "scam",
            "scam_type": scam_type,
            "reason": "Confirmed scam pattern: impersonation + coercion or OTP/transfer request.",
            "banner_title": banner_title,
            "banner_body": "Hang up immediately! Singapore Police, MAS, and banks NEVER ask for Singpass, OTPs, or transfers to 'safe accounts'.",
            "spoken_warning": "Warning! Scam call detected! Police and banks never ask for your Singpass, O T P, or money. Hang up right now!",
        }

    # Suspicious opening (e.g. "I am Officer Lim from SPF") before explicit coercion/OTP demand,
    # OR legitimate official call that mentioned an agency name.
    if impersonates_official:
        return {
            "is_scam": False,
            "severity": "warn",
            "scam_type": "Unverified Official Claim",
            "reason": "Caller claims authority; monitoring closely for threats, OTP, or money demands.",
            "banner_title": "Caution: Unverified Official Caller",
            "banner_body": "Be careful — verify caller identity via official hotlines or 1799 before sharing personal details.",
            "spoken_warning": "",
        }

    return {
        "is_scam": False,
        "severity": "safe",
        "scam_type": "None",
        "reason": lite_res.get("reason", "No active scam behavior confirmed."),
        "banner_title": "",
        "banner_body": "",
        "spoken_warning": "",
    }


def _mock_victim_reply(caller_text: str, scam_triggered: bool, lite_category: str) -> str:
    t = caller_text.lower()
    if scam_triggered:
        return (
            "Eh wait ah! My phone ScamSlayer screen just turned red and spoke a warning! "
            "It says real police and banks never ask for OTP or money transfer. I am hanging up and calling 1799!"
        )
    if any(k in t for k in ["police", "spf", "inspector", "officer", "mas", "money laundering"]):
        return "Alamak, police ah?! Officer, I am 72 years old, I only use my bank account to buy groceries... what happened?"
    if any(k in t for k in ["dbs", "ocbc", "uob", "posb", "bank", "card", "account"]):
        return "Huh, my bank account got problem ah? Let me put on my glasses first... what do you need me to check?"
    if lite_category == "official" or any(k in t for k in ["clinic", "hospital", "appointment", "doctor", "polyclinic"]):
        return "Oh, hospital clinic calling ah! Thank you for reminding me. Let me get my notebook to write down the time."
    if any(k in t for k in ["lunch", "dinner", "eat", "chicken rice", "mum", "ma", "auntie", "market"]):
        return "Oh good lah! Remember to buy less oil, and come home safely before it rains!"
    return "Oh is it? Speak slowly a bit ah, Auntie listening. Why are you calling me today?"


async def check_line_with_flash_lite(session: CallSession, caller_text: str) -> tuple[dict[str, Any], str]:
    model = MODELS["flash_lite"]
    transcript = session.transcript_text()
    if session.mock:
        await asyncio.sleep(0.28)
        return _mock_lite_check(caller_text, transcript), f"{model} (mock)"

    system = (
        "You are Stage-1 fast call risk screener for ScamSlayer05 in Singapore. "
        "Classify the latest CALLER utterance in context of the phone call so far:\n"
        "- 'high_risk': asks for OTP, Singpass, password, PIN, PayNow/bank transfer, 'safe account', remote access app, "
        "secrecy, or threatens arrest/money laundering/account freeze.\n"
        "- 'suspicious': claims to be Singapore Police Force (SPF), MAS, ICA, Courts, IRAS, CPF, or bank fraud officer, "
        "or uses unusual urgency.\n"
        "- 'safe': normal family/friend chat OR routine clinic/hospital/agency appointment reminder that asks for NO money, OTP, or sensitive credentials.\n"
        "Set category to 'scam_suspect', 'official', or 'normal'. Keep reason under 12 words."
    )
    prompt = f"Call so far:\n{transcript}\n\nLatest Caller line: {caller_text}"
    try:
        res, used_model = await generate_json(model, system, prompt, LINE_LITE_SCHEMA, timeout=12.0)
        return res, used_model
    except Exception:
        return _mock_lite_check(caller_text, transcript), f"{model} (fallback)"


async def confirm_line_with_flash(
    session: CallSession,
    caller_text: str,
    lite_res: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    model = MODELS["flash_confirm"]
    transcript = session.transcript_text()
    if session.mock:
        await asyncio.sleep(0.38)
        return _mock_flash_confirm(caller_text, transcript, lite_res), f"{model} (mock)"

    system = (
        "You are Stage-2 scam confirmation model (Gemini Flash) for ScamSlayer05, protecting elderly phone users in Singapore. "
        "Given the call transcript and Stage-1 flag, decide whether this call is a confirmed scam (`is_scam: true`).\n"
        "Rules:\n"
        "1. Set `is_scam: true` and `severity: 'scam'` if the caller impersonates police/SPF/MAS/ICA/gov/bank AND threatens arrest/freeze/crime, "
        "OR asks for OTP, Singpass, PIN, money transfer, PayNow, safe account, ATM cash, or screen-sharing/APK.\n"
        "2. If the caller only just introduced themselves as an official without threats or sensitive requests yet, set `is_scam: false`, `severity: 'warn'`.\n"
        "3. If it is a legitimate clinic/hospital/service reminder asking for no money or OTP, set `is_scam: false`, `severity: 'safe'`.\n"
        "4. When `is_scam: true`, write a punchy `banner_title` (max 7 words), clear `banner_body` (1-2 sentences), and a short urgent "
        "`spoken_warning` (15-22 words) to play aloud to stop the elderly user immediately."
    )
    prompt = f"Stage-1 screening: {lite_res}\n\nFull transcript:\n{transcript}\n\nLatest Caller line: {caller_text}"
    try:
        res, used_model = await generate_json(model, system, prompt, LINE_CONFIRM_SCHEMA, timeout=16.0)
        return res, used_model
    except Exception:
        return _mock_flash_confirm(caller_text, transcript, lite_res), f"{model} (fallback)"


async def generate_elderly_victim_reply(
    session: CallSession,
    caller_text: str,
    scam_triggered: bool,
    lite_category: str,
) -> tuple[str, str]:
    model = MODELS["flash_lite"]
    if session.mock:
        await asyncio.sleep(0.3)
        return _mock_victim_reply(caller_text, scam_triggered, lite_category), f"{model} (mock)"

    if scam_triggered:
        system = (
            "You are Auntie Mei, a 72-year-old Singaporean senior on a phone call. "
            "Your phone's ScamSlayer05 AI shield JUST flashed a big red scam alert and played a voice warning! "
            "Respond in 1-2 short natural Singaporean English sentences refusing the caller's request and saying "
            "your ScamSlayer warning told you to hang up and call 1799. NEVER share any OTP, NRIC, or bank info."
        )
    else:
        system = (
            "You are Auntie Mei, a warm, slightly trusting 72-year-old Singaporean senior answering a phone call. "
            "Reply naturally in 1-2 short conversational sentences (light natural Singlish like 'ah' or 'leh' is okay, keep it clear). "
            "NEVER invent or read out an OTP or password — if asked, hesitate or ask why they need it."
        )
    prompt = f"Conversation so far:\n{session.transcript_text()}\n\nReply as Auntie Mei (1-2 short sentences only):"
    try:
        reply = await generate_text(model, system, prompt, timeout=12.0)
        cleaned = reply.strip().strip('"')
        return cleaned or _mock_victim_reply(caller_text, scam_triggered, lite_category), model
    except Exception:
        return _mock_victim_reply(caller_text, scam_triggered, lite_category), f"{model} (fallback)"


async def process_caller_utterance(session: CallSession, raw_text: str, emit: EmitCallback) -> None:
    """Full pipeline for each finalized Caller line: transcript -> Flash-Lite -> conditional Flash -> TTS warning + Victim reply."""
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
            "confirmed_scam": False,
            "model": MODELS["transcribe_live"] if not session.mock else f"{MODELS['transcribe_live']} (mock)",
        }
        session.lines.append(caller_line)
        await emit({"type": "call_line", "data": caller_line})

        # Stage 1: Cheap line risk check with Flash-Lite
        lite_res, lite_model = await check_line_with_flash_lite(session, text)
        risk_level = lite_res.get("risk_level", "safe")
        lite_category = lite_res.get("category", "normal")
        caller_line["risk_level"] = risk_level
        caller_line["category"] = lite_category

        await emit({
            "type": "line_risk",
            "data": {
                "line_id": caller_line["id"],
                "stage": "flash_lite",
                "risk_level": risk_level,
                "category": lite_category,
                "reason": lite_res.get("reason", ""),
                "model": lite_model,
            },
        })

        # Stage 2: Confirm ONLY risky/suspicious lines with Flash
        confirmed_scam = False
        if risk_level in ("suspicious", "high_risk"):
            conf_res, conf_model = await confirm_line_with_flash(session, text, lite_res)
            confirmed_scam = bool(conf_res.get("is_scam"))
            caller_line["confirmed_scam"] = confirmed_scam
            session.risk_events.append({
                "line_id": caller_line["id"],
                "caller_text": text,
                "lite": lite_res,
                "confirm": conf_res,
            })

            await emit({
                "type": "line_risk",
                "data": {
                    "line_id": caller_line["id"],
                    "stage": "flash_confirm",
                    "risk_level": "scam" if confirmed_scam else conf_res.get("severity", "warn"),
                    "is_scam": confirmed_scam,
                    "scam_type": conf_res.get("scam_type", ""),
                    "reason": conf_res.get("reason", ""),
                    "banner_title": conf_res.get("banner_title", ""),
                    "banner_body": conf_res.get("banner_body", ""),
                    "model": conf_model,
                },
            })

            if confirmed_scam:
                session.scam_alert_triggered = True
                spoken_text = conf_res.get("spoken_warning") or (
                    "Warning! Scam call detected. Police and banks never ask for your Singpass, O T P, or money. Hang up now!"
                )
                await emit({
                    "type": "scam_warning",
                    "data": {
                        "line_id": caller_line["id"],
                        "scam_type": conf_res.get("scam_type", "Impersonation Scam"),
                        "banner_title": conf_res.get("banner_title", "SCAM CALL DETECTED"),
                        "banner_body": conf_res.get(
                            "banner_body",
                            "Hang up immediately! Never share OTPs, Singpass, or transfer funds.",
                        ),
                        "spoken_warning": spoken_text,
                        "model_confirm": conf_model,
                        "model_tts": MODELS["tts"] if not session.mock else f"{MODELS['tts']} (mock)",
                    },
                })

                # Stage 3: Spoken TTS warning (non-blocking audio synthesis right after red banner appears)
                asyncio.create_task(_emit_spoken_warning(spoken_text, session.mock, emit))

        # Elderly victim ("Me — Auntie Mei") responds naturally
        reply_text, reply_model = await generate_elderly_victim_reply(
            session,
            text,
            scam_triggered=session.scam_alert_triggered,
            lite_category=lite_category,
        )
        me_line = {
            "id": session.next_id(),
            "speaker": "me",
            "speaker_label": "Me (Auntie Mei)",
            "text": reply_text,
            "risk_level": None,
            "confirmed_scam": False,
            "model": reply_model,
        }
        session.lines.append(me_line)
        await emit({"type": "call_line", "data": me_line})


async def _emit_spoken_warning(spoken_text: str, mock: bool, emit: EmitCallback) -> None:
    if mock:
        siren_b64 = base64.b64encode(generate_alert_siren_wav()).decode("ascii")
        await emit({
            "type": "warning_audio",
            "data": {
                "audio_b64": siren_b64,
                "mime": "audio/wav",
                "text": spoken_text,
                "use_browser_tts": True,
                "model": f"{MODELS['tts']} (mock + WebSpeech)",
            },
        })
        return

    try:
        wav_bytes = await synthesize_tts_wav(spoken_text)
        wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
        await emit({
            "type": "warning_audio",
            "data": {
                "audio_b64": wav_b64,
                "mime": "audio/wav",
                "text": spoken_text,
                "use_browser_tts": False,
                "model": MODELS["tts"],
            },
        })
    except Exception:
        siren_b64 = base64.b64encode(generate_alert_siren_wav()).decode("ascii")
        await emit({
            "type": "warning_audio",
            "data": {
                "audio_b64": siren_b64,
                "mime": "audio/wav",
                "text": spoken_text,
                "use_browser_tts": True,
                "model": f"{MODELS['tts']} (fallback chime + WebSpeech)",
            },
        })


def _mock_post_call(session: CallSession, model: str) -> dict[str, Any]:
    caller_lines = [l["text"] for l in session.lines if l["speaker"] == "caller"]
    joined = " ".join(caller_lines).lower()

    if not caller_lines:
        return {
            "outcome": "normal",
            "show_card": False,
            "headline": "Call Ended",
            "summary": "No caller speech recorded.",
            "model": f"{model} (mock)",
            "mock": True,
        }

    if session.scam_alert_triggered or any(
        k in joined for k in ["otp", "singpass", "money laundering", "arrest", "safe account", "warrant"]
    ):
        red_flags = []
        if any(k in joined for k in ["police", "spf", "inspector", "officer", "mas", "ica"]):
            red_flags.append("Impersonated a Singapore government / law-enforcement official")
        if any(k in joined for k in ["dbs", "ocbc", "uob", "posb", "bank"]):
            red_flags.append("Claimed urgent bank account compromise or freeze")
        if any(k in joined for k in ["arrest", "warrant", "money laundering", "jail", "criminal"]):
            red_flags.append("Used fear and immediate arrest threats to create panic")
        if any(k in joined for k in ["otp", "singpass", "pin", "transfer", "safe account", "paynow"]):
            red_flags.append("Attempted to harvest Singpass/OTP or redirect money")
        if not red_flags:
            red_flags.append("High-pressure social engineering tactics detected")

        return {
            "outcome": "scam",
            "show_card": True,
            "headline": "Scam Report Card — Blocked & Protected",
            "scam_type": "Official / Bank Impersonation Scam",
            "risk_score": 96,
            "summary": "The caller impersonated an authority figure and pressured Auntie Mei using threats or credential requests. ScamSlayer05 intervened with a live voice warning.",
            "red_flags": red_flags,
            "evidence_quotes": caller_lines[:3],
            "action_items": [
                "Do NOT call the number back or transfer any money.",
                "Call the 24/7 ScamShield Helpline at 1799 to verify or report.",
                "Block this number and alert a trusted family member.",
            ],
            "model": f"{model} (mock)",
            "mock": True,
        }

    is_official = any(
        l.get("category") == "official" for l in session.lines if l["speaker"] == "caller"
    ) or any(
        k in joined for k in ["appointment", "clinic", "hospital", "polyclinic", "tan tock seng", "singhealth", "outpatient", "reminder", "vaccination"]
    )

    if is_official:
        org = "Healthcare / Public Service Office"
        if "tan tock seng" in joined:
            org = "Tan Tock Seng Hospital Outpatient Clinic"
        elif "singhealth" in joined or "polyclinic" in joined:
            org = "SingHealth Polyclinic"
        elif "cpf" in joined:
            org = "CPF Board Service Line"

        return {
            "outcome": "official",
            "show_card": True,
            "headline": "Official Call Summary & Action Items",
            "organization": org,
            "risk_score": 8,
            "summary": "Routine administrative or healthcare reminder call. No OTP, password, or phone payment was requested.",
            "action_items": [
                "Check the appointment date, time, and clinic location mentioned in the call.",
                "Bring physical NRIC and Pioneer Generation / CHAS card on appointment day.",
                "Confirm details directly in the official HealthHub or Singpass app if unsure.",
            ],
            "red_flags": [],
            "evidence_quotes": caller_lines[:2],
            "model": f"{model} (mock)",
            "mock": True,
        }

    # Normal everyday call -> show nothing intrusive!
    return {
        "outcome": "normal",
        "show_card": False,
        "headline": "Normal Call Ended",
        "summary": "Everyday personal conversation — no report or summary card needed.",
        "risk_score": 2,
        "scam_type": "",
        "organization": "",
        "red_flags": [],
        "evidence_quotes": [],
        "action_items": [],
        "model": f"{model} (mock)",
        "mock": True,
    }


async def generate_post_call_result(session: CallSession) -> dict[str, Any]:
    """
    After the call:
    - 'scam'     -> Scam Report Card
    - 'official' -> Summary with Action Items
    - 'normal'   -> Nothing intrusive (show_card=False)
    """
    model = MODELS["verdict"]
    caller_lines = [l for l in session.lines if l["speaker"] == "caller"]
    if not caller_lines:
        return {
            "outcome": "normal",
            "show_card": False,
            "headline": "Call Ended",
            "summary": "No caller speech recorded.",
            "model": "skipped",
            "mock": session.mock,
        }

    if session.mock:
        await asyncio.sleep(0.4)
        return _mock_post_call(session, model)

    system = (
        "You are the post-call intelligence synthesizer for ScamSlayer05 in Singapore. "
        "Review the completed phone call transcript and classify `outcome` into EXACTLY ONE of:\n"
        "1. 'scam': The caller attempted a scam (impersonation, arrest/account threats, OTP/Singpass/money/remote-app request). "
        "Populate `scam_type`, `risk_score` (75-100), `headline`, `summary`, `red_flags` (2-4 items), `evidence_quotes` (1-3 exact caller quotes), "
        "and `action_items` (protective steps for an elderly Singaporean including calling 1799 ScamShield).\n"
        "2. 'official': A legitimate administrative, clinic, hospital, or public-service call with NO scam indicators (no OTP/money requests). "
        "Populate `organization`, `risk_score` (0-20), `headline`, `summary`, and concrete `action_items` (dates, items to bring, verifying via official app).\n"
        "3. 'normal': A casual family, friend, or everyday personal call. Set `outcome: 'normal'`, `risk_score` (0-10), and empty arrays."
    )
    prompt = (
        f"Caller ID: {session.caller}\n"
        f"Live scam alert triggered during call: {session.scam_alert_triggered}\n"
        f"Risk events: {session.risk_events}\n\n"
        f"Transcript:\n{session.transcript_text()}"
    )
    try:
        res, used_model = await generate_json(model, system, prompt, POST_CALL_SCHEMA, timeout=25.0)
        outcome = res.get("outcome", "normal")
        if session.scam_alert_triggered and outcome == "normal":
            outcome = "scam"
        return {
            "outcome": outcome,
            "show_card": outcome in ("scam", "official"),
            "headline": res.get("headline", "Call Review"),
            "summary": res.get("summary", ""),
            "risk_score": max(0, min(100, int(res.get("risk_score", 50)))),
            "scam_type": res.get("scam_type", ""),
            "organization": res.get("organization", ""),
            "red_flags": res.get("red_flags", []),
            "evidence_quotes": res.get("evidence_quotes", []),
            "action_items": res.get("action_items", []),
            "model": used_model,
            "mock": False,
        }
    except Exception:
        return _mock_post_call(session, model)
