import asyncio
import re
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

from config import MODELS, resolve_mock_mode
from gemini_client import generate_json, run_link_agent
from scenarios import DEMO_CONTACTS, KNOWN_ENTITIES

URL_REGEX = re.compile(r"(https?://[^\s<>\"']+|www\.[^\s<>\"']+)", re.IGNORECASE)
BARE_DOMAIN_REGEX = re.compile(
    r"\b([a-z0-9][a-z0-9-]{1,62}\.(?:com|net|org|sg|xyz|top|click|vip|co|io|info|shop|site)(?:/[^\s]*)?)\b",
    re.IGNORECASE,
)
OBFUSCATED_INSTRUCTION_PHRASES = (
    "copy paste",
    "copy-paste",
    "copy and paste",
    "paste this in your browser",
    "in your browser",
    "open your browser",
    "go to this website",
    "visit this website",
    "type this in",
    "add a .com",
    "add .com",
    "add a .sg",
    "add .sg",
    "dot com",
    "dot sg",
    "complete your details",
    "enter your details",
)

UpdateCallback = Callable[[dict[str, Any]], Awaitable[None]]

TILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["safe", "caution", "suspicious", "scam"]},
        "score": {"type": "integer"},
        "summary": {"type": "string"},
    },
    "required": ["status", "score", "summary"],
}

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "level": {"type": "string", "enum": ["Safe", "Caution", "Suspicious", "Scam"]},
        "status": {"type": "string", "enum": ["safe", "caution", "suspicious", "scam"]},
        "risk_score": {"type": "integer"},
        "headline": {"type": "string"},
        "reason": {"type": "string"},
        "advice": {"type": "string"},
    },
    "required": ["level", "status", "risk_score", "headline", "reason", "advice"],
}


def extract_urls(text: str) -> list[str]:
    found = [raw.rstrip(".,;:!?)") for raw in URL_REGEX.findall(text or "")]
    for m in BARE_DOMAIN_REGEX.findall(text or ""):
        if not any(m.lower() in u.lower() for u in found):
            found.append(m.rstrip(".,;:!?)"))
    return found


def detect_obfuscated_link_instructions(text: str) -> dict[str, Any]:
    """
    Detects messages that evade URL filters by giving manual browser instructions
    like 'Copy paste this in your browser: This-is-not-scam Add a .com at the end'.
    """
    raw = text or ""
    lower = raw.lower()
    matched_phrases = [p for p in OBFUSCATED_INSTRUCTION_PHRASES if p in lower]

    # Try reconstructing split domains like "This-is-not-scam Add a .com" or "foo dot com"
    reconstructed: list[str] = []
    split_match = re.search(
        r"([a-z0-9][a-z0-9-]{2,50})\s+(?:add\s+(?:a\s+)?|with\s+)?(\.[a-z]{2,6}|dot\s+[a-z]{2,6})",
        raw,
        re.IGNORECASE,
    )
    if split_match:
        host_part = split_match.group(1).strip("-").lower()
        tld_part = split_match.group(2).lower().replace("dot ", ".").replace(" ", "")
        if not tld_part.startswith("."):
            tld_part = "." + tld_part
        reconstructed.append(f"https://{host_part}{tld_part}")

    has_instruction = bool(matched_phrases or reconstructed)
    return {
        "has_instruction": has_instruction,
        "phrases": matched_phrases,
        "reconstructed_urls": reconstructed,
    }


def _normalize_phone(val: str) -> str:
    digits = re.sub(r"\D", "", val or "")
    if digits.startswith("65") and len(digits) == 10:
        return digits[2:]
    return digits


def lookup_sender_identity(sender: str) -> dict[str, Any]:
    """Classify sender into saved_contact, known_entity, or unknown."""
    s_clean = (sender or "").strip().lower()
    s_digits = _normalize_phone(sender)

    for c in DEMO_CONTACTS:
        if s_clean == c["name"].lower():
            return {"kind": "saved_contact", "contact": c, "entity": None}
        c_digits = _normalize_phone(c["phone"])
        if s_digits and c_digits and s_digits == c_digits:
            return {"kind": "saved_contact", "contact": c, "entity": None}

    if s_clean in KNOWN_ENTITIES:
        return {"kind": "known_entity", "contact": None, "entity": KNOWN_ENTITIES[s_clean]}

    return {"kind": "unknown", "contact": None, "entity": None}


def _mock_sender_check(sender: str, text: str, identity: dict[str, Any]) -> dict[str, Any]:
    if identity["kind"] == "saved_contact":
        c = identity["contact"]
        return {
            "tile": "impersonation",
            "title": "Sender Check",
            "status": "safe",
            "score": 8,
            "summary": f"Matches saved contact {c['name']} ({c['relation']}).",
        }
    if identity["kind"] == "known_entity":
        ent = identity["entity"]
        return {
            "tile": "impersonation",
            "title": "Sender Check",
            "status": "safe",
            "score": 16,
            "summary": f"Matches known official sender ID ({ent}) — lower baseline risk.",
        }

    t_lower = text.lower()
    s_lower = sender.lower()
    brands = ["dbs", "posb", "ocbc", "uob", "gov.sg", "spf", "police", "mas", "iras", "cpf", "singpost", "singpass"]
    mentioned = [b for b in brands if b in t_lower or b in s_lower]
    asks_action = any(k in t_lower for k in ["otp", "singpass", "http", "www.", "browser", ".com", "verify", "suspend", "arrest", "transfer"])

    if mentioned and asks_action:
        b_str = ", ".join(dict.fromkeys(b.upper() for b in mentioned))
        return {
            "tile": "impersonation",
            "title": "Sender Check",
            "status": "scam",
            "score": 85,
            "summary": f"Unknown sender '{sender}' impersonating {b_str}.",
        }

    return {
        "tile": "impersonation",
        "title": "Sender Check",
        "status": "caution",
        "score": 32,
        "summary": f"Unknown number '{sender}' — starts slightly suspicious, though it could be a friend on a new number.",
    }


def _mock_patterns(text: str, identity: dict[str, Any], obf: dict[str, Any]) -> dict[str, Any]:
    lower = text.lower()
    has_threat = any(k in lower for k in ["urgent", "suspended", "blocked", "24 hours", "immediately", "arrest", "warrant", "fine", "freeze"])
    has_creds = any(k in lower for k in ["otp", "pin", "password", "singpass", "verify", "bank details", "card", "complete your details"])
    has_money = any(k in lower for k in ["owe", "$", "sgd", "paynow", "transfer", "pay", "fee", "cab", "customs", "parcel"])
    has_url = bool(extract_urls(text))

    if obf["has_instruction"]:
        return {
            "tile": "patterns",
            "title": "Message Patterns",
            "status": "scam" if (has_money or has_creds or has_threat) else "suspicious",
            "score": 84 if (has_money or has_creds) else 68,
            "summary": "Gives manual browser/website instructions designed to bypass link filters.",
        }
    if (has_threat and (has_creds or has_url)) or (has_creds and has_url):
        return {"tile": "patterns", "title": "Message Patterns", "status": "scam", "score": 90, "summary": "Urgent threat combined with credential or link lure."}
    if has_creds or has_threat:
        return {"tile": "patterns", "title": "Message Patterns", "status": "suspicious", "score": 72, "summary": "Uses urgency or asks for sensitive account details."}
    if has_money and identity["kind"] == "saved_contact":
        return {"tile": "patterns", "title": "Message Patterns", "status": "safe", "score": 12, "summary": "Casual small-amount reminder from a saved contact."}
    if has_money and identity["kind"] == "unknown":
        return {"tile": "patterns", "title": "Message Patterns", "status": "suspicious", "score": 65, "summary": "Money request from an unknown sender."}
    if identity["kind"] == "unknown":
        return {"tile": "patterns", "title": "Message Patterns", "status": "caution", "score": 30, "summary": "Everyday wording, but sender is unverified."}
    return {"tile": "patterns", "title": "Message Patterns", "status": "safe", "score": 10, "summary": "Normal message with no pressure tactics."}


def _mock_links(urls: list[str], obf: dict[str, Any]) -> dict[str, Any]:
    if obf["has_instruction"]:
        hint = ", ".join(obf["reconstructed_urls"]) if obf["reconstructed_urls"] else "disguised browser instruction"
        return {
            "tile": "links",
            "title": "Link & Instructions Check",
            "status": "scam",
            "score": 94,
            "summary": f"Evasive website instruction detected ({hint}) — scammers split URLs to dodge filters.",
            "urls": urls + obf["reconstructed_urls"],
        }

    trusted_domains = ("gov.sg", "dbs.com.sg", "ocbc.com", "uob.com.sg", "singpost.com", "singpass.gov.sg")
    suspicious_tlds = (".xyz", ".top", ".icu", ".click", ".vip", ".cc", ".tk", ".shop", ".buzz")
    shorteners = ("bit.ly", "tinyurl.com", "t.co", "rb.gy", "is.gd", "cutt.ly")

    flagged = []
    for u in urls:
        parsed = urlparse(u if u.startswith("http") else f"https://{u}")
        host = (parsed.hostname or "").lower()
        if any(host == d or host.endswith("." + d) for d in trusted_domains):
            continue
        if any(host == s or host.endswith("." + s) for s in shorteners):
            flagged.append(f"{host} hides its real destination")
        elif host.endswith(suspicious_tlds) or "-" in host:
            flagged.append(f"{host} is a suspicious/lookalike domain")
        else:
            flagged.append(f"{host} is an unverified external domain")

    if flagged:
        return {"tile": "links", "title": "Link & Instructions Check", "status": "scam", "score": 92, "summary": "; ".join(flagged) + ".", "urls": urls}
    return {"tile": "links", "title": "Link & Instructions Check", "status": "safe", "score": 10, "summary": "Verified official domain.", "urls": urls}


def _mock_verdict(sender: str, identity: dict[str, Any], tiles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    active_scores = [t.get("score", 0) for t in tiles.values() if t["status"] != "skipped"]
    peak = max(active_scores) if active_scores else 10
    statuses = [t["status"] for t in tiles.values() if t["status"] != "skipped"]

    if "scam" in statuses or peak >= 80:
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": "Scam",
            "status": "scam",
            "risk_score": max(85, min(98, peak)),
            "headline": "Likely scam SMS",
            "reason": "Disguised website instruction, phishing link, or impersonation detected.",
            "advice": "Do not open or type any website from this message. Delete it or verify by calling directly.",
        }
    if "suspicious" in statuses or peak >= 55:
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": "Suspicious",
            "status": "suspicious",
            "risk_score": max(55, min(79, peak)),
            "headline": "Suspicious message",
            "reason": f"Unknown sender ({sender}) asking for money or account action.",
            "advice": "Confirm who this is by calling them on their saved number first.",
        }
    if "caution" in statuses or peak >= 26:
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": "Caution",
            "status": "caution",
            "risk_score": max(28, min(50, peak)),
            "headline": "Use caution",
            "reason": "Unknown number — could be a friend on a new phone, so verify first.",
            "advice": "Double-check who sent this before sharing personal info or money.",
        }
    who = identity["contact"]["name"] if identity["contact"] else (identity["entity"] or sender)
    return {
        "tile": "verdict",
        "title": "Final Verdict",
        "level": "Safe",
        "status": "safe",
        "risk_score": min(22, peak),
        "headline": "Safe message",
        "reason": f"From trusted sender ({who}) with no scam indicators.",
        "advice": "Looks safe. Still never share OTPs or passwords over SMS.",
    }


async def check_sender_impersonation(sender: str, text: str, identity: dict[str, Any], mock: bool) -> dict[str, Any]:
    if mock:
        await asyncio.sleep(0.22)
        return _mock_sender_check(sender, text, identity)

    if identity["kind"] == "saved_contact":
        id_note = f"SAVED CONTACT: {identity['contact']['name']} ({identity['contact']['relation']})"
    elif identity["kind"] == "known_entity":
        id_note = f"KNOWN VERIFIED ENTITY SENDER ID: {identity['entity']} (less suspicious baseline)"
    else:
        id_note = "UNKNOWN NUMBER / UNSAVED SENDER (starts slightly suspicious ~30, though could be a friend on a new number)"

    system = (
        "You are Layer 1 (Sender Check) of ScamSlayer05. Score sender risk 0-100 and status ('safe'|'caution'|'suspicious'|'scam'):\n"
        "- Saved contact -> 'safe' (5-15) unless asking for OTP/phishing.\n"
        "- Known official bank/entity sender ID -> 'safe' (10-20) unless message itself is malicious.\n"
        "- Unknown number with normal/friend-like text -> 'caution' (28-40) because unknown numbers are already slightly suspicious.\n"
        "- Unknown number impersonating a bank/police/gov agency -> 'scam' (80-95).\n"
        "Keep summary to 1 concise sentence."
    )
    try:
        res, _ = await generate_json(
            MODELS["flash_lite"],
            system,
            f"Sender: {sender}\nIdentity lookup: {id_note}\nSMS: {text}",
            TILE_SCHEMA,
        )
        return {
            "tile": "impersonation",
            "title": "Sender Check",
            "status": res.get("status", "caution"),
            "score": max(0, min(100, int(res.get("score", 30)))),
            "summary": res.get("summary", ""),
        }
    except Exception:
        return _mock_sender_check(sender, text, identity)


async def check_text_patterns(sender: str, text: str, identity: dict[str, Any], obf: dict[str, Any], mock: bool) -> dict[str, Any]:
    if mock:
        await asyncio.sleep(0.32)
        return _mock_patterns(text, identity, obf)

    id_note = (
        f"Saved contact ({identity['contact']['name']})"
        if identity["contact"]
        else f"Known entity ({identity['entity']})"
        if identity["entity"]
        else "Unknown number"
    )
    system = (
        "You are Layer 2 (Message Patterns) of ScamSlayer05. Score content risk 0-100 and status ('safe'|'caution'|'suspicious'|'scam'):\n"
        "- Watch carefully for FILTER-EVASION instructions even when there is no clickable link: e.g. 'copy paste this in your browser', "
        "'add a .com at the end', 'go to this website and complete your details' -> 'scam' (80-95)!\n"
        "- Money request ($5/$15) from a SAVED contact -> 'safe' (10-20). Same money request from an UNKNOWN number -> 'suspicious' (60-75).\n"
        "- Harmless chat from an unknown number -> 'caution' (25-38, could be a friend on a new number).\n"
        "Keep summary to 1 concise sentence."
    )
    try:
        res, _ = await generate_json(
            MODELS["flash_lite"],
            system,
            f"Sender: {sender} ({id_note})\nSMS: {text}\nObfuscated instruction hint: {obf}",
            TILE_SCHEMA,
        )
        return {
            "tile": "patterns",
            "title": "Message Patterns",
            "status": res.get("status", "caution"),
            "score": max(0, min(100, int(res.get("score", 35)))),
            "summary": res.get("summary", ""),
        }
    except Exception:
        return _mock_patterns(text, identity, obf)


async def check_links(urls: list[str], obf: dict[str, Any], text: str, mock: bool) -> dict[str, Any]:
    all_urls = list(dict.fromkeys(urls + obf["reconstructed_urls"]))
    if not all_urls and not obf["has_instruction"]:
        return {
            "tile": "links",
            "title": "Link & Instructions Check",
            "status": "skipped",
            "score": 0,
            "summary": "No link or website instructions found.",
            "urls": [],
        }

    if mock:
        await asyncio.sleep(0.45)
        return _mock_links(urls, obf)

    # If obfuscated browser instructions are present, flag clearly AND analyze reconstructed URL with managed agent
    try:
        target_urls = all_urls or ["(obfuscated browser instruction in SMS)"]
        res = await run_link_agent(target_urls, text)
        raw_status = res.get("status", "danger")
        status_map = {"safe": "safe", "warn": "caution", "danger": "scam"}
        mapped = "scam" if obf["has_instruction"] else status_map.get(raw_status, "suspicious")
        score = 94 if mapped == "scam" else (65 if mapped == "suspicious" else (35 if mapped == "caution" else 10))
        return {
            "tile": "links",
            "title": "Link & Instructions Check",
            "status": mapped,
            "score": score,
            "summary": res.get("summary", "Suspicious website or browser instruction detected."),
            "urls": all_urls,
        }
    except Exception:
        return _mock_links(urls, obf)


async def compute_final_verdict(
    sender: str,
    text: str,
    identity: dict[str, Any],
    tiles: dict[str, dict[str, Any]],
    mock: bool,
) -> dict[str, Any]:
    if mock:
        await asyncio.sleep(0.22)
        return _mock_verdict(sender, identity, tiles)

    id_note = (
        f"Saved contact: {identity['contact']['name']} ({identity['contact']['relation']})"
        if identity["contact"]
        else f"Known official entity: {identity['entity']}"
        if identity["entity"]
        else "Unknown number (not in saved contacts)"
    )
    system = (
        "You are ScamSlayer05's final SMS verdict synthesizer. Rate on the 4-level scale:\n"
        "- Safe (0-25): saved contact or known bank with benign content.\n"
        "- Caution (26-50): unknown number with benign/unclear text (could be a friend on a new number).\n"
        "- Suspicious (51-79): unknown number asking for money or personal info.\n"
        "- Scam (80-100): phishing link, disguised/split URL instructions ('copy paste in browser', 'add .com'), "
        "instructions to complete details on an unverified site, or fake bank/gov impersonation.\n"
        "Return short headline (2-4 words), one-line reason (max 14 words), and 1-sentence practical advice."
    )
    try:
        res, _ = await generate_json(
            MODELS["verdict"],
            system,
            f"Sender: {sender} ({id_note})\nSMS: {text}\nLayer checks: {tiles}",
            VERDICT_SCHEMA,
        )
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": res.get("level", "Caution"),
            "status": res.get("status", "caution"),
            "risk_score": max(0, min(100, int(res.get("risk_score", 40)))),
            "headline": res.get("headline", "Use caution"),
            "reason": res.get("reason", "Review sender before acting."),
            "advice": res.get("advice", "Verify directly before clicking or sending money."),
        }
    except Exception:
        return _mock_verdict(sender, identity, tiles)


async def analyze_sms(
    sender: str,
    text: str,
    force_mock: bool = False,
    on_update: UpdateCallback | None = None,
) -> dict[str, Any]:
    """Run layered checks (Sender -> Patterns -> Link/Instructions -> Verdict) and stream live meter updates."""
    mock = resolve_mock_mode(force_mock=force_mock)
    identity = lookup_sender_identity(sender)
    urls = extract_urls(text)
    obf = detect_obfuscated_link_instructions(text)

    async def _run_and_emit(coro: Awaitable[dict[str, Any]]) -> dict[str, Any]:
        result = await coro
        if on_update:
            await on_update({"type": "sms_tile", "data": result})
        return result

    i_res, p_res, l_res = await asyncio.gather(
        _run_and_emit(check_sender_impersonation(sender, text, identity, mock=mock)),
        _run_and_emit(check_text_patterns(sender, text, identity, obf, mock=mock)),
        _run_and_emit(check_links(urls, obf, text, mock=mock)),
    )

    tiles = {"impersonation": i_res, "patterns": p_res, "links": l_res}
    verdict = await compute_final_verdict(sender, text, identity, tiles, mock=mock)
    if on_update:
        await on_update({"type": "sms_tile", "data": verdict})

    return {
        "sender": sender,
        "text": text,
        "known_contact": identity["contact"],
        "known_entity": identity["entity"],
        "urls": list(dict.fromkeys(urls + obf["reconstructed_urls"])),
        "mock": mock,
        "tiles": {**tiles, "verdict": verdict},
    }
