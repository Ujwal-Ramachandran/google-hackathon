import asyncio
import re
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

from config import MODELS, resolve_mock_mode
from gemini_client import generate_json, run_link_agent
from scenarios import DEMO_CONTACTS

URL_REGEX = re.compile(r"(https?://[^\s<>\"']+|www\.[^\s<>\"']+)", re.IGNORECASE)

UpdateCallback = Callable[[dict[str, Any]], Awaitable[None]]

TILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["safe", "caution", "suspicious", "scam"]},
        "summary": {"type": "string"},
    },
    "required": ["status", "summary"],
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
    return [raw.rstrip(".,;:!?)") for raw in URL_REGEX.findall(text or "")]


def _normalize_phone(val: str) -> str:
    digits = re.sub(r"\D", "", val or "")
    if digits.startswith("65") and len(digits) == 10:
        return digits[2:]
    return digits


def lookup_contact(sender: str) -> dict[str, str] | None:
    """Check if sender matches our saved demo contacts by name or phone number."""
    s_clean = (sender or "").strip().lower()
    s_digits = _normalize_phone(sender)
    for c in DEMO_CONTACTS:
        if s_clean == c["name"].lower():
            return c
        c_digits = _normalize_phone(c["phone"])
        if s_digits and c_digits and s_digits == c_digits:
            return c
    return None


def _mock_patterns(text: str, known_contact: dict[str, str] | None) -> dict[str, Any]:
    lower = text.lower()
    has_threat = any(k in lower for k in ["urgent", "suspended", "blocked", "24 hours", "immediately", "arrest", "warrant", "fine", "freeze", "frozen"])
    has_creds = any(k in lower for k in ["otp", "pin", "password", "singpass", "verify", "bank details", "card"])
    has_money = any(k in lower for k in ["owe", "$", "sgd", "paynow", "transfer", "pay", "fee", "customs", "parcel", "refund", "prize"])
    has_url = bool(extract_urls(text))

    if (has_threat and (has_creds or has_url)) or (has_creds and has_url):
        status, summary = "scam", "Urgent threat combined with credential or link lure."
    elif has_creds or has_threat:
        status, summary = "suspicious", "Uses urgency or asks for sensitive account details."
    elif has_money and known_contact:
        status, summary = "safe", "Casual payment mention from a known contact."
    elif has_money:
        status, summary = "suspicious", "Money request from an unverified sender."
    else:
        status, summary = "safe", "Normal everyday phrasing with no pressure tactics."

    return {"tile": "patterns", "title": "Message Patterns", "status": status, "summary": summary}


def _mock_impersonation(sender: str, text: str, known_contact: dict[str, str] | None) -> dict[str, Any]:
    if known_contact:
        return {
            "tile": "impersonation",
            "title": "Sender Check",
            "status": "safe",
            "summary": f"Matches saved contact {known_contact['name']} ({known_contact['relation']}).",
        }

    s_lower = sender.lower().strip()
    t_lower = text.lower()
    official_brands = [
        "dbs", "posb", "ocbc", "uob", "gov.sg", "spf", "police",
        "mas", "iras", "cpf", "moh", "ica", "singpost", "singpass", "lta",
    ]
    mentions_brand = [b for b in official_brands if b in t_lower or b in s_lower]
    asks_sensitive = any(k in t_lower for k in ["otp", "singpass", "http", "www.", "pay", "transfer", "verify", "suspend", "arrest", "fee"])

    if mentions_brand and asks_sensitive:
        brands = ", ".join(dict.fromkeys(b.upper() for b in mentions_brand))
        status = "scam"
        summary = f"Unverified sender '{sender}' impersonating {brands} while requesting action."
    elif mentions_brand:
        brands = ", ".join(dict.fromkeys(b.upper() for b in mentions_brand))
        status = "caution"
        summary = f"Mentions {brands} from an unsaved sender — verify in official app."
    else:
        status = "caution"
        summary = f"Unknown sender '{sender}' — not in your saved contacts."

    return {"tile": "impersonation", "title": "Sender Check", "status": status, "summary": summary}


def _mock_links(urls: list[str]) -> dict[str, Any]:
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
            flagged.append(f"{host} is a lookalike phishing domain")
        else:
            flagged.append(f"{host} is an unverified domain")

    if flagged:
        return {"tile": "links", "title": "Link Check", "status": "scam", "summary": "; ".join(flagged) + ".", "urls": urls}
    return {"tile": "links", "title": "Link Check", "status": "safe", "summary": "Verified official Singapore domain.", "urls": urls}


def _mock_verdict(sender: str, text: str, known_contact: dict[str, str] | None, tiles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    statuses = [t["status"] for t in tiles.values() if t["status"] != "skipped"]
    lower = text.lower()
    asks_money = any(k in lower for k in ["owe", "$", "paynow", "transfer", "pay", "fee"])

    if "scam" in statuses:
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": "Scam",
            "status": "scam",
            "risk_score": 95,
            "headline": "Likely scam SMS",
            "reason": "Impersonation or phishing link detected — do not tap or reply.",
            "advice": "Delete this message immediately and call 1799 ScamShield if unsure.",
        }
    if "suspicious" in statuses or (not known_contact and asks_money):
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": "Suspicious",
            "status": "suspicious",
            "risk_score": 65,
            "headline": "Suspicious message",
            "reason": f"Unknown sender ({sender}) asking for money or sensitive action.",
            "advice": "Verify who this is by calling your contact on their saved number first.",
        }
    if "caution" in statuses:
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": "Caution",
            "status": "caution",
            "risk_score": 35,
            "headline": "Use caution",
            "reason": "Sender is not in your saved contacts.",
            "advice": "Confirm who sent this before replying or sharing personal information.",
        }
    return {
        "tile": "verdict",
        "title": "Final Verdict",
        "level": "Safe",
        "status": "safe",
        "risk_score": 8,
        "headline": "Safe message",
        "reason": f"From saved contact {known_contact['name']}." if known_contact else "No scam indicators detected.",
        "advice": "Looks normal. Never share bank OTPs or Singpass codes over SMS.",
    }


async def check_text_patterns(sender: str, text: str, known_contact: dict[str, str] | None, mock: bool) -> dict[str, Any]:
    if mock:
        await asyncio.sleep(0.25)
        return _mock_patterns(text, known_contact)

    contact_note = f"Saved contact: {known_contact['name']} ({known_contact['relation']})" if known_contact else "Unknown sender (NOT in contacts)"
    system = (
        "You are a Singapore SMS scam pattern checker. Rate message content on a 4-level scale: "
        "'safe', 'caution', 'suspicious', or 'scam'. "
        "Note: A casual small-money reminder (like '$15 for lunch') from a SAVED contact is 'safe'; "
        "the same money request from an UNKNOWN sender is 'suspicious'; "
        "urgency/threats/OTP/Singpass/phishing links are 'scam'. Keep summary to 1 short sentence."
    )
    try:
        res, _ = await generate_json(
            MODELS["flash_lite"],
            system,
            f"Sender: {sender} ({contact_note})\nSMS: {text}",
            TILE_SCHEMA,
        )
        return {"tile": "patterns", "title": "Message Patterns", "status": res.get("status", "caution"), "summary": res.get("summary", "")}
    except Exception:
        return _mock_patterns(text, known_contact)


async def check_sender_impersonation(sender: str, text: str, known_contact: dict[str, str] | None, mock: bool) -> dict[str, Any]:
    if mock:
        await asyncio.sleep(0.32)
        return _mock_impersonation(sender, text, known_contact)

    contact_note = f"MATCHES saved contact {known_contact['name']} ({known_contact['relation']})" if known_contact else "NOT in saved contacts (unknown sender)"
    system = (
        "You are a Singapore SMS sender identity checker. Rate sender trustworthiness as 'safe', 'caution', 'suspicious', or 'scam'.\n"
        "- If sender matches a saved contact and isn't asking for OTP/Singpass/phishing links -> 'safe'.\n"
        "- If unknown sender sends casual chat -> 'caution'.\n"
        "- If unknown sender asks for money/PayNow without proof -> 'suspicious'.\n"
        "- If sender impersonates a Singapore bank (DBS/OCBC/UOB/POSB), gov.sg, SPF, MAS, Singpass, or SingPost and asks for links, OTPs, or payment -> 'scam'.\n"
        "Keep summary to 1 short sentence."
    )
    try:
        res, _ = await generate_json(
            MODELS["flash_lite"],
            system,
            f"Sender: {sender}\nContact lookup: {contact_note}\nSMS: {text}",
            TILE_SCHEMA,
        )
        return {"tile": "impersonation", "title": "Sender Check", "status": res.get("status", "caution"), "summary": res.get("summary", "")}
    except Exception:
        return _mock_impersonation(sender, text, known_contact)


async def check_links(urls: list[str], text: str, mock: bool) -> dict[str, Any]:
    if not urls:
        return {"tile": "links", "title": "Link Check", "status": "skipped", "summary": "No link in message.", "urls": []}

    if mock:
        await asyncio.sleep(0.45)
        return _mock_links(urls)

    try:
        res = await run_link_agent(urls, text)
        raw_status = res.get("status", "suspicious")
        status_map = {"safe": "safe", "warn": "caution", "danger": "scam"}
        return {
            "tile": "links",
            "title": "Link Check",
            "status": status_map.get(raw_status, "suspicious"),
            "summary": res.get("summary", "Link analyzed."),
            "urls": urls,
        }
    except Exception:
        return _mock_links(urls)


async def compute_final_verdict(
    sender: str,
    text: str,
    known_contact: dict[str, str] | None,
    tiles: dict[str, dict[str, Any]],
    mock: bool,
) -> dict[str, Any]:
    if mock:
        await asyncio.sleep(0.25)
        return _mock_verdict(sender, text, known_contact, tiles)

    contact_note = f"Saved contact: {known_contact['name']} ({known_contact['relation']})" if known_contact else "Unknown sender (NOT in saved contacts)"
    system = (
        "You are ScamSlayer05's final SMS verdict synthesizer for Singapore seniors. "
        "Rate on the exact 4-level scale:\n"
        "- Safe (status='safe', score 0-25): e.g. saved contact ('Ah Kow') casually asking for $15 or normal family chat.\n"
        "- Caution (status='caution', score 26-50): unknown sender with benign or slightly unclear message.\n"
        "- Suspicious (status='suspicious', score 51-79): unknown number asking for money/PayNow (e.g. 'you owe me $15') or unverified claim.\n"
        "- Scam (status='scam', score 80-100): official-sounding sender (bank/gov/SPF/SingPost) asking for links, OTPs, Singpass, or payment.\n"
        "Return short headline (2-4 words), one-line reason (max 14 words), and simple 1-sentence advice."
    )
    try:
        res, _ = await generate_json(
            MODELS["verdict"],
            system,
            f"Sender: {sender} ({contact_note})\nSMS: {text}\nChecks: {tiles}",
            VERDICT_SCHEMA,
        )
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "level": res.get("level", "Caution"),
            "status": res.get("status", "caution"),
            "risk_score": max(0, min(100, int(res.get("risk_score", 40)))),
            "headline": res.get("headline", "Check carefully"),
            "reason": res.get("reason", "Review sender before acting."),
            "advice": res.get("advice", "Verify via official app or call 1799."),
        }
    except Exception:
        return _mock_verdict(sender, text, known_contact, tiles)


async def analyze_sms(
    sender: str,
    text: str,
    force_mock: bool = False,
    on_update: UpdateCallback | None = None,
) -> dict[str, Any]:
    """Run parallel checks with saved-contact awareness and 4-level suspicion scale."""
    mock = resolve_mock_mode(force_mock=force_mock)
    known_contact = lookup_contact(sender)
    urls = extract_urls(text)

    async def _run_and_emit(coro: Awaitable[dict[str, Any]]) -> dict[str, Any]:
        result = await coro
        if on_update:
            await on_update({"type": "sms_tile", "data": result})
        return result

    p_res, i_res, l_res = await asyncio.gather(
        _run_and_emit(check_text_patterns(sender, text, known_contact, mock=mock)),
        _run_and_emit(check_sender_impersonation(sender, text, known_contact, mock=mock)),
        _run_and_emit(check_links(urls, text, mock=mock)),
    )

    tiles = {"patterns": p_res, "impersonation": i_res, "links": l_res}
    verdict = await compute_final_verdict(sender, text, known_contact, tiles, mock=mock)
    if on_update:
        await on_update({"type": "sms_tile", "data": verdict})

    return {
        "sender": sender,
        "text": text,
        "known_contact": known_contact,
        "urls": urls,
        "mock": mock,
        "tiles": {**tiles, "verdict": verdict},
    }
