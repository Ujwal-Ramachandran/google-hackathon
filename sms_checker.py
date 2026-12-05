import asyncio
import re
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

from config import MODELS, resolve_mock_mode
from gemini_client import generate_json, run_link_agent

URL_REGEX = re.compile(r"(https?://[^\s<>\"']+|www\.[^\s<>\"']+)", re.IGNORECASE)

UpdateCallback = Callable[[dict[str, Any]], Awaitable[None]]

TILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["safe", "warn", "danger"]},
        "summary": {"type": "string"},
    },
    "required": ["status", "summary"],
}

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["SCAM", "SUSPICIOUS", "SAFE"]},
        "status": {"type": "string", "enum": ["danger", "warn", "safe"]},
        "risk_score": {"type": "integer"},
        "headline": {"type": "string"},
        "advice": {"type": "string"},
    },
    "required": ["verdict", "status", "risk_score", "headline", "advice"],
}


def extract_urls(text: str) -> list[str]:
    cleaned = []
    for raw in URL_REGEX.findall(text or ""):
        cleaned.append(raw.rstrip(".,;:!?)"))
    return cleaned


def _mock_patterns(text: str, model: str) -> dict[str, Any]:
    lower = text.lower()
    red_flags = []
    if any(k in lower for k in ["urgent", "suspended", "blocked", "24 hours", "immediately", "arrest", "warrant", "fine", "freeze", "frozen", "police"]):
        red_flags.append("artificial urgency or legal threat")
    if any(k in lower for k in ["otp", "pin", "password", "singpass", "verify", "confirm", "bank details", "card", "paynow", "transfer"]):
        red_flags.append("credential or payment harvesting lure")
    if any(k in lower for k in ["parcel", "customs", "unpaid", "refund", "prize", "won", "cashback", "subsidy", "payout"]):
        red_flags.append("parcel/refund/payout bait")

    if len(red_flags) >= 2:
        status, summary = "danger", "High-risk scam language: " + ", ".join(red_flags) + "."
    elif len(red_flags) == 1:
        status, summary = "warn", "Suspicious phrasing detected: " + red_flags[0] + "."
    else:
        status, summary = "safe", "No common scam pressure, threat, or OTP lure patterns detected."

    return {
        "tile": "patterns",
        "title": "Scam Patterns",
        "status": status,
        "summary": summary,
        "model": f"{model} (mock)",
        "mock": True,
    }


def _mock_impersonation(sender: str, text: str, model: str) -> dict[str, Any]:
    s_lower = sender.lower().strip()
    t_lower = text.lower()
    official_brands = [
        "dbs", "posb", "ocbc", "uob", "paynow",
        "gov.sg", "spf", "police", "mas", "iras", "cpf", "moh", "ica",
        "singpost", "singpass", "singtel", "starhub", "lta",
    ]
    mentions_brand = [b for b in official_brands if b in t_lower or b in s_lower]
    compact_sender = re.sub(r"[\s-]", "", sender)
    looks_like_phone = bool(re.match(r"^\+?\d{7,15}$", compact_sender))
    looks_like_spoof = any(x in s_lower for x in ["alert", "verify", "gov-sg", "dbs-", "spf-", "singpost-", "notice"])

    if mentions_brand and s_lower == "gov.sg" and not any(k in t_lower for k in ["http://", ".xyz", ".top", "otp"]):
        status = "safe"
        summary = "Matches official gov.sg sender format with no spoofing indicators."
    elif mentions_brand and (looks_like_phone or looks_like_spoof or s_lower != "gov.sg"):
        status = "danger" if (looks_like_phone or looks_like_spoof) else "warn"
        brands = ", ".join(dict.fromkeys(b.upper() for b in mentions_brand))
        summary = f"Sender '{sender}' claims {brands} identity — official agencies use registered SMS IDs (e.g. gov.sg), not random numbers."
    else:
        status = "safe"
        summary = f"No Singapore government agency or bank impersonation detected for '{sender}'."

    return {
        "tile": "impersonation",
        "title": "Impersonation",
        "status": status,
        "summary": summary,
        "model": f"{model} (mock)",
        "mock": True,
    }


def _mock_links(urls: list[str], model: str) -> dict[str, Any]:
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
            flagged.append(f"{host} (shortened link hides real destination)")
        elif host.endswith(suspicious_tlds) or "-" in host:
            flagged.append(f"{host} (lookalike phishing domain)")
        else:
            flagged.append(f"{host} (unverified external domain)")

    if flagged:
        status = "danger"
        summary = "Phishing/unverified URL: " + "; ".join(flagged)
    else:
        status = "safe"
        summary = f"Verified official Singapore domain: {', '.join(urls)}"

    return {
        "tile": "links",
        "title": "Link Check",
        "status": status,
        "summary": summary,
        "model": f"{model} (mock)",
        "urls": urls,
        "mock": True,
    }


def _mock_verdict(tiles: dict[str, dict[str, Any]], model: str) -> dict[str, Any]:
    statuses = [t["status"] for t in tiles.values() if t["status"] != "skipped"]
    danger_count = statuses.count("danger")
    warn_count = statuses.count("warn")

    if danger_count >= 1:
        verdict = "SCAM"
        status = "danger"
        risk_score = min(98, 74 + danger_count * 10 + warn_count * 5)
        headline = "High Scam Risk — Do Not Tap or Reply"
        advice = "Delete this SMS right away. Never tap links or share your Singpass/OTP. Call the official ScamShield Helpline at 1799 if unsure."
    elif warn_count >= 1:
        verdict = "SUSPICIOUS"
        status = "warn"
        risk_score = 48 + warn_count * 12
        headline = "Suspicious SMS — Check Official App Directly"
        advice = "Do not call phone numbers or tap links inside this SMS. Open your official Singpass or banking app directly."
    else:
        verdict = "SAFE"
        status = "safe"
        risk_score = 6
        headline = "Looks Safe — Normal Message"
        advice = "No scam signs found. Still remember: never share bank OTPs or Singpass codes with anyone."

    return {
        "tile": "verdict",
        "title": "Final Verdict",
        "verdict": verdict,
        "status": status,
        "risk_score": risk_score,
        "headline": headline,
        "advice": advice,
        "model": f"{model} (mock)",
        "mock": True,
    }


async def check_text_patterns(sender: str, text: str, mock: bool) -> dict[str, Any]:
    """Tile 1: Scam pattern check using Flash-Lite."""
    model = MODELS["flash_lite"]
    if mock:
        await asyncio.sleep(0.32)
        return _mock_patterns(text, model)

    system = (
        "You are a Singapore anti-scam SMS pattern detector. "
        "Check for artificial urgency, arrest/legal threats, OTP/Singpass harvesting, PayNow transfer pressure, "
        "or fake parcel/refund/prize lures. Keep summary to 1 short sentence."
    )
    try:
        res, used_model = await generate_json(model, system, f"Sender: {sender}\nSMS: {text}", TILE_SCHEMA)
        return {
            "tile": "patterns",
            "title": "Scam Patterns",
            "status": res.get("status", "warn"),
            "summary": res.get("summary", "Pattern check completed."),
            "model": used_model,
            "mock": False,
        }
    except Exception:
        fallback = _mock_patterns(text, model)
        fallback["summary"] += " (fallback)"
        return fallback


async def check_sender_impersonation(sender: str, text: str, mock: bool) -> dict[str, Any]:
    """Tile 2: Sender impersonation check using Flash-Lite."""
    model = MODELS["flash_lite"]
    if mock:
        await asyncio.sleep(0.45)
        return _mock_impersonation(sender, text, model)

    system = (
        "You are a Singapore SMS sender anti-impersonation checker. "
        "Note that since July 2024 Singapore government agencies send SMS under the single 'gov.sg' sender ID "
        "(never +65 mobile numbers or 'SPF-ALERT'). Check if the sender or text impersonates gov.sg, SPF, MAS, "
        "IRAS, CPF, ICA, MOH, Singpass, SingPost, or Singapore banks (DBS, POSB, OCBC, UOB). "
        "Keep summary to 1 short sentence."
    )
    try:
        res, used_model = await generate_json(model, system, f"Sender: {sender}\nSMS: {text}", TILE_SCHEMA)
        return {
            "tile": "impersonation",
            "title": "Impersonation",
            "status": res.get("status", "warn"),
            "summary": res.get("summary", "Impersonation check completed."),
            "model": used_model,
            "mock": False,
        }
    except Exception:
        fallback = _mock_impersonation(sender, text, model)
        fallback["summary"] += " (fallback)"
        return fallback


async def check_links(urls: list[str], text: str, mock: bool) -> dict[str, Any]:
    """Tile 3: Managed Antigravity agent ONLY when at least one URL is present."""
    if not urls:
        return {
            "tile": "links",
            "title": "Link Check",
            "status": "skipped",
            "summary": "No link in SMS — managed agent skipped to save cost.",
            "model": "skipped (no URL)",
            "urls": [],
            "mock": mock,
        }

    model = MODELS["link_agent"]
    if mock:
        await asyncio.sleep(0.65)
        return _mock_links(urls, model)

    try:
        res = await run_link_agent(urls, text)
        status = res.get("status", "warn")
        if status not in ("safe", "warn", "danger"):
            status = "warn"
        return {
            "tile": "links",
            "title": "Link Check",
            "status": status,
            "summary": res.get("summary", "Link analyzed by managed sandbox agent."),
            "model": model,
            "urls": urls,
            "mock": False,
        }
    except Exception:
        fallback = _mock_links(urls, model)
        fallback["summary"] += " (fallback)"
        return fallback


async def compute_final_verdict(
    sender: str,
    text: str,
    tiles: dict[str, dict[str, Any]],
    mock: bool,
) -> dict[str, Any]:
    """Tile 4: Final synthesized verdict for Singapore seniors."""
    model = MODELS["verdict"]
    if mock:
        await asyncio.sleep(0.35)
        return _mock_verdict(tiles, model)

    system = (
        "You are the final SMS scam verdict model for ScamSlayer05, an Android safety shield for Singapore seniors. "
        "Synthesize the SMS and the 3 parallel check tiles into a clear verdict. "
        "Write 'headline' (max 8 words) and 'advice' (1-2 simple, reassuring sentences; mention 1799 ScamShield helpline for scams)."
    )
    prompt = f"Sender: {sender}\nSMS: {text}\nParallel checks: {tiles}"
    try:
        res, used_model = await generate_json(model, system, prompt, VERDICT_SCHEMA)
        return {
            "tile": "verdict",
            "title": "Final Verdict",
            "verdict": res.get("verdict", "SUSPICIOUS"),
            "status": res.get("status", "warn"),
            "risk_score": max(0, min(100, int(res.get("risk_score", 50)))),
            "headline": res.get("headline", "Check Carefully Before Acting"),
            "advice": res.get("advice", "Verify independently through official apps or call 1799."),
            "model": used_model,
            "mock": False,
        }
    except Exception:
        return _mock_verdict(tiles, model)


async def analyze_sms(
    sender: str,
    text: str,
    pin: str | None = None,
    force_mock: bool = False,
    on_update: UpdateCallback | None = None,
) -> dict[str, Any]:
    """Run the 3 checks in parallel, stream each tile as soon as it finishes, then synthesize Final Verdict."""
    mock = resolve_mock_mode(pin=pin, force_mock=force_mock)
    urls = extract_urls(text)

    async def _run_and_emit(coro: Awaitable[dict[str, Any]]) -> dict[str, Any]:
        result = await coro
        if on_update:
            await on_update({"type": "sms_tile", "data": result})
        return result

    p_res, i_res, l_res = await asyncio.gather(
        _run_and_emit(check_text_patterns(sender, text, mock=mock)),
        _run_and_emit(check_sender_impersonation(sender, text, mock=mock)),
        _run_and_emit(check_links(urls, text, mock=mock)),
    )

    tiles = {
        "patterns": p_res,
        "impersonation": i_res,
        "links": l_res,
    }
    verdict = await compute_final_verdict(sender, text, tiles, mock=mock)
    if on_update:
        await on_update({"type": "sms_tile", "data": verdict})

    return {
        "sender": sender,
        "text": text,
        "urls": urls,
        "mock": mock,
        "tiles": {**tiles, "verdict": verdict},
    }
