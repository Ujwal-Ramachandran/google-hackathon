import asyncio
import base64
import contextlib
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai import types
from pydantic import BaseModel

from call_shield import (
    CallSession,
    emit_opening_greeting,
    generate_post_call_result,
    process_caller_utterance,
)
from config import APP_NAME, MODELS, resolve_mock_mode, verify_pin
from gemini_client import get_public_config, open_live_transcribe_session
from sms_checker import analyze_sms

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title=f"{APP_NAME} — AI Call & SMS Scam Shield")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PinVerifyRequest(BaseModel):
    pin: str = ""
    force_mock: bool = False


class SmsRequest(BaseModel):
    sender: str
    text: str
    pin: str | None = None
    force_mock: bool = False


class PhoneHub:
    """Tracks connected laptop phone-screen WebSockets so /caller can push fake SMS live."""

    def __init__(self) -> None:
        self.connections: set[WebSocket] = set()
        # Remember laptop's current force_mock preference (never stores or exposes raw PIN)
        self.laptop_force_mock: bool = False
        self.laptop_unlocked_pin: str | None = None

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.connections.discard(ws)
        if not self.connections:
            self.laptop_unlocked_pin = None

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.connections):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


phone_hub = PhoneHub()


@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse({"status": "ok", "app": APP_NAME})


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/caller")
def caller_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "caller.html")


@app.get("/api/config")
def api_config(
    x_demo_pin: str | None = Header(default=None),
    force_mock: bool = Query(default=False),
) -> JSONResponse:
    return JSONResponse(get_public_config(pin=x_demo_pin, force_mock=force_mock))


@app.post("/api/pin/verify")
def api_pin_verify(req: PinVerifyRequest) -> JSONResponse:
    is_valid = verify_pin(req.pin)
    cfg = get_public_config(pin=req.pin if is_valid else None, force_mock=req.force_mock)
    status_code = 200 if is_valid else 401
    return JSONResponse({"valid": is_valid, "config": cfg}, status_code=status_code)


@app.post("/api/sms/check")
async def api_sms_check(
    req: SmsRequest,
    x_demo_pin: str | None = Header(default=None),
) -> JSONResponse:
    pin = req.pin or x_demo_pin
    result = await analyze_sms(req.sender, req.text, pin=pin, force_mock=req.force_mock)
    return JSONResponse(result)


@app.post("/api/sms/push")
async def api_sms_push(
    req: SmsRequest,
    x_demo_pin: str | None = Header(default=None),
) -> JSONResponse:
    """Called by /caller (friend's phone) to push a fake SMS to the laptop phone screen and run parallel checks."""
    pin = req.pin or x_demo_pin
    force_mock = req.force_mock or phone_hub.laptop_force_mock
    effective_mock = resolve_mock_mode(pin=pin, force_mock=force_mock)

    await phone_hub.broadcast({
        "type": "sms_incoming",
        "data": {"sender": req.sender, "text": req.text, "mock": effective_mock},
    })
    asyncio.create_task(
        analyze_sms(
            req.sender,
            req.text,
            pin=pin,
            force_mock=force_mock,
            on_update=phone_hub.broadcast,
        )
    )
    return JSONResponse({
        "ok": True,
        "recipients": len(phone_hub.connections),
        "mock": effective_mock,
    })


@app.websocket("/ws/phone")
async def ws_phone(ws: WebSocket) -> None:
    await phone_hub.connect(ws)
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")
            if mtype == "sync_mode":
                pin = str(msg.get("pin") or "")
                force_mock = bool(msg.get("force_mock", False))
                phone_hub.laptop_force_mock = force_mock
                phone_hub.laptop_unlocked_pin = pin if verify_pin(pin) else None
                await ws.send_json({
                    "type": "config_state",
                    "data": get_public_config(pin=pin, force_mock=force_mock),
                })
            elif mtype == "check_sms":
                sender = str(msg.get("sender", "Unknown"))
                text = str(msg.get("text", ""))
                pin = str(msg.get("pin") or "")
                force_mock = bool(msg.get("force_mock", False))
                effective_mock = resolve_mock_mode(pin=pin, force_mock=force_mock)
                await ws.send_json({
                    "type": "sms_incoming",
                    "data": {"sender": sender, "text": text, "mock": effective_mock},
                })
                asyncio.create_task(
                    analyze_sms(
                        sender,
                        text,
                        pin=pin,
                        force_mock=force_mock,
                        on_update=ws.send_json,
                    )
                )
    except WebSocketDisconnect:
        phone_hub.disconnect(ws)


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket) -> None:
    """
    Laptop live-call WebSocket:
    - Laptop mic is the 'Caller' (presenter acting as scammer, official, or family).
    - AI is 'Me (Auntie Mei)', the elderly Singaporean recipient protected by ScamSlayer05.
    - In Live Mode (valid DEMO_PIN + force_mock=False), streams 16kHz PCM audio to gemini-3.5-transcribe-live.
    - Also accepts finalized/interim text utterances (for Mock Mode WebSpeech or 1-tap demo lines).
    """
    await ws.accept()
    session: CallSession | None = None
    audio_queue: asyncio.Queue[bytes | str | None] | None = None
    live_task: asyncio.Task[None] | None = None

    async def safe_emit(payload: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await ws.send_json(payload)

    async def stop_live_transcriber() -> None:
        nonlocal audio_queue, live_task
        if audio_queue is not None:
            with contextlib.suppress(Exception):
                audio_queue.put_nowait(None)
        if live_task is not None:
            live_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await live_task
        audio_queue = None
        live_task = None

    async def run_gemini_live_transcriber(
        active_session: CallSession,
        q: asyncio.Queue[bytes | str | None],
    ) -> None:
        try:
            async with open_live_transcribe_session() as live_session:
                await safe_emit({
                    "type": "transcriber_status",
                    "data": {"live_connected": True, "model": MODELS["transcribe_live"]},
                })

                async def sender_loop() -> None:
                    while True:
                        item = await q.get()
                        if item is None:
                            with contextlib.suppress(Exception):
                                await live_session.send_realtime_input(audio_stream_end=True)
                            break
                        if item == "COMMIT":
                            await live_session.send_realtime_input(audio_stream_end=True)
                        elif isinstance(item, bytes) and item:
                            await live_session.send_realtime_input(
                                audio=types.Blob(data=item, mime_type="audio/pcm;rate=16000")
                            )

                async def receiver_loop() -> None:
                    while True:
                        async for response in live_session.receive():
                            sc = response.server_content
                            if not sc:
                                continue
                            interim = getattr(sc, "interim_input_transcription", None)
                            if interim and getattr(interim, "text", None):
                                await safe_emit({
                                    "type": "call_interim",
                                    "data": {"speaker": "caller", "text": interim.text},
                                })
                            final_tr = getattr(sc, "input_transcription", None)
                            if final_tr and getattr(final_tr, "text", None):
                                final_text = final_tr.text.strip()
                                if final_text:
                                    await safe_emit({
                                        "type": "call_interim",
                                        "data": {"speaker": "caller", "text": ""},
                                    })
                                    asyncio.create_task(
                                        process_caller_utterance(active_session, final_text, safe_emit)
                                    )

                await asyncio.gather(sender_loop(), receiver_loop())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await safe_emit({
                "type": "transcriber_status",
                "data": {
                    "live_connected": False,
                    "fallback_browser_stt": True,
                    "detail": f"Live transcribe fallback active ({type(exc).__name__})",
                },
            })

    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")

            if mtype == "start_call":
                await stop_live_transcriber()
                pin = str(msg.get("pin") or "")
                force_mock = bool(msg.get("force_mock", False))
                caller = str(msg.get("caller") or "+65 8912 3401 (Unknown)").strip()
                is_mock = resolve_mock_mode(pin=pin, force_mock=force_mock)

                session = CallSession(caller=caller, mock=is_mock)
                await safe_emit({
                    "type": "call_started",
                    "data": {
                        "caller": session.caller,
                        "mock": session.mock,
                        "models": MODELS,
                    },
                })
                await emit_opening_greeting(session, safe_emit)

                if not session.mock:
                    audio_queue = asyncio.Queue(maxsize=400)
                    live_task = asyncio.create_task(run_gemini_live_transcriber(session, audio_queue))

            elif mtype == "audio_chunk":
                if session and not session.mock and audio_queue is not None:
                    b64 = msg.get("data", "")
                    if b64:
                        pcm_bytes = base64.b64decode(b64)
                        if not audio_queue.full():
                            audio_queue.put_nowait(pcm_bytes)

            elif mtype == "audio_commit":
                if session and not session.mock and audio_queue is not None:
                    if not audio_queue.full():
                        audio_queue.put_nowait("COMMIT")

            elif mtype == "caller_interim":
                if session:
                    await safe_emit({
                        "type": "call_interim",
                        "data": {"speaker": "caller", "text": str(msg.get("text") or "")},
                    })

            elif mtype == "caller_utterance":
                if session:
                    text = str(msg.get("text") or "").strip()
                    if text:
                        await safe_emit({"type": "call_interim", "data": {"speaker": "caller", "text": ""}})
                        asyncio.create_task(process_caller_utterance(session, text, safe_emit))

            elif mtype == "end_call":
                await stop_live_transcriber()
                if session:
                    active = session
                    session = None
                    await safe_emit({"type": "post_call_loading", "data": {"mock": active.mock}})
                    post_result = await generate_post_call_result(active)
                    await safe_emit({"type": "post_call", "data": post_result})
    except WebSocketDisconnect:
        await stop_live_transcriber()
    except Exception:
        await stop_live_transcriber()
