import asyncio
import base64
import contextlib
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai import types
from pydantic import BaseModel

from call_shield import (
    CallSession,
    emit_opening_greeting,
    generate_post_call_result,
    process_caller_utterance,
    process_victim_utterance,
)
from config import APP_NAME, MODELS, resolve_mock_mode
from gemini_client import get_public_config, open_live_transcribe_session
from scenarios import CALL_SCENARIOS, DEMO_CONTACTS, SMS_SCENARIOS
from sms_checker import analyze_sms

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title=f"{APP_NAME} — AI Call & SMS Scam Shield")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SmsRequest(BaseModel):
    sender: str
    text: str
    force_mock: bool = False


class LiveTranscriberBridge:
    """Manages one Gemini 3.5 Transcribe Live WebSocket stream for a single speaker ('caller' or 'me')."""

    def __init__(self, speaker: str, on_interim, on_final, on_fallback) -> None:
        self.speaker = speaker
        self.on_interim = on_interim
        self.on_final = on_final
        self.on_fallback = on_fallback
        self.queue: asyncio.Queue[bytes | str | None] = asyncio.Queue(maxsize=400)
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    def push_pcm(self, pcm_bytes: bytes) -> None:
        if pcm_bytes and not self.queue.full():
            self.queue.put_nowait(pcm_bytes)

    def commit(self) -> None:
        if not self.queue.full():
            self.queue.put_nowait("COMMIT")

    async def stop(self) -> None:
        with contextlib.suppress(Exception):
            self.queue.put_nowait(None)
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _run(self) -> None:
        try:
            async with open_live_transcribe_session() as live_session:
                async def sender_loop() -> None:
                    while True:
                        item = await self.queue.get()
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
                                await self.on_interim(self.speaker, interim.text)
                            final_tr = getattr(sc, "input_transcription", None)
                            if final_tr and getattr(final_tr, "text", None):
                                text = final_tr.text.strip()
                                if text:
                                    await self.on_interim(self.speaker, "")
                                    await self.on_final(text)

                await asyncio.gather(sender_loop(), receiver_loop())
        except asyncio.CancelledError:
            raise
        except Exception:
            await self.on_fallback(self.speaker)


class AppHub:
    """Coordinates laptop phone screens (/ws/phone) and remote /caller devices (/ws/remote_call)."""

    def __init__(self) -> None:
        self.phones: set[WebSocket] = set()
        self.remote_caller_ws: WebSocket | None = None
        self.force_mock: bool = False

        # Real-call state between /caller (Caller mic) and laptop / (Victim mic)
        self.real_call_state: str = "idle"  # idle | ringing | active
        self.real_caller_label: str = "+65 8912 3401"
        self.real_session: CallSession | None = None
        self.caller_stt: LiveTranscriberBridge | None = None
        self.victim_stt: LiveTranscriberBridge | None = None

    async def broadcast_phones(self, msg: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.phones):
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.phones.discard(ws)

    async def send_remote_caller(self, msg: dict[str, Any]) -> None:
        if self.remote_caller_ws is not None:
            try:
                await self.remote_caller_ws.send_json(msg)
            except Exception:
                self.remote_caller_ws = None

    async def broadcast_real_call(self, msg: dict[str, Any]) -> None:
        await self.broadcast_phones(msg)
        # Forward transcript lines and state changes to /caller too (keep warnings on victim phone)
        if msg.get("type") in ("call_line", "call_interim", "real_call_answered", "real_call_ended"):
            await self.send_remote_caller(msg)

    async def start_real_ring(self, caller_label: str) -> None:
        await self.cleanup_real_call(send_post_call=False)
        self.real_call_state = "ringing"
        self.real_caller_label = caller_label or "+65 8912 3401"
        await self.broadcast_phones({
            "type": "incoming_call",
            "data": {"caller": self.real_caller_label},
        })
        await self.send_remote_caller({
            "type": "ringing_laptop",
            "data": {"caller": self.real_caller_label, "phones_connected": len(self.phones)},
        })

    async def answer_real_call(self) -> None:
        if self.real_call_state != "ringing":
            return
        self.real_call_state = "active"
        is_mock = resolve_mock_mode(force_mock=self.force_mock)
        self.real_session = CallSession(caller=self.real_caller_label, mock=is_mock, mode="real_call")

        await self.broadcast_real_call({
            "type": "real_call_answered",
            "data": {"caller": self.real_caller_label, "mock": is_mock},
        })

        if not is_mock:
            async def on_interim(speaker: str, text: str) -> None:
                await self.broadcast_real_call({"type": "call_interim", "data": {"speaker": speaker, "text": text}})

            async def on_caller_final(text: str) -> None:
                if self.real_session:
                    asyncio.create_task(
                        process_caller_utterance(
                            self.real_session,
                            text,
                            self.broadcast_real_call,
                            ai_victim_reply=False,
                        )
                    )

            async def on_victim_final(text: str) -> None:
                if self.real_session:
                    asyncio.create_task(
                        process_victim_utterance(self.real_session, text, self.broadcast_real_call)
                    )

            async def on_fallback(speaker: str) -> None:
                payload = {"type": "stt_fallback", "data": {"speaker": speaker}}
                if speaker == "caller":
                    await self.send_remote_caller(payload)
                else:
                    await self.broadcast_phones(payload)

            self.caller_stt = LiveTranscriberBridge("caller", on_interim, on_caller_final, on_fallback)
            self.victim_stt = LiveTranscriberBridge("me", on_interim, on_victim_final, on_fallback)
            self.caller_stt.start()
            self.victim_stt.start()

    async def decline_real_call(self) -> None:
        self.real_call_state = "idle"
        await self.broadcast_phones({"type": "incoming_call_cancelled", "data": {}})
        await self.send_remote_caller({"type": "real_call_declined", "data": {}})

    async def cleanup_real_call(self, send_post_call: bool = True) -> None:
        if self.caller_stt:
            await self.caller_stt.stop()
            self.caller_stt = None
        if self.victim_stt:
            await self.victim_stt.stop()
            self.victim_stt = None

        active = self.real_session
        self.real_session = None
        was_state = self.real_call_state
        self.real_call_state = "idle"

        if was_state == "ringing":
            await self.broadcast_phones({"type": "incoming_call_cancelled", "data": {}})
            await self.send_remote_caller({"type": "real_call_ended", "data": {}})
        elif was_state == "active":
            await self.send_remote_caller({"type": "real_call_ended", "data": {}})
            if send_post_call and active:
                await self.broadcast_phones({"type": "post_call_loading", "data": {}})
                result = await generate_post_call_result(active)
                await self.broadcast_phones({"type": "post_call", "data": result})
            else:
                await self.broadcast_phones({"type": "real_call_ended", "data": {}})


hub = AppHub()


@app.get("/api/health")
def api_health() -> JSONResponse:
    return JSONResponse({"status": "ok", "app": APP_NAME})


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/caller")
def caller_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "caller.html")


@app.get("/api/config")
def api_config(force_mock: bool = Query(default=False)) -> JSONResponse:
    return JSONResponse(get_public_config(force_mock=force_mock or hub.force_mock))


@app.get("/api/scenarios")
def api_scenarios() -> JSONResponse:
    return JSONResponse({
        "call_scenarios": CALL_SCENARIOS,
        "sms_scenarios": SMS_SCENARIOS,
        "contacts": DEMO_CONTACTS,
    })


@app.post("/api/sms/check")
async def api_sms_check(req: SmsRequest) -> JSONResponse:
    result = await analyze_sms(req.sender, req.text, force_mock=req.force_mock or hub.force_mock)
    return JSONResponse(result)


@app.post("/api/sms/push")
async def api_sms_push(req: SmsRequest) -> JSONResponse:
    """Called by /caller to push an SMS to the laptop phone screen and stream parallel checks."""
    force_mock = req.force_mock or hub.force_mock
    await hub.broadcast_phones({
        "type": "sms_incoming",
        "data": {"sender": req.sender, "text": req.text},
    })
    asyncio.create_task(
        analyze_sms(req.sender, req.text, force_mock=force_mock, on_update=hub.broadcast_phones)
    )
    return JSONResponse({"ok": True, "recipients": len(hub.phones)})


@app.websocket("/ws/phone")
async def ws_phone(ws: WebSocket) -> None:
    """Laptop main WebSocket: receives SMS pushes, incoming /caller rings, and Real Call victim mic."""
    await ws.accept()
    hub.phones.add(ws)
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")

            if mtype == "set_mock":
                hub.force_mock = bool(msg.get("force_mock", False))
                await ws.send_json({"type": "config_state", "data": get_public_config(force_mock=hub.force_mock)})

            elif mtype == "check_sms":
                sender = str(msg.get("sender", "Unknown"))
                text = str(msg.get("text", ""))
                force_mock = bool(msg.get("force_mock", hub.force_mock))
                await ws.send_json({"type": "sms_incoming", "data": {"sender": sender, "text": text}})
                asyncio.create_task(analyze_sms(sender, text, force_mock=force_mock, on_update=ws.send_json))

            # Real Call controls from Laptop (Victim side)
            elif mtype == "answer_real_call":
                await hub.answer_real_call()

            elif mtype == "decline_real_call":
                await hub.decline_real_call()

            elif mtype == "end_real_call":
                await hub.cleanup_real_call(send_post_call=True)

            elif mtype == "victim_audio_chunk":
                if hub.real_call_state == "active" and hub.victim_stt and msg.get("data"):
                    hub.victim_stt.push_pcm(base64.b64decode(msg["data"]))

            elif mtype == "victim_audio_commit":
                if hub.real_call_state == "active" and hub.victim_stt:
                    hub.victim_stt.commit()

            elif mtype == "victim_interim":
                if hub.real_call_state == "active":
                    await hub.broadcast_real_call({
                        "type": "call_interim",
                        "data": {"speaker": "me", "text": str(msg.get("text") or "")},
                    })

            elif mtype == "victim_utterance":
                if hub.real_call_state == "active" and hub.real_session:
                    text = str(msg.get("text") or "").strip()
                    if text:
                        await hub.broadcast_real_call({"type": "call_interim", "data": {"speaker": "me", "text": ""}})
                        asyncio.create_task(
                            process_victim_utterance(hub.real_session, text, hub.broadcast_real_call)
                        )
    except WebSocketDisconnect:
        hub.phones.discard(ws)


@app.websocket("/ws/remote_call")
async def ws_remote_call(ws: WebSocket) -> None:
    """Friend's phone (/caller) WebSocket for placing a Real Call to the laptop."""
    await ws.accept()
    hub.remote_caller_ws = ws
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")

            if mtype == "dial":
                caller = str(msg.get("caller") or "+65 8912 3401").strip()
                await hub.start_real_ring(caller)

            elif mtype == "hangup":
                await hub.cleanup_real_call(send_post_call=(hub.real_call_state == "active"))

            elif mtype == "caller_audio_chunk":
                if hub.real_call_state == "active" and hub.caller_stt and msg.get("data"):
                    hub.caller_stt.push_pcm(base64.b64decode(msg["data"]))

            elif mtype == "caller_audio_commit":
                if hub.real_call_state == "active" and hub.caller_stt:
                    hub.caller_stt.commit()

            elif mtype == "caller_interim":
                if hub.real_call_state == "active":
                    await hub.broadcast_real_call({
                        "type": "call_interim",
                        "data": {"speaker": "caller", "text": str(msg.get("text") or "")},
                    })

            elif mtype == "caller_utterance":
                if hub.real_call_state == "active" and hub.real_session:
                    text = str(msg.get("text") or "").strip()
                    if text:
                        await hub.broadcast_real_call({"type": "call_interim", "data": {"speaker": "caller", "text": ""}})
                        asyncio.create_task(
                            process_caller_utterance(
                                hub.real_session,
                                text,
                                hub.broadcast_real_call,
                                ai_victim_reply=False,
                            )
                        )
    except WebSocketDisconnect:
        if hub.remote_caller_ws is ws:
            hub.remote_caller_ws = None
            if hub.real_call_state in ("ringing", "active"):
                await hub.cleanup_real_call(send_post_call=(hub.real_call_state == "active"))


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket) -> None:
    """AI Victim mode on laptop: presenter speaks as Caller on laptop mic, AI replies as Auntie Mei."""
    await ws.accept()
    session: CallSession | None = None
    stt: LiveTranscriberBridge | None = None

    async def safe_emit(payload: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await ws.send_json(payload)

    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")

            if mtype == "start_call":
                if stt:
                    await stt.stop()
                    stt = None
                caller = str(msg.get("caller") or "+65 8912 3401").strip()
                force_mock = bool(msg.get("force_mock", hub.force_mock))
                is_mock = resolve_mock_mode(force_mock=force_mock)

                session = CallSession(caller=caller, mock=is_mock, mode="ai_victim")
                await safe_emit({"type": "call_started", "data": {"caller": caller, "mock": is_mock}})
                await emit_opening_greeting(session, safe_emit)

                if not is_mock:
                    async def on_interim(speaker: str, text: str) -> None:
                        await safe_emit({"type": "call_interim", "data": {"speaker": speaker, "text": text}})

                    async def on_final(text: str) -> None:
                        if session:
                            asyncio.create_task(
                                process_caller_utterance(session, text, safe_emit, ai_victim_reply=True)
                            )

                    async def on_fallback(speaker: str) -> None:
                        await safe_emit({"type": "stt_fallback", "data": {"speaker": speaker}})

                    stt = LiveTranscriberBridge("caller", on_interim, on_final, on_fallback)
                    stt.start()

            elif mtype == "audio_chunk":
                if session and not session.mock and stt and msg.get("data"):
                    stt.push_pcm(base64.b64decode(msg["data"]))

            elif mtype == "audio_commit":
                if session and not session.mock and stt:
                    stt.commit()

            elif mtype == "caller_interim":
                if session:
                    await safe_emit({"type": "call_interim", "data": {"speaker": "caller", "text": str(msg.get("text") or "")}})

            elif mtype == "caller_utterance":
                if session:
                    text = str(msg.get("text") or "").strip()
                    if text:
                        await safe_emit({"type": "call_interim", "data": {"speaker": "caller", "text": ""}})
                        asyncio.create_task(process_caller_utterance(session, text, safe_emit, ai_victim_reply=True))

            elif mtype == "end_call":
                if stt:
                    await stt.stop()
                    stt = None
                if session:
                    active = session
                    session = None
                    await safe_emit({"type": "post_call_loading", "data": {}})
                    result = await generate_post_call_result(active)
                    await safe_emit({"type": "post_call", "data": result})
    except WebSocketDisconnect:
        if stt:
            await stt.stop()
    except Exception:
        if stt:
            await stt.stop()
