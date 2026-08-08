# backend/web_server.py
"""Browser front end.

Serves a single page that captures the mic, streams 16 kHz PCM16 up a
WebSocket, and plays the reply back. Reuses CallPipeline unchanged -- the only
difference from the Twilio path is the transport, which
CallPipeline.send_audio() branches on.

Nothing here names an institution or a language: both come from
institution.yaml and languages.py, and the caller picks the language per
session with `/web/stream?lang=<code>`.
"""
import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import config
import languages
from backend.call_context import CallContext
from backend.call_pipeline import ASSETS, CallPipeline
from backend.stt_groq import GroqSTT
from db.call_repo import start_call
from institution import INSTITUTION
from llm.brain import init_globals
from session.session_store import SessionStore

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

models = {}


def make_tts(lang):
    """One TTS per connection.

    SarvamTTS holds a single WebSocket, one send-callback and one target
    language, so a shared instance would cross-wire concurrent sessions -- and
    two callers using different languages would collide outright.
    """
    from tts.tts_module import SarvamTTS

    return SarvamTTS(lang=lang)


@asynccontextmanager
async def lifespan(app: FastAPI):
    title = f"{INSTITUTION.assistant_name} - {INSTITUTION.short_name} {INSTITUTION.assistant_tagline}"
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)

    missing = config.missing_required()
    if missing:
        print("\n  MISSING CONFIGURATION -- the pipeline will not answer:")
        for item in missing:
            print(f"    - {item}")
        print("  Copy .env.example to .env and fill it in.\n")
    else:
        print(f"  STT   : Groq {config.GROQ_STT_MODEL}")
        print(f"  Brain : {config.GEMINI_MODEL} (fallback {config.GROQ_BRAIN_MODEL})")
        print("  TTS   : Sarvam bulbul:v3")
        print(f"  DB    : {'Supabase' if config.DB_ENABLED else 'disabled (no-op)'}")

    default = languages.get(INSTITUTION.default_language)
    rendered = sorted(ASSETS)
    print(f"  Config: {Path(INSTITUTION.loaded_from).name}")
    print(f"  Langs : {len(languages.LANGUAGES)} available, default {default.native}")
    print(f"  Clips : pre-rendered for {rendered or 'none -- all will be synthesised live'}")

    if config.GROQ_API_KEY:
        models["stt"] = GroqSTT()

    models["store"] = SessionStore()
    init_globals(models["store"])

    print(f"\n  Ready -> http://localhost:{config.PORT}\n")
    yield

    store = models.get("store")
    if store:
        await store.close()
    models.clear()


app = FastAPI(title=INSTITUTION.assistant_name, lifespan=lifespan)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/config")
async def get_config():
    """Everything the browser needs to render itself: who this assistant is,
    and which languages it speaks."""
    return JSONResponse({
        "institution": INSTITUTION.describe(),
        "languages": languages.as_options(),
        "default_language": (
            INSTITUTION.default_language
            if languages.is_supported(INSTITUTION.default_language)
            else languages.FALLBACK_CODE
        ),
    })


@app.get("/health")
async def health():
    status = config.describe()
    status["missing"] = config.missing_required()
    status["ready"] = not status["missing"]
    status["languages"] = len(languages.LANGUAGES)
    status["assets_rendered"] = sorted(ASSETS)
    return JSONResponse(status)


@app.websocket("/web/stream")
async def web_stream(websocket: WebSocket):
    await websocket.accept()

    if "stt" not in models:
        await websocket.send_text(json.dumps({
            "event": "error",
            "message": "GROQ_API_KEY is not configured. See .env.example.",
        }))
        await websocket.close()
        return

    # Unknown or missing codes fall back rather than failing the connection.
    requested = websocket.query_params.get("lang") or INSTITUTION.default_language
    lang = languages.get(requested)

    session_id = uuid.uuid4().hex[:12]
    # The browser has no phone number. Use a stable pseudo-identity so the
    # session store can key history the way the phone path does.
    ctx = CallContext(uuid=session_id, phone=f"browser-{session_id}", lang_code=lang.code)
    ctx.call_id, ctx.caller_id = start_call(session_id, ctx.phone, language=lang.code)

    pipeline = CallPipeline(ctx, websocket, models["stt"], make_tts(lang))
    pipeline.is_twilio = False
    print(f"\nBrowser session opened: {session_id} [{lang.code} / {lang.native}]")

    try:
        await websocket.send_text(json.dumps({
            "event": "ready",
            "session": session_id,
            "sampleRate": config.SAMPLE_RATE,
            "language": {"code": lang.code, "name": lang.name, "native": lang.native},
        }))
        # Greet immediately, the same way the Twilio path does on 'start'.
        asyncio.create_task(pipeline.play_asset("welcome"))

        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if (chunk := message.get("bytes")) is not None:
                await pipeline.handle_audio(chunk)
            elif (text := message.get("text")) is not None:
                data = json.loads(text)
                if data.get("event") == "stop":
                    break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logging.error(f"Browser WebSocket error: {e}")
    finally:
        print(f"Browser session closed: {session_id}")
        await pipeline.cleanup()
