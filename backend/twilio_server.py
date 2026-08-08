"""Twilio telephony transport.

Same CallPipeline as the browser path; only the transport differs. Needs a
public URL (ngrok) and a Twilio number, so it is not part of the browser setup.
"""
import asyncio
import audioop
import base64
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket

from backend.call_context import CallContext
from backend.call_pipeline import CallPipeline
from backend.stt_groq import GroqSTT
from db.call_repo import start_call
from llm.brain import init_globals
from session.session_store import SessionStore

# --- GLOBAL MODELS ---
models = {}


def make_tts():
    """One TTS per call.

    SarvamTTS owns a single WebSocket and a single send-callback, so a shared
    instance cross-wires concurrent calls: the second caller's audio is
    delivered to the first caller's socket. This used to be built once in the
    lifespan and handed to every call -- backend/web_server.py has always
    constructed one per connection for exactly this reason.
    """
    from tts.tts_module import SarvamTTS

    return SarvamTTS()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("⏳ Loading AI Models...")

    # STT is a cloud call now (Groq free tier) -- no CUDA, no local weights.
    models["stt"] = GroqSTT()

    print("🧠 Initializing Session Memory...")
    models["store"] = SessionStore()
    init_globals(models["store"])

    print("✅ AI Models Ready!")
    yield

    store = models.get("store")
    if store:
        await store.close()
    models.clear()

app = FastAPI(lifespan=lifespan)

@app.websocket("/twilio/stream")
async def twilio_stream(websocket: WebSocket):
    await websocket.accept()
    pipeline = None
    stream_sid = None

    # State for upsampling (8k -> 16k)
    upsample_state = None

    try:
        async for message in websocket.iter_text():
            data = json.loads(message)

            if data['event'] == 'start':
                stream_sid = data['start']['streamSid']
                print(f"📞 Incoming Call: {stream_sid}")

                # Setup Context
                caller = data['start']['customParameters'].get('caller', 'unknown')
                ctx = CallContext(uuid=stream_sid, phone=caller)

                # Initialize DB entry
                ctx.call_id, ctx.caller_id = start_call(stream_sid, ctx.phone)

                # Shared STT (it is stateless and rate-limited internally),
                # but a fresh TTS per call -- see make_tts().
                pipeline = CallPipeline(ctx, websocket, models["stt"], make_tts())
                pipeline.is_twilio = True
                print(f"✅ Pipeline Attached: {stream_sid}")

                # Greet the moment the call connects.
                asyncio.create_task(pipeline.play_asset("welcome"))

            elif data['event'] == 'media' and pipeline:
                payload = data['media']['payload']
                chunk_mulaw = base64.b64decode(payload)

                # 1. Decode Mu-law -> PCM 16-bit (still 8000Hz)
                chunk_pcm_8k = audioop.ulaw2lin(chunk_mulaw, 2)

                # 2. UPSAMPLE 8000Hz -> 16000Hz (Required for Whisper)
                # ratecv(fragment, width, channels, in_rate, out_rate, state)
                chunk_pcm_16k, upsample_state = audioop.ratecv(
                    chunk_pcm_8k, 2, 1, 8000, 16000, upsample_state
                )

                # 3. Send clean 16k audio to VAD/STT
                await pipeline.handle_audio(chunk_pcm_16k)

            elif data['event'] == 'stop':
                print(f"❌ Call Ended: {stream_sid}")
                break  # the finally block below does the teardown

    except Exception as e:
        print(f"⚠️ Twilio WebSocket Error: {e}")
    finally:
        if pipeline:
            await pipeline.cleanup()
