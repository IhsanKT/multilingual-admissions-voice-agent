import asyncio
import audioop
import base64
import json
import os
import random
import time

from backend.vad_stream import VADStreamer
from institution import INSTITUTION
from llm.brain import extract_and_learn, handle_llm
from db.ai_repo import log_processing_step
from db.call_repo import log_message, end_call, update_call_metrics

# --- 1. ASSET LOADER, PER LANGUAGE ---
# Pre-rendered reflex clips live in assets/<lang>/<name>.wav and are read into
# RAM once so the greeting is instant. Nothing here is required: a language
# with no clips falls back to live synthesis in play_asset().
ASSETS = {}          # {lang_code: {clip_name: raw PCM bytes}}
ASSET_ROOT = "assets"


def load_assets():
    if ASSETS:
        return
    if not os.path.isdir(ASSET_ROOT):
        print(f"⚠️ '{ASSET_ROOT}/' missing -- reflex clips will be synthesised live.")
        return

    print("⏳ Loading audio assets...")
    for lang_code in sorted(os.listdir(ASSET_ROOT)):
        lang_dir = os.path.join(ASSET_ROOT, lang_code)
        if not os.path.isdir(lang_dir):
            continue
        clips = {}
        for filename in os.listdir(lang_dir):
            if not filename.endswith(".wav"):
                continue
            with open(os.path.join(lang_dir, filename), "rb") as f:
                # [CRITICAL] Skip the 44-byte WAV header to get raw PCM.
                # Without this you hear a pop of static at the start.
                clips[filename[:-4]] = f.read()[44:]
        if clips:
            ASSETS[lang_code] = clips
            print(f"   🔹 {lang_code}: {len(clips)} clips")

    total = sum(len(v) for v in ASSETS.values())
    print(f"✅ {total} reflex clips across {len(ASSETS)} language(s)")


# Run loader immediately when this file is imported
load_assets()


class CallPipeline:
    def __init__(self, ctx, websocket, stt, tts):
        self.ctx = ctx
        self.ws = websocket
        self.stt = stt
        self.tts = tts
        self.is_active = True
        self.is_twilio = False
        self._cleaned_up = False
        
        # [TUNED] VAD settings. min_energy can be much lower now that the
        # neural probability is actually meaningful (see vad_stream.py) --
        # 0.015 was high enough to drop softly-spoken words.
        self.vad = VADStreamer(sample_rate=16000, threshold=0.35, min_energy=0.005)
        self.processing_lock = asyncio.Lock()

        # Background tasks we start and must keep a reference to: asyncio holds
        # only a weak reference to a running task, so one that nothing keeps
        # alive can be garbage-collected mid-flight.
        self._tasks = set()

        # Open the Sarvam WebSocket now rather than on the first reply, and
        # hand it our transport callback.
        self._spawn(self.tts.connect(self.send_audio))

    def _spawn(self, coro):
        """Fire-and-forget a coroutine while holding a strong reference."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def handle_audio(self, chunk):
        # 1. STRICT LOCK: Walkie-Talkie mode
        if self.processing_lock.locked():
            return

        result = self.vad.process_chunk(chunk)
        if result == "BARGE_IN":
            return 

        if isinstance(result, bytes):
            if len(result) > 4000:
                self._spawn(self.execute_turn(result))

    async def send_audio(self, pcm_audio_bytes):
        """Send 16 kHz mono PCM16 downstream over whichever transport is attached.

        Twilio needs 8 kHz mu-law, base64'd inside a JSON media event.
        The browser takes the PCM as-is over a binary WebSocket frame -- no
        resampling, no companding, no base64 (~33% less bytes on the wire).
        """
        if not self.is_active:
            return

        try:
            if self.is_twilio:
                pcm_8k, _ = audioop.ratecv(pcm_audio_bytes, 2, 1, 16000, 8000, None)
                mulaw_data = audioop.lin2ulaw(pcm_8k, 2)
                await self.ws.send_text(json.dumps({
                    "event": "media",
                    "streamSid": self.ctx.uuid,
                    "media": {"payload": base64.b64encode(mulaw_data).decode("utf-8")},
                }))
            else:
                await self.ws.send_bytes(pcm_audio_bytes)
        except Exception:
            # Silently ignore -- this fires normally when the socket closes
            # mid-playback.
            pass

    async def send_event(self, kind: str, **payload):
        """Out-of-band UI event for the browser client (transcript lines,
        state changes). No-op on Twilio, which only accepts media frames."""
        if self.is_twilio or not self.is_active:
            return
        try:
            await self.ws.send_text(json.dumps({"event": kind, **payload}))
        except Exception:
            pass

    def wait_clips(self):
        """Names of the filler clips available for this session's language."""
        return [k for k in ASSETS.get(self.ctx.lang.code, {}) if k.startswith("wait")]

    async def play_asset(self, asset_name):
        """Play a reflex clip in the session's language.

        Fast path: stream the pre-rendered PCM straight from RAM.
        Fallback: if that language has not been rendered yet, synthesise the
        phrase live. This is what lets a caller pick any of the eleven
        languages and be greeted immediately, whether or not anyone has run
        `generate_assets.py` for it -- and it means renaming the assistant in
        institution.yaml can never leave stale audio saying the old name.
        """
        lang = self.ctx.lang
        raw_audio = ASSETS.get(lang.code, {}).get(asset_name)

        if raw_audio is None:
            await self._speak_phrase(asset_name)
            return

        print(f"⚡ REFLEX: streaming '{asset_name}' [{lang.code}]...")
        CHUNK_SIZE = 1280  # 40 ms of 16 kHz mono PCM16
        try:
            for i in range(0, len(raw_audio), CHUNK_SIZE):
                await self.send_audio(raw_audio[i:i + CHUNK_SIZE])
                await asyncio.sleep(0.04)  # real-time pacing
        except Exception as e:
            print(f"⚠️ Asset playback error: {e}")

    async def _speak_phrase(self, asset_name):
        """Synthesise a reflex phrase on demand (no pre-rendered clip)."""
        lang = self.ctx.lang
        if asset_name not in lang.phrases:
            print(f"❌ Unknown reflex clip '{asset_name}'")
            return

        text = lang.clip_text(
            asset_name,
            INSTITUTION.display_name(lang.code),
            INSTITUTION.assistant_in(lang.code),
            INSTITUTION.website,
        )
        print(f"🗣️ REFLEX (live TTS): '{asset_name}' [{lang.code}] -- "
              f"run generate_assets.py --lang {lang.code} to pre-render it")
        await self.speak(text)

    async def speak(self, text):
        """Send text to Sarvam, which streams the audio to send_audio itself
        and blocks until the whole utterance has been sent."""
        await self.tts.tell(text)


    async def execute_turn(self, audio_bytes):
        if self.processing_lock.locked(): return
        
        async with self.processing_lock:
            try:
                print(f"\n🔒 Pipeline Locked. Processing {len(audio_bytes)} bytes...")
                
                # --- 1. STT STEP ---
                stt_start_time = time.time()
                
                # Tell Whisper which language to expect -- markedly more
                # accurate than auto-detect on short, noisy VAD clips.
                text_ml, stt_confidence, detected_lang = await self.stt.transcribe(
                    audio_bytes, sample_rate=16000, language=self.ctx.lang.whisper
                )

                stt_latency = int((time.time() - stt_start_time) * 1000)

                if not text_ml or len(text_ml.strip()) < 2:
                    await self.send_event("state", value="listening")
                    return

                await self.send_event("transcript", speaker="user", text=text_ml)
                await self.send_event("state", value="thinking")

                # Calculate STT Quality
                stt_quality = "good"
                if stt_confidence < 0.4:
                    stt_quality = "failed"
                elif stt_confidence < 0.7:
                    stt_quality = "low"

                # Log User Message
                log_message(
                    call_id=self.ctx.call_id, 
                    speaker="user", 
                    raw_text=text_ml, 
                    confidence=round(stt_confidence, 2)
                )

                # Update call session with language and quality
                update_call_metrics(self.ctx.call_id, detected_lang, stt_quality)

                # Log STT Processing Step
                log_processing_step(
                    call_id=self.ctx.call_id,
                    step_type="STT",
                    input_data={"audio_bytes_length": len(audio_bytes)},
                    output_data={"transcribed_text": text_ml, "confidence": stt_confidence},
                    status="success",
                    latency_ms=stt_latency
                )
                
                # --- ⚡ SMART FILLER LOGIC ---
                # Long queries take a couple of seconds to answer; play a
                # "let me check" clip so the line is never silent.
                # Only for pre-rendered clips: synthesising a filler live would
                # cost the very seconds it exists to cover.
                is_greeting = (
                    len(text_ml) < 15
                    or text_ml.lower().strip().strip("!.?,") in self.ctx.lang.greetings
                )
                if not is_greeting:
                    wait_options = self.wait_clips()
                    if wait_options:
                        print("⏳ Long query detected. Playing filler audio...")
                        await self.play_asset(random.choice(wait_options))

                # --- 2. BRAIN (LLM) STEP ---
                llm_start_time = time.time()
                
                response_type, content, log_text = await handle_llm(
                    self.ctx.call_id,
                    self.ctx.caller_id,
                    self.ctx.phone,
                    text_ml,
                    self.ctx.lang,
                )
                
                llm_latency = int((time.time() - llm_start_time) * 1000)
                
                # Log LLM Processing Step
                log_processing_step(
                    call_id=self.ctx.call_id,
                    step_type="LLM",
                    input_data={"prompt": text_ml},
                    output_data={"response_type": response_type, "content": log_text},
                    status="success",
                    latency_ms=llm_latency
                )


                if not content:
                    await self.send_event("state", value="listening")
                    return

                await self.send_event("transcript", speaker="ai", text=log_text)
                await self.send_event("state", value="speaking")

                # --- 3. EXECUTION / TTS STEP ---
                if response_type == "reflex":
                    await self.play_asset(content)
                else:
                    tts_start_time = time.time()
                    print(f"⏳ Generating TTS for: {log_text[:20]}...")
                    await self.speak(content)
                    tts_latency = int((time.time() - tts_start_time) * 1000)


                    # Log TTS Processing Step
                    log_processing_step(
                        call_id=self.ctx.call_id,
                        step_type="TTS",
                        input_data={"text_to_speak": content},
                        output_data={"audio_generated": True},
                        status="success",
                        latency_ms=tts_latency # <--- NOW ACCURATE!
                    )

                print("✅ Turn Complete.")
                await self.send_event("state", value="listening")

            except Exception as e:
                import logging
                import traceback
                logging.error(f"Pipeline Error: {e}")
                traceback.print_exc()

                # Everything in the error path is itself wrapped: this handler
                # must not raise, or one failure becomes two and the real
                # traceback above gets buried.
                try:
                    log_processing_step(
                        call_id=self.ctx.call_id,
                        step_type="PIPELINE_ERROR",
                        output_data={"error_message": str(e)},
                        status="failed",
                    )
                except Exception:
                    pass
                try:
                    await self.send_event("error", message=str(e))
                    await self.send_event("state", value="listening")
                    await self.play_asset("error")
                except Exception:
                    pass

    async def cleanup(self):
        # Idempotent: backend/twilio_server.py calls this from both the 'stop'
        # branch and its finally block, which used to run the memory extractor
        # twice and close the call in the DB twice.
        if self._cleaned_up:
            return
        self._cleaned_up = True

        print(f"🧹 Cleaning up call {self.ctx.call_id}...")
        self.is_active = False

        await self.tts.close()

        # Cancel anything still in flight before we tear the session down.
        for task in list(self._tasks):
            task.cancel()

        try:
            # 1. Memory extraction. Awaited rather than fired off: a task
            #    started here has nothing left holding a reference to it once
            #    the connection handler returns, so it could be collected
            #    before it ran. It is a no-op unless Supabase is configured.
            await extract_and_learn(self.ctx.call_id, self.ctx.phone)

            # 2. End the call in the DB
            end_call(self.ctx.call_id)
        except Exception as e:
            print(f"Cleanup error: {e}")