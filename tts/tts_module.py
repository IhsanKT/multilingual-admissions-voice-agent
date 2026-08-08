"""Text-to-speech: Sarvam's cloud `bulbul:v3`, streamed over a WebSocket.

There used to be a second backend here, a local Piper voice behind
`TTS_MODE=piper`. It was removed rather than repaired: `piper-tts` was never
in requirements.txt and the voice model was never in the repo, so selecting it
passed every configuration check (`/health` even reported `ready: true`) and
then died with ModuleNotFoundError the moment a caller connected. It was also
a single Malayalam voice, which could never serve the eleven languages in
languages.py. Sarvam is the only backend.
"""
import re


def normalize_for_tts(text, lang_code: str = None):
    """Make text safe to read aloud.

    Two layers:
      1. Language-independent cleanup (long digit runs, URLs, bare symbols).
      2. Per-institution, per-language pronunciation fixes from
         institution.yaml -- e.g. rewriting "iitm.ac.in" into the local script
         so the engine does not spell it out in English letters.

    Layer 2 is entirely optional. Omit a language from institution.yaml and
    Sarvam's own pre-TTS normaliser (driven by target_language_code) handles it.
    """
    if not text:
        return text

    from institution import INSTITUTION

    # --- 1. Institution-specific terms, longest first -----------------------
    # Runs before the generic rules so a configured "iitm.ac.in" is matched
    # whole rather than being chopped up by the URL handling below.
    if lang_code:
        for pattern, replacement in INSTITUTION.pronunciation_for(lang_code):
            text = pattern.sub(replacement, text)

    # --- 2. Language-independent cleanup -----------------------------------
    # Only things Sarvam's own normaliser cannot do. Symbols like @, & , %
    # and currency are deliberately left alone: Sarvam expands them correctly
    # for the target language, and hardcoding English words for them here
    # would inject "at"/"and" into the middle of Tamil or Bengali speech.

    # A protocol prefix is never worth reading aloud.
    text = re.sub(r"https?://", "", text)

    # Long digit runs read better one digit at a time -- a phone number should
    # not be spoken as a single astronomical quantity. Amounts are shorter
    # than 5 digits once the brain writes them as words ("two lakh"), so this
    # does not catch money.
    text = re.sub(r"\b(\d{5,})\b", lambda m: " ".join(m.group(1)), text)

    return text


import asyncio
import base64
import json
import time

import websockets


class SarvamTTS:
    def __init__(self, api_key=None, lang=None, speaker=None):
        from config import SARVAM_API_KEY

        self.api_key = api_key or SARVAM_API_KEY
        if not self.api_key:
            raise RuntimeError(
                "SARVAM_API_KEY is not set. Get one at https://dashboard.sarvam.ai "
                "(new accounts get free credits) and put it in .env."
            )
        # One instance per session, so the language is fixed at construction.
        import languages
        from institution import INSTITUTION

        self.lang = lang if lang is not None else languages.get(INSTITUTION.default_language)
        self.speaker = speaker or languages.DEFAULT_SPEAKER

        self.ws = None
        self.listen_task = None
        self.ping_task = None
        # Transport callback: CallPipeline.send_audio, which knows whether
        # this session is a browser socket or a Twilio media stream.
        self.send_audio = None

        self.audio_finished_event = asyncio.Event()
        self.ttfb = 0
        self._current_start_time = 0
        self.is_connected = False # <--- NEW: Our own reliable state tracker
        self.closed = False
        # CallPipeline fires connect() as a task and then plays the welcome
        # clip; if the caller speaks before that task finishes, tell() sees
        # is_connected == False and reconnects. Without this lock both attempts
        # open a socket, the second overwrites self.ws, and the first leaks.
        self._connect_lock = asyncio.Lock()

    async def connect(self, send_audio):
        self.send_audio = send_audio

        async with self._connect_lock:
            await self._connect_locked()

    async def _connect_locked(self):
        # Check our own flag instead of the library's internal state
        if self.ws and self.is_connected:
            return
        if self.closed:
            return  # session is over; do not resurrect the socket

        uri = "wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v3&send_completion_event=true"
        try:
            self.ws = await websockets.connect(uri, additional_headers={"Api-Subscription-Key": self.api_key})
            self.is_connected = True # <--- MARK AS OPEN
            
            # 16000 Hz + LINEAR16 to match the pipeline. Any other codec
            # arrives compressed and gets forwarded to the client as noise.
            await self.ws.send(json.dumps({
                "type": "config",
                "data": {
                    "target_language_code": self.lang.sarvam,
                    "speaker": self.speaker,
                    "speech_sample_rate": "16000",
                    "output_audio_codec": "linear16"  # <--- THIS FIXES THE SCREAMING!
                }
            }))
            
            if self.listen_task: self.listen_task.cancel()
            if self.ping_task: self.ping_task.cancel()
            
            self.listen_task = asyncio.create_task(self._listen_for_audio())
            self.ping_task = asyncio.create_task(self._keep_alive_ping())
            print(f"✅ Sarvam WebSocket Connected ({self.lang.sarvam}, {self.speaker}, 16000Hz)")
        except Exception as e:
            self.is_connected = False
            print(f"❌ Sarvam Connection Failed: {e}")

    async def _keep_alive_ping(self):
        """Sends a ping every 20 seconds to prevent the 1-minute timeout"""
        try:
            while True:
                await asyncio.sleep(20) 
                if self.is_connected and self.ws:
                    try:
                        await self.ws.send(json.dumps({"type": "ping"}))
                    except Exception:
                        self.is_connected = False # Mark dead if ping fails
        except asyncio.CancelledError:
            pass 

    async def _listen_for_audio(self):
        try:
            while True:
                if not self.is_connected or not self.ws:
                    break
                    
                message = await self.ws.recv()
                response = json.loads(message)
                
                if response.get("type") == "audio":
                    if self._current_start_time != 0:
                        self.ttfb = int((time.time() - self._current_start_time) * 1000)
                        self._current_start_time = 0 
                        
                    audio_bytes = base64.b64decode(response["data"]["audio"])
                    if self.send_audio:
                        await self.send_audio(audio_bytes)
                        
                elif response.get("type") == "event" and response.get("data", {}).get("event_type") == "final":
                    self.audio_finished_event.set()
                    
        except websockets.exceptions.ConnectionClosed:
            print("🔌 Sarvam WS connection closed by server.")
            self.is_connected = False # <--- MARK AS CLOSED
            self.audio_finished_event.set() 
        except Exception as e:
            print(f"⚠️ Sarvam listener error: {e}")
            self.is_connected = False
            self.audio_finished_event.set()

    async def tell(self, text):
        """Called by your LLM to trigger speech"""
        
        # 1. AUTO-RECONNECT: Use our reliable flag!
        # Taking the same lock connect() uses means that if the initial
        # connect task is still in flight we wait for it rather than racing it.
        if not self.is_connected:
            async with self._connect_lock:
                if not self.is_connected:
                    print("⚠️ Sarvam disconnected. Auto-reconnecting...")
                    await self._connect_locked()

        if not self.ws or not self.is_connected:
            return 0
            
        # 2. Reset our trackers
        self.audio_finished_event.clear()
        self._current_start_time = time.time() 

        try:
            # 3. Send the text. Normalise first so URLs and acronyms are
            # spoken correctly rather than spelled out in English.
            await self.ws.send(json.dumps(
                {"type": "text",
                 "data": {"text": normalize_for_tts(text, self.lang.code)}}
            ))
            await self.ws.send(json.dumps({"type": "flush"}))

            # 4. Wait for completion with a SAFETY TIMEOUT (15s)
            try:
                await asyncio.wait_for(self.audio_finished_event.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                print("⚠️ Sarvam Timeout waiting for 'final' event.")
                
        except websockets.exceptions.ConnectionClosed:
            print("⚠️ Connection closed while sending text.")
            self.is_connected = False # Update flag if sending fails

        return self.ttfb
    
    async def close(self):
        """Called by call_pipeline.py on hangup"""
        self.closed = True  # stops tell() from re-opening a socket after hangup
        self.is_connected = False
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass
        if self.listen_task:
            self.listen_task.cancel()
        if self.ping_task:
            self.ping_task.cancel()