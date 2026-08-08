# backend/stt_groq.py
"""Speech-to-text on Groq's free tier, in any language Whisper supports.

Replaces the original local faster-whisper worker, which needed CUDA and a
multi-GB model directory. This needs neither. Free tier at time of writing:
20 req/min, 2000 req/day, 28,800 audio-seconds/day (~5,700 conversational
turns).

Contract: `await stt.transcribe(pcm, sample_rate, language)`
          -> (text, confidence, detected_language)
"""
import asyncio
import io
import logging
import math
import wave

from config import GROQ_API_KEY, GROQ_STT_MODEL

# Groq rejects clips under ~0.01 s; the VAD floor in call_pipeline is already
# 4000 bytes (0.125 s at 16 kHz) but guard anyway.
MIN_BYTES = 2000


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw mono PCM16 in a WAV container, in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm_bytes)
    return buf.getvalue()


class GroqSTT:
    def __init__(self, model: str = None, max_concurrent: int = 3):
        self.model = model or GROQ_STT_MODEL
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Get a free key at "
                "https://console.groq.com/keys and put it in .env"
            )
        from groq import AsyncGroq

        self.client = AsyncGroq(api_key=GROQ_API_KEY)
        # Free tier is 20 req/min; cap in-flight requests so a burst of
        # utterances cannot trip the rate limit.
        self.limiter = asyncio.Semaphore(max_concurrent)
        print(f"Groq STT ready: {self.model}")

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000,
                         language: str = "en"):
        """Transcribe one utterance.

        `language` is a Whisper ISO code (see languages.py -- note Odia is
        `or` here but `od-IN` for Sarvam). Passing it explicitly rather than
        letting Whisper auto-detect is markedly more accurate on the short,
        noisy clips a VAD produces.

        -> (text, confidence, detected_language)
        """
        if not audio_bytes or len(audio_bytes) < MIN_BYTES:
            return "", 0.0, language

        async with self.limiter:
            try:
                wav_bytes = pcm_to_wav(audio_bytes, sample_rate)
                resp = await self.client.audio.transcriptions.create(
                    file=("utterance.wav", wav_bytes, "audio/wav"),
                    model=self.model,
                    language=language,
                    response_format="verbose_json",
                    temperature=0.0,
                )
            except Exception as e:
                logging.error(f"Groq STT failed: {e}")
                return "", 0.0, language

        text = (getattr(resp, "text", "") or "").strip()
        detected = getattr(resp, "language", None) or language
        return text, self._confidence(resp), detected

    @staticmethod
    def _confidence(resp) -> float:
        """Pseudo-confidence in [0,1] from segment avg_logprob, matching what
        the old faster-whisper worker produced so the "good/low/failed"
        thresholds in call_pipeline still mean the same thing."""
        segments = getattr(resp, "segments", None) or []
        logprobs = []
        for seg in segments:
            value = seg.get("avg_logprob") if isinstance(seg, dict) else getattr(seg, "avg_logprob", None)
            if value is not None:
                logprobs.append(value)

        if not logprobs:
            return 1.0 if getattr(resp, "text", "").strip() else 0.0

        avg = sum(logprobs) / len(logprobs)
        return math.exp(avg) if avg < 0 else 1.0
