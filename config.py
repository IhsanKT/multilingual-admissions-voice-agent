"""Central settings. Loads `.env` from the repo root exactly once.

Every module reads its keys from here rather than calling load_dotenv()
itself, so there is a single place to look when something is unconfigured.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent


def use_utf8_stdout():
    """Make stdout/stderr UTF-8 safe.

    Banners and pipeline logs contain emoji and Indic text. On Windows the
    console falls back to cp1252 whenever output is redirected (a pipe, a log
    file, a CI runner), and printing those characters raises
    UnicodeEncodeError. backend/call_pipeline.py prints at import time, so this
    has to happen on import of config -- the module everything else imports --
    rather than only at the CLI entry points.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass  # already wrapped, or captured by a test harness


use_utf8_stdout()

# Repo-root .env is the canonical location. db/.env is still read afterwards
# so an existing install that put Supabase creds there keeps working.
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / "db" / ".env", override=False)

# [FIX] A stale SSL_CERT_FILE pointing at a deleted file breaks every https
# call in the process. Drop it so Python falls back to the system CA store.
_cert = os.environ.get("SSL_CERT_FILE")
if _cert and not os.path.exists(_cert):
    del os.environ["SSL_CERT_FILE"]

# --- Providers ---
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Measured on a fresh free-tier key:
#   gemini-2.5-flash / -lite  404, gated to pre-existing users
#   gemini-3.5-flash          only 20 requests PER DAY -- ~10 conversations
#   gemini-3.1-flash-lite     usable quota, ~0.9 s/call, best Malayalam
# flash-lite also writes amounts as spoken words ("രണ്ടു ലക്ഷം രൂപ") rather
# than bare digits, which matters because everything here is read aloud.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()

# Brain fallback when Gemini's daily quota runs out. Groq's free allowance is
# far larger, so the assistant keeps answering instead of reciting the
# "I don't have that" clip for the rest of the day.
GROQ_BRAIN_MODEL = os.getenv("GROQ_BRAIN_MODEL", "llama-3.3-70b-versatile").strip()
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip()

# --- Database (optional) ---
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
DB_ENABLED = bool(SUPABASE_URL and SUPABASE_KEY)

# --- Server ---
# 8000 is a popular default and often already taken by another project.
HOST = os.getenv("HOST", "0.0.0.0").strip()
PORT = int(os.getenv("PORT", "8100"))

# --- Audio constants shared by the VAD, the assets and both transports ---
SAMPLE_RATE = 16000
CHUNK_BYTES = 1280  # 40 ms of 16 kHz mono PCM16


def describe() -> dict:
    """Provider readiness, for the /health endpoint and startup logging."""
    return {
        "stt_groq": bool(GROQ_API_KEY),
        "brain_gemini": bool(GEMINI_API_KEY),
        "tts_sarvam": bool(SARVAM_API_KEY),
        "database": DB_ENABLED,
    }


def missing_required() -> list:
    """Keys the pipeline cannot answer a single question without."""
    missing = []
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY (speech-to-text)")
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY (brain)")
    if not SARVAM_API_KEY:
        missing.append("SARVAM_API_KEY (text-to-speech)")
    return missing
