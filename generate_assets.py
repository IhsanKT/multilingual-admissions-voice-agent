"""Render the reflex audio clips in assets/<lang>/ with Sarvam TTS.

These are pre-rendered so the line is never silent: `welcome` plays the instant
a session opens, and a random `wait*` clip covers the couple of seconds the
brain needs on a long question.

Pre-rendering is an OPTIMISATION, not a requirement -- CallPipeline.play_asset
synthesises any missing clip live. Run this to make a language instant.

    python generate_assets.py                # the institution's default language
    python generate_assets.py --lang ta hi   # specific languages
    python generate_assets.py --all          # all 11 (~77 clips, ~2 min)

Re-run after changing the assistant's name, the institution's name, or any
phrase in languages.py.
"""
import argparse
import asyncio
import base64
import json
import wave
from pathlib import Path

import websockets

import config
import languages
from config import SAMPLE_RATE, SARVAM_API_KEY

config.use_utf8_stdout()  # clip text is Indic; a redirected stdout would crash

from institution import INSTITUTION  # noqa: E402

URI = "wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v3&send_completion_event=true"
ASSET_ROOT = Path(__file__).resolve().parent / "assets"


async def synthesise(text: str, lang) -> bytes:
    async with websockets.connect(
        URI, additional_headers={"Api-Subscription-Key": SARVAM_API_KEY}
    ) as ws:
        await ws.send(json.dumps({
            "type": "config",
            "data": {
                "target_language_code": lang.sarvam,
                "speaker": languages.DEFAULT_SPEAKER,
                "speech_sample_rate": str(SAMPLE_RATE),
                # linear16, not the default -- anything else arrives compressed
                # and the pipeline would forward it as noise.
                "output_audio_codec": "linear16",
            },
        }))
        await ws.send(json.dumps({"type": "text", "data": {"text": text}}))
        await ws.send(json.dumps({"type": "flush"}))

        audio = b""
        while True:
            try:
                response = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
                break
            kind = response.get("type")
            if kind == "audio":
                audio += base64.b64decode(response["data"]["audio"])
            elif kind == "error":
                raise RuntimeError(str(response.get("data") or response)[:120])
            elif kind == "event" and response.get("data", {}).get("event_type") == "final":
                break
        return audio


async def render_language(code: str, retries: int = 2) -> int:
    lang = languages.get(code)
    out_dir = ASSET_ROOT / lang.code
    out_dir.mkdir(parents=True, exist_ok=True)

    institution = INSTITUTION.display_name(lang.code)
    assistant = INSTITUTION.assistant_in(lang.code)

    print(f"\n{lang.native}  ({lang.code} -> {lang.sarvam})")
    written = 0

    for name in languages.CLIP_NAMES:
        text = lang.clip_text(name, institution, assistant, INSTITUTION.website)

        audio = b""
        for attempt in range(retries + 1):
            try:
                audio = await synthesise(text, lang)
                if audio:
                    break
            except Exception as e:
                if attempt == retries:
                    print(f"  {name:9s} FAILED: {e}")
                else:
                    await asyncio.sleep(1.5)

        if not audio:
            continue

        path = out_dir / f"{name}.wav"
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(SAMPLE_RATE)
            f.writeframes(audio)

        print(f"  {name:9s} {len(audio):>7} bytes  {len(audio)/2/SAMPLE_RATE:5.2f}s")
        written += 1
        await asyncio.sleep(0.6)  # be polite to the API

    return written


async def main(codes):
    print(f"Institution : {INSTITUTION.name}")
    print(f"Assistant   : {INSTITUTION.assistant_name}")
    print(f"Rendering   : {', '.join(codes)}")

    total = 0
    for code in codes:
        total += await render_language(code)

    print(f"\n{total} clips written under {ASSET_ROOT}")
    print("Restart the server to load them.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", nargs="+", metavar="CODE",
                        help="language codes to render (default: the institution's)")
    parser.add_argument("--all", action="store_true", help="render every language")
    args = parser.parse_args()

    if not SARVAM_API_KEY:
        raise SystemExit("SARVAM_API_KEY is not set. Add it to .env first.")

    if args.all:
        selected = list(languages.LANGUAGES)
    elif args.lang:
        unknown = [c for c in args.lang if not languages.is_supported(c)]
        if unknown:
            raise SystemExit(
                f"Unknown language code(s): {', '.join(unknown)}\n"
                f"Available: {', '.join(languages.LANGUAGES)}"
            )
        selected = args.lang
    else:
        selected = [INSTITUTION.default_language]

    asyncio.run(main(selected))
