# llm/llm_engine.py
"""The brain, on free-tier cloud APIs.

Two calls per turn:

  1. analyze()  -- caller utterance in, {intent, search_query_en} out.
  2. respond()  -- English RAG context in, reply in the caller's language out.

Gemini is natively multilingual, so the corpus can stay in English while the
conversation happens in any of the languages in languages.py -- only the RAG
*query* is translated, never the answer.

PROVIDER FALLBACK
Gemini's free tier is metered per day, per model, and it is small: measured at
20 requests/day for gemini-3.5-flash. At two calls per turn that is ten
conversations before everything 429s. So every call tries Gemini first and
falls back to Groq (a much larger free allowance) on a quota error, which keeps
the assistant answering instead of reciting the fallback clip.

Quality note from measurement: gemini-3.1-flash-lite writes amounts as spoken
words in the target script ("രണ്ടു ലക്ഷം രൂപ"), which a speech engine reads
correctly. Groq's Llama writes bare digits ("200000 രൂപ"). Gemini first is
deliberate.
"""
import asyncio
import json
import logging

from config import (GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY,
                    GROQ_BRAIN_MODEL)
from llm.prompt import build_prompt

_gemini = None
_groq = None

# Must stay in sync with INTENT_TO_TOPIC in llm/brain.py.
INTENTS = ["seat", "fee", "placement", "eligibility", "courses", "general"]

_ANALYZE_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "search_query_en": {"type": "string"},
        "transcript_en": {"type": "string"},
    },
    "required": ["intent", "search_query_en", "transcript_en"],
}

_ANALYZE_SYSTEM = """You triage incoming questions for the admissions helpline of
{institution}{location}. The caller speaks {language}; the knowledge base is
written in English.

Return JSON with exactly three fields:

- "intent": the closest match from the allowed list.
    seat        = availability, vacancy, intake, seat matrix, quota
    fee         = fees, cost, payment, scholarships, waivers
    placement   = placements, salaries, packages, recruiters, internships
    eligibility = cut-offs, closing ranks, entrance exams, criteria
    courses     = which branches/programmes/departments are offered
    general     = greetings, location, hostel, campus, contact, anything else

- "search_query_en": a keyword-style ENGLISH query for a vector search over
  the institution's documents. Expand what the caller implied rather than
  translating word for word -- "what branches are there?" should become
  "list of B.Tech engineering programs, branches and departments offered".
  Speech-to-text on a phone line is noisy; if a word looks garbled, infer the
  most likely admissions term.{domain_terms}

- "transcript_en": a plain English translation of what the caller said, for logs.

Return only the JSON object, with no code fences."""

_RESPOND_SUFFIX = """

### LANGUAGE (CRITICAL)
Reply in {language} only, written in its own script. The [DATA] section above is
in English -- translate the facts you use into natural spoken {language}. Never
emit English sentences.

Write amounts as spoken {language} words, not bare digits: the equivalent of
"two lakh rupees" rather than "200000". Write proper nouns and acronyms in the
{language} script so a speech synthesiser reads them correctly rather than
spelling them out letter by letter in English.

Plain sentences only -- no markdown, no bullet points, no asterisks.
"""


def _analyze_system(institution, language) -> str:
    terms = institution.domain_terms.strip()
    return _ANALYZE_SYSTEM.format(
        institution=institution.name,
        location=f", {institution.location}" if institution.location else "",
        language=language.name,
        domain_terms=(
            f"\n  Terms that come up often here: {terms}." if terms else ""
        ),
    )


# --------------------------------------------------------------------------
# Clients
# --------------------------------------------------------------------------

def _gemini_client():
    global _gemini
    if _gemini is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai

        _gemini = genai.Client(api_key=GEMINI_API_KEY)
        print(f"Brain: {GEMINI_MODEL} (Gemini), fallback {GROQ_BRAIN_MODEL} (Groq)")
    return _gemini


def _groq_client():
    global _groq
    if _groq is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set")
        from groq import AsyncGroq

        _groq = AsyncGroq(api_key=GROQ_API_KEY)
    return _groq


def _is_quota_error(exc) -> bool:
    text = str(exc)
    return (
        "RESOURCE_EXHAUSTED" in text
        or "429" in text
        or "quota" in text.lower()
        or "rate limit" in text.lower()
    )


# thinking_budget=0 halves latency, but Gemini 3.6 / flash-latest reject it.
# Probe once, remember the answer.
_supports_thinking_budget = None


def _gemini_config(**kwargs):
    from google.genai import types

    if _supports_thinking_budget is False:
        return types.GenerateContentConfig(**kwargs)
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0), **kwargs
    )


async def _gemini_generate(contents, **config_kwargs):
    global _supports_thinking_budget
    client = _gemini_client()
    try:
        resp = await client.aio.models.generate_content(
            model=GEMINI_MODEL, contents=contents, config=_gemini_config(**config_kwargs)
        )
        if _supports_thinking_budget is None:
            _supports_thinking_budget = True
        return (resp.text or "").strip()
    except Exception as e:
        if _supports_thinking_budget is not None or "INVALID_ARGUMENT" not in str(e):
            raise
        logging.info(f"{GEMINI_MODEL} rejects thinking_budget=0; retrying without it.")
        _supports_thinking_budget = False
        resp = await client.aio.models.generate_content(
            model=GEMINI_MODEL, contents=contents, config=_gemini_config(**config_kwargs)
        )
        return (resp.text or "").strip()


async def _groq_generate(system, user, max_tokens=512, json_mode=False):
    resp = await _groq_client().chat.completions.create(
        model=GROQ_BRAIN_MODEL,
        messages=(
            ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": user}]
        ),
        max_tokens=max_tokens,
        temperature=0.3,
        **({"response_format": {"type": "json_object"}} if json_mode else {}),
    )
    return (resp.choices[0].message.content or "").strip()


def _loads(raw: str) -> dict:
    """Parse JSON that may arrive wrapped in a code fence."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        raw = raw[4:] if raw.lower().startswith("json") else raw
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in model output: {raw[:120]}")
    return json.loads(raw[start:end + 1])


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

async def analyze(text: str, language, institution) -> dict:
    """Caller utterance -> {"intent", "search_query_en", "transcript_en"}."""
    fallback = {"intent": "general", "search_query_en": text, "transcript_en": ""}
    system = _analyze_system(institution, language)
    contents = f"Caller said ({language.name}): {text}"

    try:
        raw = await _gemini_generate(
            contents,
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=_ANALYZE_SCHEMA,
            max_output_tokens=256,
        )
    except asyncio.CancelledError:
        raise
    except Exception as e:
        if not _is_quota_error(e) or not GROQ_API_KEY:
            logging.error(f"analyze failed: {e}")
            return fallback
        logging.warning("Gemini quota hit on analyze; falling back to Groq.")
        try:
            raw = await _groq_generate(system, contents, 256, json_mode=True)
        except Exception as e2:
            logging.error(f"Groq analyze fallback failed: {e2}")
            return fallback

    try:
        data = _loads(raw)
    except Exception as e:
        logging.error(f"analyze returned unparseable JSON: {e}")
        return fallback

    if data.get("intent") not in INTENTS:
        data["intent"] = "general"
    if not data.get("search_query_en"):
        data["search_query_en"] = text
    data.setdefault("transcript_en", "")
    return data


async def respond(text: str, rag_docs: list, history: list, snapshot: str,
                  language, institution) -> str:
    """Grounded answer in the caller's language, or "" so the pipeline plays a
    fallback clip instead of speaking an error string."""
    prompt = (
        build_prompt(text, rag_docs, history, snapshot, institution, language)
        + _RESPOND_SUFFIX.format(language=language.name)
    )

    try:
        return await _gemini_generate(prompt, max_output_tokens=512)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        if not _is_quota_error(e) or not GROQ_API_KEY:
            logging.error(f"respond failed: {e}")
            return ""
        logging.warning("Gemini quota hit on respond; falling back to Groq.")
        try:
            return await _groq_generate(None, prompt, 512)
        except Exception as e2:
            logging.error(f"Groq respond fallback failed: {e2}")
            return ""


async def extract_facts(transcript: str) -> dict:
    """Post-call memory extraction. Only called when the DB is enabled."""
    schema = {
        "type": "object",
        "properties": {
            "user_name": {"type": "string"},
            "course_interest": {"type": "string"},
            "motivation_or_notes": {"type": "string"},
            "wants_consultation": {"type": "boolean"},
            "qualification": {"type": "string"},
        },
        "required": ["wants_consultation"],
    }
    contents = (
        "Extract facts about the caller from this admissions helpline "
        "transcript. Use an empty string for anything not stated.\n\n"
        f"{transcript}"
    )
    try:
        raw = await _gemini_generate(
            contents,
            response_mime_type="application/json",
            response_schema=schema,
            max_output_tokens=256,
        )
        return _loads(raw)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logging.error(f"extract_facts failed: {e}")
        return {}
