# llm/guardrails.py
"""A cheap safety net over the brain's answer.

Scope changed with the move to Gemini. The old version did two checks:

  1. a numeric check -- reject any digit not present verbatim in the context
  2. a groundedness check -- cosine similarity between the English answer and
     the English context, using the intent detector's MiniLM

(2) is gone. The answer is now Malayalam while the corpus is English, so an
English MiniLM comparing them measures nothing. Gemini is also far better at
staying inside the provided [DATA] than the local Phi-4 this was written to
police.

(1) stays, because a fabricated fee or intake number is the failure that
actually matters on an admissions line -- but loosened so it stops firing on
ordinary conversational numbers.
"""
import re
import unicodedata

# Years, class levels, small counts and durations turn up in normal speech
# ("2 years", "12th standard") and should never trip the guard.
SAFE_NUMBERS = {str(n) for n in range(0, 13)}
SAFE_NUMBERS |= {str(y) for y in range(2020, 2036)}


def _to_ascii_digits(text: str) -> str:
    """Rewrite every Unicode decimal digit as its ASCII equivalent.

    [FIX] Python's `\\d` matches Devanagari, Malayalam, Tamil and every other
    Unicode decimal digit, not just 0-9. So a perfectly grounded reply that
    wrote a fee as "२००००० रुपये" produced the token "२०००००", which can never
    appear in an English corpus -- the guard fired and the caller heard the
    "I don't have that" clip instead of the right answer. Normalising both
    sides to ASCII first makes the comparison mean what it was always meant to.
    """
    return "".join(
        str(unicodedata.digit(ch)) if ch.isdigit() and not ch.isascii() else ch
        for ch in text
    )


def apply_guardrails(response: str, intent: str, rag_docs: list, language=None):
    """Return an override string when the answer looks unsafe, else None.

    The override text is the language's own `fallback` phrase, so a tripped
    guardrail is spoken in the caller's language rather than a hardcoded one.
    """
    if intent == "general" or not rag_docs:
        return None

    context = _to_ascii_digits(" ".join(rag_docs))
    # Strip separators so "1,50,000" in the answer matches "150000" in the
    # context and vice versa.
    context_digits = re.sub(r"[,\s]", "", context)

    for num in re.findall(r"\d+", _to_ascii_digits(response)):
        if num in SAFE_NUMBERS or len(num) < 2:
            continue
        if num in context or num in context_digits:
            continue
        print(f"GUARDRAIL: '{num}' is not in the retrieved context.")
        return _unverified_message(language)

    return None


def _unverified_message(language) -> str:
    from institution import INSTITUTION

    if language is None:
        import languages
        language = languages.get(INSTITUTION.default_language)

    return language.clip_text(
        "fallback",
        INSTITUTION.display_name(language.code),
        INSTITUTION.assistant_in(language.code),
        INSTITUTION.website,
    )
