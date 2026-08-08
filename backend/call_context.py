# backend/call_context.py
import languages
from institution import INSTITUTION


class CallContext:
    """Per-session state. `lang` is fixed when the session opens and is what
    every downstream stage (STT, brain, TTS, assets) keys off."""

    def __init__(self, uuid: str, phone: str, lang_code: str = None):
        self.uuid = uuid
        self.phone = phone
        self.call_id = None
        self.caller_id = None
        self.lang = languages.get(lang_code or INSTITUTION.default_language)
