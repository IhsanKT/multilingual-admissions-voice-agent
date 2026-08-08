"""Loads institution.yaml -- everything about *which college this is*.

Kept separate from config.py on purpose: config.py holds secrets and runtime
settings that come from .env, this holds the content that a college edits by
hand and checks into their fork.
"""
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml

# Import for the side effect of loading .env, so INSTITUTION_FILE can be set
# there as well as in the real environment.
import config  # noqa: F401

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.getenv("INSTITUTION_FILE") or (ROOT / "institution.yaml"))

# Used when institution.yaml is missing entirely, so the app still boots and
# the /health endpoint can say what is wrong.
_DEFAULTS = {
    "institution": {
        "name": "Your Institution",
        "short_name": "Your Institution",
        "website": "example.edu",
        "location": "",
        "names": {},
    },
    "assistant": {"name": "Assistant", "tagline": "Admissions Assistant"},
    "prompt": {"consultation_ask": "your details", "domain_terms": ""},
    "corpus_dir": "data",
    "default_language": "en",
    "pronunciation": {},
}


@dataclass
class Institution:
    name: str
    short_name: str
    website: str
    location: str
    names: Dict[str, str] = field(default_factory=dict)

    assistant_name: str = "Assistant"
    assistant_tagline: str = "Admissions Assistant"
    assistant_names: Dict[str, str] = field(default_factory=dict)

    consultation_ask: str = "your details"
    domain_terms: str = ""

    corpus_dir: str = "data"
    default_language: str = "en"
    pronunciation: Dict[str, Dict[str, str]] = field(default_factory=dict)

    loaded_from: str = ""

    # -- helpers ----------------------------------------------------------

    def display_name(self, lang_code: str) -> str:
        """The institution's name in a given language's script, if provided."""
        return self.names.get(lang_code) or self.short_name

    def assistant_in(self, lang_code: str) -> str:
        """The assistant's name in a given language's script, if provided."""
        return self.assistant_names.get(lang_code) or self.assistant_name

    def corpus_path(self) -> Path:
        p = Path(self.corpus_dir)
        return p if p.is_absolute() else ROOT / p

    def pronunciation_for(self, lang_code: str) -> List[tuple]:
        """(compiled pattern, replacement) pairs for one language.

        Longest term first so "IIT Madras" is not eaten by the "IIT" rule.
        """
        terms = self.pronunciation.get(lang_code) or {}
        pairs = []
        for term in sorted(terms, key=len, reverse=True):
            # \b does not work next to a dot, so only add boundaries where the
            # edge characters are word characters (handles "iitm.ac.in").
            left = r"\b" if term[:1].isalnum() else ""
            right = r"\b" if term[-1:].isalnum() else ""
            pattern = re.compile(left + re.escape(term) + right, re.IGNORECASE)
            pairs.append((pattern, str(terms[term])))
        return pairs

    def describe(self) -> dict:
        return {
            "name": self.name,
            "short_name": self.short_name,
            "website": self.website,
            "location": self.location,
            "assistant": self.assistant_name,
            "tagline": self.assistant_tagline,
            "default_language": self.default_language,
        }


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load(path: Path = None) -> Institution:
    path = Path(path) if path else CONFIG_PATH
    raw = {}
    if path.exists():
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as e:
            logging.error(f"Could not parse {path.name}: {e}. Using defaults.")
    else:
        logging.warning(f"{path} not found. Using placeholder institution details.")

    data = _merge(_DEFAULTS, raw)
    inst, asst, prm = data["institution"], data["assistant"], data["prompt"]

    return Institution(
        name=inst.get("name") or "Your Institution",
        short_name=inst.get("short_name") or inst.get("name") or "Your Institution",
        website=(inst.get("website") or "").strip(),
        location=inst.get("location") or "",
        names=inst.get("names") or {},
        assistant_name=asst.get("name") or "Assistant",
        assistant_tagline=asst.get("tagline") or "Admissions Assistant",
        assistant_names=asst.get("names") or {},
        consultation_ask=prm.get("consultation_ask") or "your details",
        domain_terms=prm.get("domain_terms") or "",
        corpus_dir=data.get("corpus_dir") or "data",
        default_language=(data.get("default_language") or "en").strip().lower(),
        pronunciation=data.get("pronunciation") or {},
        loaded_from=str(path),
    )


# Module-level singleton. Call reload() in tests that swap the file.
INSTITUTION = load()


def reload(path: Path = None) -> Institution:
    global INSTITUTION
    INSTITUTION = load(path)
    return INSTITUTION
