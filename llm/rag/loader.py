# llm/rag/loader.py
"""Read one corpus file into plain text.

Everything a college drops into `data/` comes through here, so this has to
survive whatever a real office actually has on disk: files saved by Notepad
(UTF-8 with a BOM), exported from Word as "plain text" (cp1252 on a Windows
machine), and extensions in any case (`Prospectus.PDF`).
"""
import json
from pathlib import Path

from PyPDF2 import PdfReader
from docx import Document

# Tried in order. utf-8-sig strips a BOM when there is one and behaves exactly
# like utf-8 when there is not; cp1252 is the Windows "ANSI" default and never
# fails, so it terminates the chain.
ENCODINGS = ("utf-8-sig", "cp1252")


def read_text(path) -> str:
    """Decode a text file without guessing wrong and silently mangling it.

    Reading bytes and decoding explicitly matters more than it looks: the old
    `Path.read_text()` with no encoding used the machine's locale, so a UTF-8
    file on a Windows box decoded as cp1252 and produced mojibake with no
    error at all -- indexed, embedded and eventually read aloud.
    """
    raw = Path(path).read_bytes()
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    # cp1252 maps almost every byte, so this is close to unreachable.
    return raw.decode("utf-8", errors="replace")


def load_txt(path):
    return read_text(path)


def load_pdf(path):
    reader = PdfReader(path)
    # extract_text() returns None for pages with no text layer (scans, images).
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_docx(path):
    return "\n".join(para.text for para in Document(path).paragraphs)


def load_json(path):
    return json.dumps(json.loads(read_text(path)), indent=2, ensure_ascii=False)


def load_file(path):
    # Case-insensitive: llm/seed_brain.py discovers files by lowercased suffix,
    # so "Prospectus.PDF" gets this far and must not fall through to load_txt.
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".json":
        return load_json(path)
    if suffix == ".docx":
        return load_docx(path)
    return load_txt(path)
