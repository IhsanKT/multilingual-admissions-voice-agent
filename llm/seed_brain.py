# llm/seed_brain.py
"""Build the ChromaDB vector store from the institution's corpus.

    python -m llm.seed_brain

Every supported file in `corpus_dir` (set in institution.yaml, default `data/`)
is indexed. There is no file list to maintain: drop your college's documents
in and re-run.
"""
import shutil
from pathlib import Path

import config

config.use_utf8_stdout()

from institution import INSTITUTION  # noqa: E402
from llm.rag.ingest_docs import ingest_document
from llm.rag.ingest_qa import ingest_qa_file
from llm.rag.store import release_clients

# llm/rag/loader.py dispatches on these.
SUPPORTED = {".txt", ".md", ".pdf", ".docx", ".json"}

STORE_DIR = Path("rag_db")


def discover(corpus_dir: Path):
    """Every indexable file in the corpus directory, sorted for stable ids."""
    if not corpus_dir.is_dir():
        return []
    return sorted(
        p for p in corpus_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith(".")
    )


def train():
    corpus_dir = INSTITUTION.corpus_path()
    print(f"Institution : {INSTITUTION.name}")
    print(f"Corpus      : {corpus_dir}")

    files = discover(corpus_dir)
    if not files:
        print(f"\nNo indexable files found in {corpus_dir}.")
        print(f"Supported extensions: {', '.join(sorted(SUPPORTED))}")
        return 0

    if STORE_DIR.exists():
        # Chroma caches clients process-wide and each holds the store's SQLite
        # file open, so on Windows the rmtree below fails with WinError 32
        # unless we let go of them first.
        release_clients()
        try:
            shutil.rmtree(STORE_DIR)
            print("Old memory wiped.")
        except PermissionError:
            print(
                f"\nCould not delete {STORE_DIR} -- another process is using it.\n"
                "Stop the server (it holds the store open) and re-run.\n"
            )
            raise

    print(f"Found {len(files)} file(s)\n")
    total = 0
    failed = []
    for path in files:
        source = path.stem
        # One unreadable file must not cost you the whole corpus: a single
        # password-protected PDF or a scan with no text layer used to abort
        # the run and leave the store wiped but empty.
        try:
            # Files whose name marks them as Q&A get the pair-aware parser; the
            # generic chunker handles everything else.
            if "q&a" in path.name.lower() or "faq" in path.name.lower():
                total += ingest_qa_file(str(path), source) or 0
            else:
                total += ingest_document(str(path), source) or 0
        except Exception as e:
            failed.append((path.name, f"{type(e).__name__}: {e}"))
            print(f"  SKIPPED {path.name} -- {type(e).__name__}: {e}")

    if failed:
        print(f"\n{len(failed)} file(s) could not be indexed:")
        for name, reason in failed:
            print(f"  - {name}: {reason}")

    print(f"\nDone. {total} chunks in the store.")
    print("Verify with: python -m llm.rag_check")
    return total


if __name__ == "__main__":
    train()
