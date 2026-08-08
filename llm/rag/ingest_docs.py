# llm/rag/ingest_docs.py
import uuid
from collections import Counter

from llm.rag.chunker import chunk_text
from llm.rag.clean import is_useful, strip_boilerplate, topic_for
from llm.rag.embedder import embedder_instance
from llm.rag.loader import load_file
from llm.rag.store import get_chroma_client, get_collection


def ingest_document(path, source, topic=None) -> int:
    """Index one document.

    `topic` is now only a fallback. Each chunk is tagged by its own content
    (see llm/rag/clean.py) so the retriever's per-intent topic filter has real
    values to match -- tagging a whole file "general" meant a search filtered
    to topic="fees" matched nothing at all.
    """
    client = get_chroma_client()
    col = get_collection(client)

    text = strip_boilerplate(load_file(path))
    chunks = [c for c in chunk_text(text) if is_useful(c)]
    if not chunks:
        print(f"  No usable chunks in {path}")
        return 0

    topics = [topic_for(c, default=topic or "general") for c in chunks]
    embeddings = embedder_instance.embed(chunks)

    col.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {"source": source, "topic": t, "type": "doc"} for t in topics
        ],
    )
    spread = ", ".join(f"{k}={v}" for k, v in sorted(Counter(topics).items()))
    print(f"  Ingested {len(chunks)} chunks from {path}  [{spread}]")
    return len(chunks)
