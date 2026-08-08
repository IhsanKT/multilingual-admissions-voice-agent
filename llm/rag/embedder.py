# llm/rag/embedder.py
"""Sentence embeddings for RAG retrieval and the groundedness guardrail.

Uses ChromaDB's bundled ONNX build of all-MiniLM-L6-v2 rather than
sentence-transformers. Same model, same 384-dim vectors, but it runs on
onnxruntime -- which we already need for the Silero VAD -- so the project
does not depend on torch at all. That matters on a CPU-only laptop.

The model (~80 MB) is downloaded once on first use and cached under
~/.cache/chroma/onnx_models/.
"""
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2 (ONNX)"


def _load_embedding_function():
    """chromadb has moved this class around between releases."""
    try:
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
    except ImportError:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2  # type: ignore
    return ONNXMiniLM_L6_V2()


class Embedder:
    def __init__(self):
        print(f"Loading Embedding Model: {MODEL_NAME}...")
        self._fn = _load_embedding_function()

    def embed(self, texts):
        """texts: str | list[str] -> list[list[float]] (L2-normalised)."""
        if isinstance(texts, str):
            texts = [texts]
        texts = [t if t and t.strip() else " " for t in texts]

        vectors = np.asarray(self._fn(texts), dtype=np.float32)

        # Normalise so a plain dot product is cosine similarity. Chroma's
        # collection uses hnsw:space=cosine, and guardrails.py relies on this.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-12)
        return vectors.tolist()


# --- SINGLETON ---
# Imported by the retriever, the ingest scripts and the guardrail so the
# model is loaded exactly once per process.
embedder_instance = Embedder()


def cosine_similarity(a, b) -> np.ndarray:
    """Cosine similarity between two batches of already-normalised vectors.
    Returns an (len(a), len(b)) matrix."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    return a @ b.T
