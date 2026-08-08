# llm/rag_check.py
"""Health check for the vector store. Run: python -m llm.rag_check"""
from llm.rag.embedder import embedder_instance
from llm.rag.store import get_chroma_client, get_collection


def check():
    print("Checking Brain Memory...")
    col = get_collection(get_chroma_client())

    count = col.count()
    print(f"Total memories: {count}")

    if count == 0:
        print("BRAIN IS EMPTY. Run: python -m llm.seed_brain")
        return False

    print("Brain is healthy.\n")

    # Query with our own embeddings, exactly the way retriever.py does.
    # (The old version passed query_texts=, which makes Chroma fall back to
    # its own default embedder -- a different vector space from the one the
    # documents were indexed in, so the results were meaningless.)
    for probe in ("engineering course fees", "B.Tech branches offered", "placement salary"):
        res = col.query(query_embeddings=embedder_instance.embed([probe]), n_results=1)
        docs = res["documents"][0] if res["documents"] else []
        snippet = docs[0][:110].replace("\n", " ") if docs else "(no match)"
        print(f"  '{probe}'\n    -> {snippet}...")

    return True


if __name__ == "__main__":
    check()
