# llm/rag/store.py
import chromadb

DEFAULT_PATH = "rag_db"


def get_chroma_client(persist_path=DEFAULT_PATH):
    return chromadb.PersistentClient(path=persist_path)


def get_collection(client, name="admission"):
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def release_clients():
    """Drop Chroma's cached clients so the store directory can be deleted.

    Chroma keeps a process-wide cache of PersistentClients, each holding an
    open handle to the store's SQLite file. On Windows that makes
    `shutil.rmtree(rag_db)` fail with WinError 32 -- which is exactly what a
    re-seed does first. Clearing the cache closes the handles.

    Call this before deleting or replacing the store.
    """
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        return True
    except Exception:
        # Older/newer chromadb may move this; deletion will simply fail loudly
        # and seed_brain reports the real reason.
        return False
