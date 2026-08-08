# session/session_store.py
"""In-RAM conversation memory, keyed by caller identity.

Optionally mirrors to Supabase in the background. With no Supabase client
attached (the default) it is purely a process-local cache, which is all the
browser demo needs.
"""
import asyncio
import logging
from collections import OrderedDict

# Every browser session gets its own synthetic identity ("browser-<uuid>"), so
# the cache gained one permanent entry per visitor and never gave any back. A
# bounded LRU keeps a long-running server flat; phone callers, who reconnect
# under the same number, still get their history for as long as it is warm.
MAX_SESSIONS = 500


class SessionStore:
    def __init__(self, url=None, key=None, max_sessions: int = MAX_SESSIONS):
        self.cache = OrderedDict()
        self.max_sessions = max_sessions
        self.queue = asyncio.Queue()
        self.supabase = None
        self._worker = None

        # Requires a running loop. Constructed inside the FastAPI lifespan,
        # so there is one -- but degrade gracefully if built from sync code.
        try:
            self._worker = asyncio.create_task(self._sync_worker())
        except RuntimeError:
            logging.debug("SessionStore: no running loop, sync worker not started.")

    def get_session(self, phone):
        if phone not in self.cache:
            self.cache[phone] = {"history": [], "metadata": {}}
            while len(self.cache) > self.max_sessions:
                self.cache.popitem(last=False)  # evict least recently used
        else:
            self.cache.move_to_end(phone)
        return self.cache[phone]

    def update_session(self, phone, data):
        self.get_session(phone).update(data)

    def persist_later(self, phone):
        self.queue.put_nowait(phone)

    async def _persist(self, phone):
        """Write one session through to Supabase. No-op without a client."""
        session = self.cache.get(phone)
        if not session or not self.supabase:
            return
        try:
            await asyncio.to_thread(
                self.supabase.table("sessions").upsert({"phone": phone, **session}).execute
            )
        except Exception as e:
            logging.warning(f"Session persist failed for {phone}: {e}")

    async def _sync_worker(self):
        while True:
            phone = await self.queue.get()
            try:
                await self._persist(phone)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logging.warning(f"Session sync worker error: {e}")

    async def flush_all(self):
        # Previously called self._persist(phone), which did not exist --
        # any shutdown flush raised AttributeError.
        for phone in list(self.cache.keys()):
            await self._persist(phone)

    async def close(self):
        await self.flush_all()
        if self._worker:
            self._worker.cancel()
