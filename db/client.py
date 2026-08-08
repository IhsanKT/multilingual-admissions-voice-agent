# db/client.py
"""Supabase client.

The whole database layer is OPTIONAL. When SUPABASE_URL / SUPABASE_KEY are
unset, `is_enabled()` returns False and every repo helper short-circuits to a
safe default, so the voice pipeline runs with no cloud database at all.
"""
import logging

from config import DB_ENABLED, SUPABASE_KEY, SUPABASE_URL

supabase = None
_warned = False


def is_enabled() -> bool:
    """True when Supabase is configured. Logs the skip reason once."""
    global _warned
    if not DB_ENABLED and not _warned:
        logging.info(
            "Supabase not configured (SUPABASE_URL/SUPABASE_KEY empty) - "
            "call logging is disabled. The voice pipeline is unaffected."
        )
        _warned = True
    return DB_ENABLED


def init_supabase():
    """Return a live client, or None when the DB is disabled."""
    global supabase
    if not is_enabled():
        return None
    if supabase is None:
        from supabase import create_client

        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    return supabase
