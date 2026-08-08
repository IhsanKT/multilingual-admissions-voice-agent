# db/call_repo.py
import hashlib
import logging
import uuid

from db.client import init_supabase, is_enabled


def _hash_phone(phone: str) -> str:
    return hashlib.sha256(phone.encode()).hexdigest()


def start_call(session_uuid: str, phone: str, language: str = "en"):
    """Return (call_id, caller_id).

    Always returns a usable pair -- when the DB is disabled or errors, the IDs
    are locally generated so the pipeline (which threads call_id through every
    later step) keeps working.
    """
    local_ids = (f"local-{session_uuid}", f"local-caller-{_hash_phone(phone)[:12]}")
    if not is_enabled():
        return local_ids

    try:
        sb = init_supabase()
        phone_hash = _hash_phone(phone)

        caller = sb.table("caller_profiles").select("*").eq("phone_hash", phone_hash).execute()
        if caller.data:
            caller_id = caller.data[0]["id"]
            sb.table("caller_profiles").update(
                {"last_seen": "now()", "total_calls": caller.data[0]["total_calls"] + 1}
            ).eq("id", caller_id).execute()
        else:
            res = sb.table("caller_profiles").insert(
                {"phone_hash": phone_hash, "total_calls": 1}
            ).execute()
            caller_id = res.data[0]["id"]

        call = sb.table("call_sessions").insert({
            "freeswitch_uuid": session_uuid,
            "phone_hash": phone_hash,
            "status": "ongoing",
            "handled_by": "ai",
            "language_detected": language,
        }).execute()
        return call.data[0]["id"], caller_id
    except Exception as e:
        logging.warning(f"start_call failed, continuing without DB: {e}")
        return local_ids


def update_call_metrics(call_id: str, language: str, stt_quality: str):
    if not is_enabled():
        return
    try:
        init_supabase().table("call_sessions").update(
            {"language_detected": language, "stt_quality": stt_quality}
        ).eq("id", call_id).execute()
    except Exception as e:
        logging.warning(f"update_call_metrics failed: {e}")


def end_call(call_id: str, status: str = "completed"):
    if not is_enabled():
        return
    try:
        init_supabase().table("call_sessions").update(
            {"status": status, "ended_at": "now()"}
        ).eq("id", call_id).execute()
    except Exception as e:
        logging.warning(f"end_call failed: {e}")


def log_message(call_id: str, speaker: str, raw_text: str, normalized_text=None, confidence=None):
    if not is_enabled():
        return
    try:
        init_supabase().table("call_messages").insert({
            "call_id": call_id,
            "speaker": speaker,
            "raw_text": raw_text,
            "normalized_text": normalized_text,
            "confidence": confidence,
        }).execute()
    except Exception as e:
        logging.warning(f"log_message failed: {e}")
