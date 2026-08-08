# db/snapshot_repo.py
import logging

from db.client import init_supabase, is_enabled

NO_CONSTRAINTS = "No special operational constraints."


def get_snapshot(caller_id: str, intent: str) -> str:
    """A SMALL operational hint string for the LLM (never raw numbers).

    Returns the neutral default when the DB is off, so the prompt template
    always has something to interpolate.
    """
    if not is_enabled() or not caller_id:
        return NO_CONSTRAINTS

    try:
        sb = init_supabase()
        notes = []

        caller = sb.table("caller_profiles").select("total_calls").eq("id", caller_id).execute()
        if caller.data and caller.data[0]["total_calls"] > 1:
            notes.append("Repeat caller. Previous enquiry exists.")

        baseline = (
            sb.table("admission_baseline")
            .select("estimated_range, confidence_level")
            .eq("quota_type", _map_intent_to_quota(intent))
            .order("date", desc=True)
            .limit(1)
            .execute()
        )
        if baseline.data and baseline.data[0]["confidence_level"] in ("low", "medium"):
            notes.append("Admission availability is limited. Avoid guarantees.")

        return " ".join(notes) if notes else NO_CONSTRAINTS
    except Exception as e:
        logging.warning(f"get_snapshot failed: {e}")
        return NO_CONSTRAINTS


def _map_intent_to_quota(intent: str) -> str:
    if intent in ("management", "seat"):
        return "management"
    if intent == "nri":
        return "nri"
    return "general"
