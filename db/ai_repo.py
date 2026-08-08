# db/ai_repo.py
import logging

from db.client import init_supabase, is_enabled


def log_processing_step(call_id, step_type, input_data=None, output_data=None,
                        status="success", latency_ms=None):
    """Record one pipeline stage. Never raises -- it is called from the
    pipeline's own error handler, so a failure here must not mask the
    original exception."""
    if not is_enabled():
        return

    # Safety wrapper: the columns are jsonb, so scalars must be boxed.
    if input_data is not None and not isinstance(input_data, (dict, list)):
        input_data = {"raw_content": str(input_data)}
    if output_data is not None and not isinstance(output_data, (dict, list)):
        output_data = {"raw_content": str(output_data)}

    try:
        init_supabase().table("ai_processing_steps").insert({
            "call_id": call_id,
            "step_type": step_type,
            "input": input_data,
            "output": output_data,
            "status": status,
            "latency_ms": latency_ms,
        }).execute()
    except Exception as e:
        logging.warning(f"log_processing_step failed: {e}")


def log_intent(call_id, intent, confidence=None):
    if not is_enabled():
        return
    try:
        init_supabase().table("call_intents").insert({
            "call_id": call_id,
            "intent": intent,
            "confidence": confidence,
        }).execute()
    except Exception as e:
        logging.warning(f"log_intent failed: {e}")
