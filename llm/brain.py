# llm/brain.py
"""Turn a caller utterance into a reply in the same language.

Pipeline: reflex check -> analyze (intent + English search query)
-> ChromaDB RAG -> respond (grounded, in the caller's language) -> guardrail.

Returns the same 3-tuple the pipeline has always expected:
    ("reflex", <asset name>, <log text>)   -- play a pre-rendered WAV
    ("text",   <reply>,      <log text>)   -- synthesise speech
"""
import asyncio
import logging
import time

from db.ai_repo import log_intent, log_processing_step
from db.call_repo import log_message
from db.client import init_supabase, is_enabled
from db.snapshot_repo import get_snapshot
from institution import INSTITUTION
from llm import llm_engine
from llm.guardrails import apply_guardrails
from llm.rag.embedder import embedder_instance
from llm.rag.retriever import RAGRetriever

# Singletons. The retriever opens the Chroma collection; the embedder is
# shared with the guardrail.
rag = RAGRetriever(embedder_instance=embedder_instance)
session_store = None

INTENT_TO_TOPIC = {
    "seat": "seats",
    "fee": "fees",
    "placement": "placements",
    "eligibility": "requirements",
    "courses": "seats",
}


def init_globals(store_instance):
    global session_store
    session_store = store_instance


async def handle_llm(call_id, caller_id, phone, text, language) -> tuple:
    """`language` is a languages.Language for this session."""
    print(f"\n--- DETECTED ({language.code}): {text} ---")

    # 1. REFLEX -- greetings never need the brain.
    cleaned = text.lower().strip().strip("!.?,")
    if cleaned in language.greetings or len(cleaned) < 3:
        log_message(call_id, "ai", "Hello! (Reflex)")
        return ("reflex", "intro", "Hello! (Reflex)")

    # 2. ANALYZE -- intent + an English query for the English corpus.
    t0 = time.time()
    analysis = await llm_engine.analyze(text, language, INSTITUTION)
    intent = analysis["intent"]
    search_query = analysis["search_query_en"]
    print(f"DEBUG [Analyze]: intent={intent} | query='{search_query}'")
    log_processing_step(
        call_id, "analyze",
        {"text": text, "lang": language.code}, analysis,
        latency_ms=int((time.time() - t0) * 1000),
    )
    log_intent(call_id, intent)

    if intent in ("seat", "fee", "courses") and is_enabled():
        try:
            init_supabase().table("interest_signals").insert({
                "call_id": call_id, "caller_id": caller_id,
                "quota_type": "general", "strength": "HIGH",
            }).execute()
        except Exception as e:
            logging.warning(f"interest_signals insert failed: {e}")

    # 3. RAG -- try the intent's topic first, then fall back to a global search.
    topic = INTENT_TO_TOPIC.get(intent)
    rag_results = []
    if topic:
        rag_results = await asyncio.to_thread(rag.retrieve, search_query, topic)
    if not rag_results:
        rag_results = await asyncio.to_thread(rag.retrieve, search_query, None)

    rag_docs = [item["text"] for item in rag_results]
    if rag_docs:
        print(f"DEBUG [RAG]: {len(rag_docs)} chunks | top: {rag_docs[0][:90]}...")
    else:
        print("DEBUG [RAG]: no documents found.")

    if not rag_docs and intent not in ("general", "eligibility"):
        log_message(call_id, "ai", "I don't have that info. (Reflex)")
        return ("reflex", "fallback", "I don't have that info.")

    # 4. RESPOND -- grounded, in the caller's language, no translation hop.
    snapshot = get_snapshot(caller_id, intent)
    history = []
    if session_store:
        history = session_store.get_session(phone).get("history", [])[-4:]

    t1 = time.time()
    reply = await llm_engine.respond(
        text, rag_docs, history, snapshot, language, INSTITUTION
    )
    log_processing_step(
        call_id, "respond",
        {"query": search_query, "docs": len(rag_docs)}, {"reply": reply},
        latency_ms=int((time.time() - t1) * 1000),
    )

    if not reply:
        print("Brain returned nothing. Falling back.")
        return ("reflex", "fallback", "Brain unavailable.")

    # 5. GUARDRAIL -- catch numbers that are not in the retrieved context.
    override = apply_guardrails(reply, intent, rag_docs, language)
    if override:
        print(f"GUARDRAIL tripped: {override[:60]}...")
        return ("reflex", "fallback", "Guardrail: unverified figure.")

    if session_store:
        new_history = history + [
            {"role": "user", "text": analysis.get("transcript_en") or text},
            {"role": "ai", "text": reply},
        ]
        session_store.update_session(phone, {"history": new_history})
        session_store.persist_later(phone)

    log_message(call_id, "ai", reply)
    return ("text", reply, reply)


async def extract_and_learn(call_id, phone):
    """Post-call memory extraction. No-op without a session store or a DB."""
    if not session_store:
        return
    history = session_store.get_session(phone).get("history", [])
    if len(history) < 2:
        return
    if not is_enabled():
        return

    transcript = "\n".join(f"{m['role']}: {m['text']}" for m in history)
    facts = await llm_engine.extract_facts(transcript)
    if not facts:
        return

    if facts.get("user_name"):
        print(f"Learned name: {facts['user_name']}")
    if facts.get("course_interest"):
        print(f"Learned interest: {facts['course_interest']}")

    if facts.get("wants_consultation"):
        try:
            init_supabase().table("consultation_requests").insert({
                "call_id": call_id,
                "caller_phone": phone,
                "caller_name": facts.get("user_name") or "Unknown",
                "pcm_marks": facts.get("qualification") or None,
                "status": "pending",
            }).execute()
            print(f"Consultation logged for {facts.get('user_name') or 'Unknown'}")
        except Exception as e:
            logging.warning(f"consultation_requests insert failed: {e}")
