# A Multilingual Voice Assistant for College Admissions

A real-time voice agent that answers admissions questions over your browser
microphone — in **11 Indian languages**, grounded in **your college's own
documents**.

Runs on **CPU only** and on **free API tiers**. No GPU, no paid account.

The shipped example is IIT Madras. **To use it for your college you edit one
YAML file and drop your documents in a folder** — no code changes. See
[Make it your college](#make-it-your-college).

![The assistant waiting for a question in Malayalam: the assistant's name and
institution in the header, a language picker, the microphone orb, and four
example questions in Malayalam script](docs/screenshot.png)

Everything on that page comes from `institution.yaml` and `languages.py` —
the name, the tagline, the language list and the example questions all arrive
from `GET /config`. Nothing in the page is hardcoded to a college.

```
browser mic  ──16 kHz PCM──▶  Silero VAD  ──utterance──▶  Groq Whisper (STT)
                                                                 │
                                                       text in caller's language
                                                                 │
                                                                 ▼
     browser  ◀──16 kHz PCM──  Sarvam bulbul (TTS)  ◀── Gemini flash-lite
                                                        (Groq on quota fail)
                                                                 ▲
                                                          ChromaDB RAG
                                                     (your English corpus)
```

The corpus stays in English; only the RAG *query* is translated. The reply
comes back in whichever language the caller picked.

**Languages:** Malayalam · Hindi · Tamil · Telugu · Kannada · Bengali ·
Marathi · Gujarati · Punjabi · Odia · Indian English

---

## Setup

### 1. Python 3.12

Python **3.13 will not work** — it removed the stdlib `audioop` module the
telephony audio path uses.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, `python3.12 -m venv .venv` and then
`./.venv/bin/python -m pip install -r requirements.txt`; every
`.\.venv\Scripts\python.exe` below becomes `./.venv/bin/python`.

<details>
<summary>Staying on 3.13 anyway</summary>

`pip install audioop-lts` restores the module. It is already in
`requirements.txt` behind a version marker.
</details>

### 2. API keys — all free, no card required

```powershell
Copy-Item .env.example .env
```

| Key | Where | Free tier |
|---|---|---|
| `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) | 20 req/min · 2,000 req/day · 28,800 audio-sec/day |
| `GEMINI_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | see below — smaller than advertised |
| `SARVAM_API_KEY` | [dashboard.sarvam.ai](https://dashboard.sarvam.ai) | ₹1,000 signup credits, never expire |

**Gemini's free tier is metered per day, per model, and it is small.** Measured
on a fresh key (Aug 2026):

| Model | Free-tier reality |
|---|---|
| `gemini-2.5-flash`, `-flash-lite` | **404** — gated to pre-existing users, despite appearing in `models.list()` |
| `gemini-3.5-flash` | **20 requests/day** — about ten conversations |
| **`gemini-3.1-flash-lite`** *(default)* | usable, ~0.9 s/call, best Indic output |

Because that ceiling is easy to hit, the brain **falls back to Groq
automatically** on any quota error (`GROQ_BRAIN_MODEL`). Gemini goes first
because it writes amounts as spoken words (`രണ്ടു ലക്ഷം രൂപ`) where Llama writes
bare digits — which matters when every reply is read aloud.

### 3. Voice-activity model (~2 MB)

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest -Uri "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" -OutFile "models\silero_vad.onnx"
```

### 4. Index your documents

```powershell
.\.venv\Scripts\python.exe -m llm.seed_brain   # indexes everything in data/
.\.venv\Scripts\python.exe -m llm.rag_check    # confirms the store is healthy
```

The embedding model (~80 MB) downloads automatically on first run.

> **Stop the server before re-seeding.** Anything holding the vector store open
> blocks the wipe that starts a re-index; on Windows you get `WinError 32`.

### 5. Run

```powershell
.\.venv\Scripts\python.exe -m backend.main_server
```

Open <http://localhost:8100>, pick a language, allow the microphone, press the
orb, and ask something. Pause when you finish — the assistant replies after
about a second of silence. Change the port with `PORT=` in `.env`.

---

## Make it your college

Three steps, no code.

**1. Edit `institution.yaml`.** Name, website, assistant name, what the
assistant should ask for before promising a call back, and the exam vocabulary
your applicants use:

```yaml
institution:
  name: Coastal Institute of Marine Technology
  short_name: CIMT
  website: cimt.example.edu
  location: Mangaluru, Karnataka
assistant:
  name: Kadal
prompt:
  consultation_ask: your KCET rank
  domain_terms: KCET, COMEDK, diploma lateral entry
default_language: kn
```

Optional `names:` blocks let you write the institution's and assistant's names
in each script, so the spoken clips do not read Latin letters aloud mid-sentence.

**2. Replace `data/`.** Delete the IIT Madras files and drop in your own —
`.txt`, `.md`, `.pdf`, `.docx` or `.json`. There is no file list to maintain;
everything in the folder is indexed. Files with `faq` or `q&a` in the name get
a Q/A-pair parser, everything else gets the generic chunker.

**3. Re-index and re-record:**

```powershell
.\.venv\Scripts\python.exe -m llm.seed_brain
.\.venv\Scripts\python.exe generate_assets.py --all
```

That is the whole workflow. Nothing in the Python code names a college.

To keep several colleges in one checkout, point `INSTITUTION_FILE` at a
different YAML file in `.env`.

### Adding a twelfth language

Add one record to `languages.py` — code, native name, Sarvam
`target_language_code`, Whisper code, greeting words, sample questions and the
seven reflex phrases. Nothing else changes.

---

## Layout

| Path | Role |
|---|---|
| **`institution.yaml`** | **Who this assistant represents. The only file most people edit.** |
| **`languages.py`** | **The 11 languages: codes, native names, greetings, reflex phrases.** |
| `config.py` | Loads `.env`: keys, model names, port |
| `institution.py` | Loads and validates `institution.yaml` |
| `web/` | Browser client — reactive orb, language picker, mic worklet, playback |
| `backend/web_server.py` | FastAPI app: static page, `/config`, `WS /web/stream?lang=` |
| `backend/call_pipeline.py` | Per-session orchestration; transport- and language-agnostic |
| `backend/vad_stream.py` | Silero VAD — decides when an utterance ended |
| `backend/stt_groq.py` | Speech-to-text, language passed per session |
| `llm/llm_engine.py` | Query planning + grounded reply, Gemini→Groq fallback |
| `llm/brain.py` | Turn orchestration: reflex → analyze → RAG → respond |
| `llm/prompt.py` | Persona template; names no college and no language |
| `llm/rag/` | Ingestion, boilerplate cleaning, topic tagging, retrieval |
| `llm/guardrails.py` | Rejects numeric claims absent from the retrieved context |
| `tts/tts_module.py` | Sarvam cloud TTS, text normalisation |
| `db/` | Optional Supabase logging — a no-op when unconfigured |
| `assets/<lang>/` | Pre-rendered greeting and filler clips |
| `generate_assets.py` | Re-records those clips (`--lang ta hi`, or `--all`) |

**Reflex audio.** Greetings and "let me check that" fillers are pre-rendered so
the line is never silent while the brain works. If a language has not been
rendered, `play_asset` synthesises it live instead — so every language works
immediately and `generate_assets.py` is purely a latency optimisation.

---

## Notes

- **Data accuracy.** The shipped `data/` is compiled from public sources
  (iitm.ac.in, JoSAA, NIRF 2025, published placement reports). Cut-offs, fees
  and placement figures change every cycle — verify before anyone relies on it.
- **No database required.** Leave `SUPABASE_URL` blank and every DB write
  becomes a silent no-op.
- **Language is fixed per session.** The picker is disabled once a session
  starts: changing it mid-conversation would desync STT from TTS. Stop and
  restart to switch.
- **Documents can be any encoding.** `data/` files are decoded as UTF-8 (BOM or
  not) and fall back to Windows cp1252, so a Word "plain text" export works.
  Extensions are matched case-insensitively, and one unreadable file is skipped
  with a warning rather than aborting the whole re-index.
- **Twilio path.** `backend/twilio_server.py` still works but needs a public URL
  (ngrok) and a Twilio number. Not covered by the browser setup.

---

## License

[MIT](LICENSE) — use it, fork it, run it for your own institution.

The licence covers the code. The contents of `data/` are third-party facts
compiled from public sources and carry no warranty of accuracy; replace them
with your own before deploying this anywhere real.
