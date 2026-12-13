# Interview & Demo Walkthrough Guide

Use this guide to understand every file in the project and deliver a confident **2–3 minute demo walkthrough** and **live interview**.

---

## 1. File-by-File Map (Explainable in Plain English)

| File | What it does | Why a Senior Architect structured it this way |
|---|---|---|
| `src/config.py` | Loads `.env` settings (`GOOGLE_API_KEY`, `ADZUNA_*`, thresholds) into a frozen `Settings` dataclass. | Single source of truth for config; no scattered `os.getenv()` calls. |
| `src/schemas.py` | Pydantic v2 models (`HiringRequest`, `SearchPlan`, `JobPosting`, `MarketBrief`, etc.) + `.to_markdown()`. | Guarantees structured output at every LLM boundary—zero regex parsing of free text. |
| `src/state.py` | LangGraph `AgentState` (`TypedDict`) + `BatchAnalysisState`. | Explicit typed state with `operator.add` reducers so parallel `Send` branches merge safely. |
| `src/analytics.py` | Pure Python math: deduplication, hourly/monthly->annual salary normalization, FX conversion, median/p25/p75, skill canonicalization. | Keeps all numbers 100% deterministic and traceable to real postings. |
| `src/tools/jobs_api.py` | LangChain `@tool` functions (`search_adzuna_jobs`, `search_remotive_jobs`, `search_arbeitnow_jobs`) + timeout/429 handling. | Lets the LLM decide which job APIs to call while never crashing on network errors. |
| `src/llm.py` | `ChatGoogleGenerativeAI` wrapped with `.with_retry(2)` and `.with_fallbacks([fallback_model])`. | Handles transient API errors and malformed structured output gracefully. |
| `src/graph.py` | The LangGraph `StateGraph`: nodes, conditional edges, `interrupt()` pauses, `Send` fan-out, `MemorySaver`, `InMemoryStore`. | Core orchestration engine; every routing decision is visible in the graph topology. |
| `src/cli.py` | Terminal runner handling `Command(resume=...)` and `--export-graph`. | Easy to test, script, and generate `samples/`. |
| `app.py` | Streamlit web UI handling both HITL pauses, charts, and JSON/Markdown downloads. | Executive-friendly interface for non-technical CSMs. |

---

## 2. 2–3 Minute Demo Script

1. **0:00 – 0:30 (Problem & Architecture):**
   - *"Joveo CSMs spend hours manually answering client questions about role competitiveness, pay, and skills. I built the Talent Market Scout Agent using LangGraph `StateGraph`."*
   - Show the Mermaid diagram in the Streamlit sidebar (or `README.md`). Point out the 2 conditional edges (`assess_clarity` -> `clarify_with_user` vs `plan_search`, and `fetch_postings` -> `broaden_search` max 2 retries vs `Send` parallel batches).
2. **0:30 – 1:30 (Live Run — Ambiguous Request + HITL Pause):**
   - Type `"Engineer, Texas"` in the Streamlit UI.
   - Show that `assess_clarity` detects ambiguity and pauses via `interrupt()`.
   - Answer the clarifying questions (e.g., `"Software Engineer"`, `"Austin, TX"`) and click **Resume Agent**, explaining that `Command(resume=answers)` resumes on the same `thread_id` via `MemorySaver`.
3. **1:30 – 2:30 (Brief Walkthrough & Code Decisions):**
   - Walk through the generated Market Brief: Hiring Outlook badge, Median & middle-50% salary, Confidence tags (`High >=20`, `Medium 8-19`, `Low <8`), Canonicalized Skills chart, and Joveo A/B Title Variants.
   - Briefly highlight `src/analytics.py` (deterministic math so numbers never hallucinate) and `Send("analyse_batch", ...)` for >200 postings.

---

## 3. Common Live-Interview Questions & Answers

- **Q: How does `interrupt()` work under the hood?**
  - *A: When `clarify_with_user` calls `interrupt(payload)`, LangGraph raises a special pause signal, saves the full `AgentState` at that exact node into `MemorySaver` keyed by `thread_id`, and returns `__interrupt__` to the caller. When the user replies, we invoke `graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": ...}})`, and LangGraph replays up to the interrupt point and injects `answers` as the return value of `interrupt()`.*
- **Q: Why use `Send` instead of one big LLM prompt?**
  - *A: If an API returns 200+ job descriptions, stuffing them into one prompt overflows the context window or degrades extraction quality. `Send("analyse_batch", ...)` fans out smaller batches in parallel and merges them into `batch_results` using the `operator.add` reducer.*
- **Q: How do you ensure numbers in the brief aren't hallucinated?**
  - *A: Python (`src/analytics.py`) computes the exact median, p25/p75, disclosure %, and deduplicated skill counts. The LLM only receives those verified metrics and writes the narrative.*
