# Talent Market Scout Agent

A human-in-the-loop **LangGraph + LangChain** agent that turns a hiring request into an **evidence-backed talent market brief** (demand & volume, normalized compensation, deduplicated skills, job-ad recommendations, and hiring outlook) for Customer Success Managers and recruiters.

---

## Architecture Overview

```mermaid
flowchart TD
    START([START]) --> intake[intake_request<br/>Parse HiringRequest + load Store prefs]
    intake --> clarity[assess_clarity<br/>Check if role & location are specific]
    clarity -->|ambiguous| hitl1[clarify_with_user<br/>interrupt: 1-3 questions]
    clarity -->|clear| plan[plan_search<br/>Draft title variants, location, dates]
    hitl1 -->|Command resume| plan
    plan -->|optional 2nd pause| hitl2[approve_plan<br/>interrupt: edit/approve plan]
    plan -->|auto| fetch[fetch_postings<br/>bind_tools jobs APIs + dedupe]
    hitl2 -->|Command resume| fetch
    fetch -->|too few & retries < 2| broaden[broaden_search<br/>Widen titles/dates/location]
    broaden --> fetch
    fetch -->|enough or max retries| send[Send: analyse_batch<br/>Parallel batch skill extraction]
    send --> merge[merge_and_compute<br/>Deterministic median, p25/p75, skills]
    merge --> brief[write_brief<br/>Pydantic BriefSynthesis + save Store]
    brief --> END([END])
```

### Key Features Implemented
- **Explicit LangGraph `StateGraph` (`src/graph.py`, `src/state.py`)**: Typed `AgentState` with `Annotated[..., operator.add]` reducers for parallel fan-in.
- **Human-in-the-Loop (`interrupt()` + `Command(resume=...)` + `MemorySaver`)**: Pauses on ambiguous requests (e.g., `"Engineer, Texas"`) and resumes on the exact same `thread_id`. Optional 2nd pause lets the user edit the `SearchPlan` before fetching.
- **Tool Calling (`@tool` bound via `.bind_tools()`)**: Supports **Adzuna API** (primary) plus zero-key **Remotive** and **Arbeitnow** public JSON APIs, with graceful timeout/429 handling.
- **Bounded Broaden-and-Retry Loop**: Conditional edge `route_after_fetch` retries up to **2 times** before continuing with available postings and noting it in `RunNotes`.
- **Parallel Batch Analysis (`Send` API)**: Splits large posting sets (e.g., >200 postings) into parallel `analyse_batch` workers so LLM calls never overflow the context window.
- **Deterministic Math + Pydantic Structured Output**: All medians, p25/p75, pay disclosure %, and canonicalized skill counts (`Postgres` + `PostgreSQL` merged, counted once per posting) are computed in Python (`src/analytics.py`) before LLM synthesis (`src/schemas.py`).
- **Resilient LLM Client (`src/llm.py`)**: Uses `.with_retry()` + `.with_fallbacks()` across primary and fallback Gemini models.
- **Long-Term Memory (`InMemoryStore`)**: Remembers each CSM's preferred currency across runs.
- **CLI + Streamlit Web UI**: Run interactively in terminal (`src/cli.py`) or in a web browser (`app.py`).

---

## Setup & Installation

```bash
# 1. Clone the repository
git clone <your-public-repo-url>
cd talent-market-scout-agent

# 2. Create & activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY (and optional ADZUNA_APP_ID / ADZUNA_APP_KEY)
```

---

## How to Run

### Option 1: Streamlit Web UI (Recommended for Demo)
```bash
streamlit run app.py
```

### Option 2: Interactive CLI
```bash
# Clear request (skips clarifying pause)
python -m src.cli "Data Analyst, Bangalore"

# Ambiguous request (triggers 1-3 clarifying questions)
python -m src.cli "Engineer, Texas"

# Offline demo mode (works without API keys)
python -m src.cli "Data Analyst, Bangalore" --offline

# Export live Mermaid graph diagram
python -m src.cli --export-graph
```

### Run Tests
```bash
pytest
```

---

## Sample Runs
See the `samples/` directory for two complete end-to-end runs (JSON, Markdown, and Q&A logs):
- `samples/01_clear_data_analyst_bangalore/` — Clear request (`"Data Analyst, Bangalore"`) that skips the clarifying pause.
- `samples/02_ambiguous_engineer_texas/` — Ambiguous request (`"Engineer, Texas"`) that pauses, asks clarifying questions, and resumes with `Command(resume=...)`.

---

## Known Limitations
1. **Static FX Table**: Currency conversion uses a fixed FX table in `src/analytics.py` rather than live exchange rates.
2. **In-Memory Persistence**: `MemorySaver` and `InMemoryStore` reset when the process restarts (can be swapped for `SqliteSaver` / `PostgresSaver` without changing graph logic).
3. **Pay Period Inference**: When an upstream API omits whether a salary is hourly vs. annual, `infer_salary_period` uses magnitude heuristics (`<250` = hourly, `<12000` = monthly).
4. **Public API Coverage**: Without Adzuna keys, Remotive/Arbeitnow skew toward remote and tech roles, which may yield fewer local non-tech postings.
