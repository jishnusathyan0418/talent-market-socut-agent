# Talent Market Scout Agent — Technical Write-Up (1-Page)

## 1. Architecture: Graph & State Design
The agent is built as an explicit LangGraph `StateGraph` (`src/graph.py`) backed by a typed `AgentState` (`src/state.py`) and Pydantic v2 data contracts (`src/schemas.py`).

- **Why separate `AgentState` and Pydantic schemas?** `AgentState` holds graph-level routing flags (`is_clear`, `search_retries`), append-only reducers (`batch_results` and `run_events` via `operator.add`), and typed Pydantic objects (`HiringRequest`, `SearchPlan`, `JobPosting`, `MarketBrief`). Every LLM boundary uses `.with_structured_output(...)` so the graph never parses free-form text.
- **Why deterministic analytics + LLM synthesis?** LLMs are strong at summarizing market narratives but unreliable at computing medians, quartiles, or deduplicating skill counts across 200+ postings. `src/analytics.py` computes exact demand counts, normalized annual compensation (median, p25–p75, disclosure %), and canonicalized skill frequencies (merging variants like `Postgres`/`PostgreSQL` and counting once per posting) in Python, then passes those verified numbers to `write_brief`.
- **Scaling with `Send`:** When postings exceed `ANALYSIS_BATCH_SIZE` (e.g., >200 postings), `route_after_fetch` fans out parallel `analyse_batch` workers using LangGraph's `Send` API and merges them in `merge_and_compute`.
- **Long-term memory:** An `InMemoryStore` persists user preferences (such as preferred currency) across threads.

## 2. Human-in-the-Loop (HITL)
The graph supports two `interrupt()` checkpoints persisted by `MemorySaver` on a thread-scoped `thread_id`:
1. **Step 2 Clarification (`clarify_with_user`)**: `assess_clarity` evaluates whether `role` and `location` are specific enough. Clear requests (e.g., `"Data Analyst, Bangalore"`) route directly to `plan_search`. Ambiguous requests (e.g., `"Engineer, Texas"`) pause via `interrupt({"questions": [...]})`. When the user submits answers, `Command(resume=answers)` resumes the exact same node and merges the answers into `HiringRequest`.
2. **Optional Search Plan Approval (`approve_plan`)**: Controlled by `require_plan_approval`, allowing a CSM to edit title variants or location before hitting external APIs.

## 3. Failure Modes (Honest Assessment)
- **Vague user answers at `interrupt()`**: If a user replies `"idk"` or `"any"`, the agent cannot force specificity; it logs an explicit assumption in `RunNotes` and proceeds with the broad query rather than looping infinitely.
- **Missing or messy salary data**: Many job boards omit pay or mix hourly/monthly/annual figures. Magnitude-based period inference (`<250` -> hourly x2080) can misclassify unusually low/high part-time or stipend roles.
- **API rate limits & sparse niches**: Adzuna/Remotive may return HTTP 429 or <15 postings for niche roles in small cities. The agent caps broadening at **2 retries** and explicitly tags low-volume insights as `Low` confidence.
- **FX drift**: Cross-currency normalization relies on a static FX table rather than a live FX API.

## 4. What I Would Build Next
1. **Persistent Checkpointer & Store**: Swap `MemorySaver` / `InMemoryStore` for `PostgresSaver` / `PostgresStore` so paused sessions survive server restarts.
2. **Live FX & Cost-of-Living Adjustment**: Fetch daily FX rates and normalize compensation by city purchasing power.
3. **Evaluation Harness (LangSmith / Golden Dataset)**: Run automated LLM-as-judge + deterministic checks on 20+ hiring requests to measure clarity routing accuracy and brief faithfulness.
