"""
Typed LangGraph state definitions for the Talent Market Scout Agent.

Senior Architect Note:
    Every field in `AgentState` has a clear owner node and a single purpose.
    Using `Annotated[list[...], operator.add]` on `batch_results` and
    `run_events` allows LangGraph's parallel `Send` branches to append results
    without overwriting each other.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from src.schemas import (
    BatchSkillExtraction,
    CompensationMetrics,
    DemandMetrics,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
    SkillCount,
)


class AgentState(TypedDict, total=False):
    """
    Primary state flowing through the LangGraph StateGraph.

    Field-by-field guide (for interview walkthroughs):
    - user_id: Identifies the user for LangGraph Store long-term preferences.
    - raw_query: Original natural-language or structured hiring request string.
    - request: Parsed & validated HiringRequest (role, location, seniority, etc.).
    - is_clear: Routing flag set by `assess_clarity` (True -> skip pause, False -> interrupt).
    - clarity_reason: Human-readable reason for the routing decision.
    - clarifying_questions: 1-3 targeted questions shown during Step 2 `interrupt()`.
    - clarification_answers: User's answers returned via `Command(resume=...)`.
    - search_plan: Structured SearchPlan (title variants, location, dates, target count).
    - require_plan_approval: Toggle for the optional 2nd HITL pause (approve/edit search plan).
    - raw_postings_count: Total postings returned before deduplication.
    - postings: Deduplicated, salary-normalized list of JobPosting objects.
    - search_retries: Counter (0..2) tracking how many times we broadened the search.
    - broaden_reason: Notes on why/how the search was broadened (logged in RunNotes).
    - sources_used: Distinct job API sources queried (e.g. Adzuna, Remotive, Arbeitnow).
    - batch_results: Fan-in list populated by parallel `analyse_batch` nodes via `Send`.
    - demand_metrics: Deterministic DemandMetrics computed from `postings`.
    - compensation_metrics: Deterministic CompensationMetrics in one currency/period.
    - top_skills: Canonicalized SkillCount list (merged variants, counted once/posting).
    - brief: Final structured MarketBrief (JSON + Markdown).
    - run_events: Append-only audit log of graph transitions for observability.
    """

    # Identity & Input
    user_id: str
    raw_query: str
    request: HiringRequest

    # Step 2: Human-in-the-loop Clarification
    is_clear: bool
    clarity_reason: str
    clarifying_questions: list[str]
    clarification_answers: dict[str, str]

    # Step 3: Search Planning, Tool Calling & Broadening Loop
    search_plan: SearchPlan
    require_plan_approval: bool
    raw_postings_count: int
    postings: list[JobPosting]
    search_retries: int
    broaden_reason: list[str]
    sources_used: list[str]

    # Step 4: Parallel Batch Analysis (Send fan-out / fan-in)
    batch_results: Annotated[list[BatchSkillExtraction], operator.add]
    demand_metrics: DemandMetrics
    compensation_metrics: CompensationMetrics
    top_skills: list[SkillCount]

    # Step 5: Final Structured Output & Traceability
    brief: MarketBrief
    run_events: Annotated[list[str], operator.add]
    error_notes: Annotated[list[str], operator.add]


class BatchAnalysisState(TypedDict):
    """
    Isolated payload sent to each parallel `analyse_batch` worker via `Send()`.
    Keeping this small avoids copying the entire graph state into every worker.
    """

    batch_index: int
    total_batches: int
    role: str
    location: str
    postings_batch: list[dict[str, Any]]
