"""
LangGraph StateGraph definition for the Talent Market Scout Agent.

Senior Architect Note:
    This file is the heart of the system. It wires together:
    1. Typed `AgentState` + `BatchAnalysisState`
    2. `MemorySaver` checkpointer for thread-scoped pause/resume
    3. `InMemoryStore` for cross-run long-term user preferences (currency)
    4. Two `interrupt()` HITL checkpoints:
       - Step 2: Clarify ambiguous hiring requests (1-3 questions)
       - Optional Step 3b: Approve or edit the search plan before fetching
    5. Two conditional routing decisions:
       - `route_after_clarity`: `clarify_with_user` vs `plan_search`
       - `route_after_fetch`: `broaden_search` (max 2 retries) vs `Send("analyse_batch", ...)`
    6. Parallel batch analysis using LangGraph's `Send` API so >200 postings
       never overflow the LLM context window.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Send, interrupt

from src.analytics import (
    compute_compensation_metrics,
    compute_demand_metrics,
    compute_skill_counts,
    deduplicate_postings,
    determine_confidence,
    extract_skills_rule_based,
    normalize_posting_salary,
)
from src.config import get_settings
from src.llm import get_chat_model, get_structured_llm, get_tool_calling_llm
from src.schemas import (
    BatchSkillExtraction,
    BriefSynthesis,
    ClarificationAssessment,
    HiringRequest,
    InsightItem,
    JobPosting,
    MarketBrief,
    PostingSkillEntry,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from src.state import AgentState, BatchAnalysisState
from src.tools.jobs_api import (
    ALL_JOBS_TOOLS,
    search_adzuna_jobs,
    search_arbeitnow_jobs,
    search_remotive_jobs,
)

TOOL_BY_NAME = {t.name: t for t in ALL_JOBS_TOOLS}


# ==============================================================================
# Heuristic Helpers (used when OFFLINE_DEMO_MODE=true or as resilient fallbacks)
# ==============================================================================

def _infer_country_code(location: str) -> str:
    """Infer Adzuna 2-letter country code from a location string."""
    loc = (location or "").lower()
    if any(k in loc for k in ["india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai"]):
        return "in"
    if any(k in loc for k in ["uk", "united kingdom", "london", "manchester", "edinburgh"]):
        return "gb"
    if any(k in loc for k in ["germany", "berlin", "munich", "hamburg", "deutschland"]):
        return "de"
    if any(k in loc for k in ["canada", "toronto", "vancouver", "montreal"]):
        return "ca"
    if any(k in loc for k in ["australia", "sydney", "melbourne"]):
        return "au"
    return "us"


def _infer_currency(location: str, default_currency: str = "USD") -> str:
    """Infer default currency from location when user did not specify one."""
    cc = _infer_country_code(location)
    return {"in": "INR", "gb": "GBP", "de": "EUR", "ca": "CAD", "au": "AUD"}.get(cc, default_currency)


def _heuristic_parse_request(raw_query: str, default_currency: str) -> HiringRequest:
    """Parse a raw hiring string like 'Data Analyst, Bangalore' without an LLM call."""
    parts = [p.strip() for p in re.split(r"[,|\n]+", raw_query) if p.strip()]
    role = parts[0] if parts else raw_query.strip() or "Software Engineer"
    location = parts[1] if len(parts) > 1 else "Remote"
    currency = _infer_currency(location, default_currency)
    work_mode = "remote" if "remote" in raw_query.lower() else "any"
    return HiringRequest(
        role=role,
        location=location,
        work_mode=work_mode,  # type: ignore[arg-type]
        currency=currency,
        extra_notes=raw_query,
    )


def _heuristic_assess_clarity(req: HiringRequest) -> ClarificationAssessment:
    """Deterministic clarity check mirroring the PDF's exact examples."""
    role_lower = req.role.strip().lower()
    loc_lower = req.location.strip().lower()

    ambiguous_roles = {"engineer", "developer", "analyst", "manager", "consultant", "designer", "intern"}
    broad_locations = {"texas", "california", "india", "usa", "us", "uk", "europe", "anywhere", ""}

    questions: list[str] = []
    reasons: list[str] = []

    if role_lower in ambiguous_roles or len(role_lower.split()) == 1 and role_lower in {"engineer", "analyst"}:
        reasons.append(f"Role '{req.role}' is too broad.")
        questions.append(
            f"What specific specialization of '{req.role}' are you hiring for "
            "(e.g., Software, Civil, Mechanical, or Data)?"
        )

    if loc_lower in broad_locations:
        reasons.append(f"Location '{req.location}' is broad.")
        questions.append(
            f"Are you targeting a specific city in {req.location or 'your region'} "
            "(e.g., Austin, Dallas) or the entire region/remote?"
        )

    if questions and not req.seniority:
        questions.append(
            "What seniority level (Junior, Mid, Senior) and work mode (Remote, Hybrid, On-site) do you prefer?"
        )

    return ClarificationAssessment(
        is_clear=len(questions) == 0,
        reason="; ".join(reasons) if reasons else "Role and location are specific enough to search.",
        questions=questions[:3],
    )


# ==============================================================================
# Graph Nodes
# ==============================================================================

def intake_request(state: AgentState, store: BaseStore) -> dict[str, Any]:
    """
    Step 1: Parse the raw hiring request into a typed `HiringRequest` and
    hydrate user preferences (such as preferred currency) from LangGraph `Store`.
    """
    settings = get_settings()
    user_id = state.get("user_id") or "default_csm"
    raw_query = (state.get("raw_query") or "").strip()

    # Read long-term memory preference if available.
    stored_currency = "USD"
    prefs = store.get(("users", user_id), "preferences")
    if prefs and isinstance(prefs.value, dict):
        stored_currency = prefs.value.get("currency", "USD")

    if state.get("request") is not None:
        req = state["request"]
    elif settings.offline_demo_mode or not settings.has_llm_key:
        req = _heuristic_parse_request(raw_query, stored_currency)
    else:
        try:
            llm = get_structured_llm(HiringRequest, temperature=0.0)
            req = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "Extract a structured HiringRequest from the user's input. "
                            f"If currency is not mentioned, infer from location or default to {stored_currency}."
                        )
                    ),
                    HumanMessage(content=raw_query),
                ]
            )
        except Exception:  # noqa: BLE001
            req = _heuristic_parse_request(raw_query, stored_currency)

    return {
        "user_id": user_id,
        "request": req,
        "search_retries": 0,
        "broaden_reason": [],
        "sources_used": [],
        "batch_results": [],
        "run_events": [f"intake_request: parsed role='{req.role}', location='{req.location}', currency='{req.currency}'"],
    }


def assess_clarity(state: AgentState) -> dict[str, Any]:
    """
    Step 2a: Decide whether the hiring request is clear enough to proceed
    or needs 1-3 clarifying questions from the human user.
    """
    settings = get_settings()
    req = state["request"]

    if settings.offline_demo_mode or not settings.has_llm_key:
        assessment = _heuristic_assess_clarity(req)
    else:
        try:
            llm = get_structured_llm(ClarificationAssessment, temperature=0.0)
            assessment = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a Talent Market Scout intake reviewer. "
                            "Mark is_clear=False ONLY if the role is genuinely ambiguous "
                            "(like 'Engineer' without discipline) or location is a large state/country "
                            "without a city (like 'Texas' or 'USA'). "
                            "Requests like 'Data Analyst, Bangalore' or 'Senior Backend Engineer, Austin TX' "
                            "are CLEAR (is_clear=True). Keep questions to 1-3 concise items."
                        )
                    ),
                    HumanMessage(content=req.model_dump_json()),
                ]
            )
        except Exception:  # noqa: BLE001
            assessment = _heuristic_assess_clarity(req)

    return {
        "is_clear": assessment.is_clear,
        "clarity_reason": assessment.reason,
        "clarifying_questions": assessment.questions[:3],
        "run_events": [
            f"assess_clarity: is_clear={assessment.is_clear} ({assessment.reason})"
        ],
    }


def clarify_with_user(state: AgentState) -> dict[str, Any]:
    """
    Step 2b (HUMAN-IN-THE-LOOP): Pause the graph using LangGraph `interrupt()`.
    When resumed via `Command(resume=...)`, update `HiringRequest` with the answers.
    Handles vague answers gracefully by logging an explicit assumption.
    """
    questions = state.get("clarifying_questions") or [
        "Could you clarify the exact job title specialization and target city?"
    ]
    req = state["request"]

    # Graph pauses RIGHT HERE and persists state in the checkpointer.
    user_response = interrupt(
        {
            "type": "clarification",
            "reason": state.get("clarity_reason", "Additional details needed."),
            "questions": questions,
        }
    )

    # Normalize resume payload (supports dict, list, or plain string).
    answers_map: dict[str, str] = {}
    if isinstance(user_response, dict):
        answers_map = {str(k): str(v) for k, v in user_response.items()}
    elif isinstance(user_response, list):
        for idx, q in enumerate(questions):
            answers_map[q] = str(user_response[idx]) if idx < len(user_response) else ""
    else:
        answers_map[questions[0]] = str(user_response or "")

    combined_answers = " ".join(v for v in answers_map.values() if v).strip()
    assumptions = list(state.get("broaden_reason") or [])

    # Handle vague/empty answers gracefully without crashing or re-looping forever.
    if not combined_answers or combined_answers.lower() in {"any", "idk", "not sure", "skip", "whatever"}:
        assumptions.append(
            f"User gave a broad/non-specific answer ('{combined_answers or 'empty'}'); "
            f"proceeded with '{req.role}' in '{req.location}'."
        )
        updated_req = req
    else:
        settings = get_settings()
        if settings.offline_demo_mode or not settings.has_llm_key:
            # Simple deterministic refinement for offline tests.
            updated_role = req.role
            updated_loc = req.location
            for ans in answers_map.values():
                ans_clean = ans.strip()
                if any(k in ans_clean.lower() for k in ["software", "civil", "mechanical", "data", "backend", "frontend"]):
                    updated_role = ans_clean if req.role.lower() in ans_clean.lower() else f"{ans_clean} {req.role}"
                elif any(k in ans_clean.lower() for k in ["austin", "dallas", "houston", "bangalore", "remote", "london", "new york"]):
                    updated_loc = ans_clean
            updated_req = req.model_copy(
                update={
                    "role": updated_role,
                    "location": updated_loc,
                    "extra_notes": f"{req.extra_notes or ''} | Clarified: {combined_answers}".strip(" |"),
                }
            )
        else:
            try:
                llm = get_structured_llm(HiringRequest, temperature=0.0)
                updated_req = llm.invoke(
                    [
                        SystemMessage(
                            content=(
                                "Merge the original HiringRequest with the user's clarifying answers. "
                                "Keep all existing fields unless the user's answer refines them."
                            )
                        ),
                        HumanMessage(
                            content=json.dumps(
                                {"original_request": req.model_dump(), "qa": answers_map}
                            )
                        ),
                    ]
                )
            except Exception:  # noqa: BLE001
                updated_req = req.model_copy(
                    update={"extra_notes": f"{req.extra_notes or ''} | Clarified: {combined_answers}"}
                )

    return {
        "request": updated_req,
        "clarification_answers": answers_map,
        "broaden_reason": assumptions,
        "run_events": [
            f"clarify_with_user: resumed -> role='{updated_req.role}', location='{updated_req.location}'"
        ],
    }


def plan_search(state: AgentState) -> dict[str, Any]:
    """
    Step 3a: Draft a structured SearchPlan (title variants, location, date range,
    target number of postings).
    """
    settings = get_settings()
    req = state["request"]
    cc = _infer_country_code(req.location)
    
    print(f"[DEBUG] plan_search: LLM enabled={settings.has_llm_key}, offline={settings.offline_demo_mode}")

    if settings.offline_demo_mode or not settings.has_llm_key:
        print("[DEBUG] Using offline/heuristic plan")
        plan = SearchPlan(
            title_variants=[req.role, f"Senior {req.role}"],
            location=req.location,
            country_code=cc,
            date_range_days=30,
            target_postings=40,
            rationale="Primary title plus adjacent seniority/role variant for broader market coverage.",
        )
    else:
        plan = None
        try:
            llm = get_structured_llm(SearchPlan, temperature=0.1)
            plan = llm.invoke(
                [
                    SystemMessage(content=(
                        "Create a concise SearchPlan for a jobs API. Provide 2-3 realistic title_variants, "
                        "the normalized location, 2-letter country_code (e.g. 'us', 'in', 'gb'), "
                        "date_range_days (default 30), and target_postings (default 40)."
                    )),
                    HumanMessage(content=req.model_dump_json()),
                ]
            )
            if plan is None:
                raise ValueError("LLM returned None")
        except Exception as e:
            print(f"[WARNING] LLM plan_search failed: {e}, using fallback")
            plan = SearchPlan(
                title_variants=[req.role],
                location=req.location,
                country_code=cc,
                date_range_days=30,
                target_postings=40,
                rationale="Fallback search plan.",
            )
    return {
        "search_plan": plan,
        "run_events": [f"plan_search: variants={plan.title_variants}, location='{plan.location}'"],
    }


def approve_plan(state: AgentState) -> dict[str, Any]:
    """
    Optional Step 3b (Good-to-have 2nd HITL pause): Let the user approve or
    edit the SearchPlan before calling external jobs APIs.
    """
    plan = state["search_plan"]
    decision = interrupt(
        {
            "type": "plan_approval",
            "plan": plan.model_dump(),
            "message": "Review or edit the search plan before fetching job postings.",
        }
    )

    if isinstance(decision, dict) and decision.get("title_variants"):
        plan = SearchPlan(**{**plan.model_dump(), **decision})

    return {
        "search_plan": plan,
        "run_events": [f"approve_plan: approved variants={plan.title_variants}"],
    }


def fetch_postings(state: AgentState) -> dict[str, Any]:
    """
    Step 3c: Call the jobs APIs via LangChain `@tool`s bound to the model,
    then normalize salaries and deduplicate postings.
    """
    settings = get_settings()
    plan = state["search_plan"]
    req = state["request"]

    existing_postings = list(state.get("postings") or [])
    sources_used = set(state.get("sources_used") or [])
    error_notes = list(state.get("error_notes") or [])
    raw_count = state.get("raw_postings_count", 0)

    tool_invocations: list[tuple[str, dict[str, Any]]] = []

    if not settings.offline_demo_mode and settings.has_llm_key:
        try:
            model_with_tools = get_tool_calling_llm(temperature=0.0).bind_tools(ALL_JOBS_TOOLS)
            ai_msg = model_with_tools.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a recruiting data scout. Call `search_adzuna_jobs` for the primary "
                            "title variants and location in the SearchPlan. Only call `search_remotive_jobs` "
                            "or `search_arbeitnow_jobs` if the role is remote or software/tech-focused."
                        )
                    ),
                    HumanMessage(content=plan.model_dump_json()),
                ]
            )
            for tc in getattr(ai_msg, "tool_calls", []) or []:
                tool_invocations.append((tc["name"], tc.get("args", {})))
        except Exception as exc:  # noqa: BLE001
            error_notes.append(f"Tool-calling model fallback triggered: {exc}")

    # Ensure we always execute at least the planned searches even if offline or model skipped tools.
        # Ensure we always execute at least the planned searches even if offline or model skipped tools.
    if not tool_invocations:
        for variant in plan.title_variants[:2]:
            tool_invocations.append(
                (
                    "search_adzuna_jobs",
                    {
                        "query": variant,
                        "location": plan.location,
                        "country_code": plan.country_code,
                        "max_days_old": plan.date_range_days,
                        "results_per_page": 30,
                    },
                )
            )
        # Only add Remotive in live mode (it has no demo dataset anyway)
        if not settings.offline_demo_mode:
            tool_invocations.append(("search_remotive_jobs", {"query": plan.title_variants[0], "limit": 20}))
    fetched_batch: list[JobPosting] = []
    for tool_name, tool_args in tool_invocations:
        tool_fn = TOOL_BY_NAME.get(tool_name)
        if not tool_fn:
            continue
        try:
            raw_json = tool_fn.invoke(tool_args)
            payload = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            if payload.get("error"):
                error_notes.append(f"{payload.get('source', tool_name)}: {payload['error']}")
            for item in payload.get("postings", []):
                posting = JobPosting(**item)
                fetched_batch.append(normalize_posting_salary(posting, req.currency))
            if payload.get("postings"):
                sources_used.add(payload.get("source", tool_name))
        except Exception as exc:  # noqa: BLE001
            error_notes.append(f"Error executing {tool_name}: {exc}")

    # If all live APIs failed or returned 0 due to missing Adzuna keys, try Arbeitnow as safety net.
        # Safety net: only in live mode, and log loudly so user knows data may be incomplete
    if not fetched_batch and not settings.offline_demo_mode:
        error_notes.append("WARNING: All job APIs returned 0 postings. Check ADZUNA keys in .env.")
        try:
            raw_json = search_arbeitnow_jobs.invoke({"query": plan.title_variants[0], "location": ""})
            payload = json.loads(raw_json)
            for item in payload.get("postings", []):
                fetched_batch.append(normalize_posting_salary(JobPosting(**item), req.currency))
            if payload.get("postings"):
                sources_used.add("Arbeitnow")
        except Exception as exc:  # noqa: BLE001
            error_notes.append(f"Arbeitnow fallback error: {exc}")

    combined = existing_postings + fetched_batch
    deduped = deduplicate_postings(combined)
    raw_count += len(fetched_batch)

    return {
        "raw_postings_count": raw_count,
        "postings": deduped,
        "sources_used": sorted(sources_used),
        "error_notes": error_notes,
        "run_events": [
            f"fetch_postings: fetched {len(fetched_batch)} new, total unique={len(deduped)}"
        ],
    }


def broaden_search(state: AgentState) -> dict[str, Any]:
    """
    Step 3d: Broaden the search plan when too few postings are returned.
    Bounded to at most 2 retries by `route_after_fetch`.
    """
    plan = state["search_plan"]
    retries = state.get("search_retries", 0) + 1
    reasons = list(state.get("broaden_reason") or [])

    if retries == 1:
        # Retry 1: Extend lookback window to 60 days and broaden title variants.
        new_variants = list(dict.fromkeys(plan.title_variants + [plan.title_variants[0].split()[-1]]))
        new_plan = plan.model_copy(
            update={"title_variants": new_variants[:4], "date_range_days": 60}
        )
        reasons.append("Retry 1: Broadened title variants and extended date window to 60 days.")
    else:
        # Retry 2: Broaden location to country-wide / remote.
        new_plan = plan.model_copy(update={"location": "Remote", "date_range_days": 90})
        reasons.append("Retry 2: Broadened location filter to include Remote / wider region.")

    return {
        "search_plan": new_plan,
        "search_retries": retries,
        "broaden_reason": reasons,
        "run_events": [f"broaden_search: retry {retries}/2 -> {reasons[-1]}"],
    }


def analyse_batch(state: BatchAnalysisState) -> dict[str, Any]:
    """
    Step 4a (Parallel `Send` Worker): Extract skills from one batch of postings.
    When there are >200 postings, LangGraph runs multiple `analyse_batch` nodes
    in parallel so each call stays comfortably inside the LLM context window.
    """
    settings = get_settings()
    batch = state["postings_batch"]
    posting_skills: dict[str, list[str]] = {}

    # Always run deterministic rule-based extraction first as a fast baseline.
    for p in batch:
        posting_skills[p["id"]] = extract_skills_rule_based(
            f"{p.get('title', '')} {p.get('description', '')}"
        )

    observations: list[str] = []
    if not settings.offline_demo_mode and settings.has_llm_key and batch:
        try:
            llm = get_structured_llm(BatchSkillExtraction, temperature=0.0)
            compact_items = [
                {
                    "id": p["id"],
                    "title": p["title"],
                    "description": (p.get("description") or "")[:900],
                }
                for p in batch
            ]
            result: BatchSkillExtraction = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "Extract technical, engineering, software, data, or domain skills mentioned in each job posting. "
                            "Return entries mapping each posting_id to a list of concise skill names."
                        )
                    ),
                    HumanMessage(content=json.dumps(compact_items)),
                ]
            )
            for entry in result.entries:
                merged = list(set(posting_skills.get(entry.posting_id, []) + entry.skills))
                posting_skills[entry.posting_id] = merged
            observations = result.batch_observations
        except Exception as exc:  # noqa: BLE001
            observations = [f"Batch {state['batch_index']}: rule-based fallback ({exc})."]

    return {
        "batch_results": [
            BatchSkillExtraction(
                entries=[PostingSkillEntry(posting_id=pid, skills=sk) for pid, sk in posting_skills.items()],
                batch_observations=observations,
            )
        ]
    }


def merge_and_compute(state: AgentState) -> dict[str, Any]:
    """
    Step 4b (Fan-in): Merge all parallel `batch_results` and compute exact
    Demand, Compensation, and Skill metrics in Python.
    """
    req = state["request"]
    postings = state.get("postings") or []

    merged_llm_skills: dict[str, list[str]] = {}
    for batch_res in state.get("batch_results") or []:
        for entry in batch_res.entries:
            merged_llm_skills.setdefault(entry.posting_id, []).extend(entry.skills)

    demand = compute_demand_metrics(postings)
    comp = compute_compensation_metrics(postings, req.currency)
    skills = compute_skill_counts(postings, merged_llm_skills, top_n=15)

    return {
        "demand_metrics": demand,
        "compensation_metrics": comp,
        "top_skills": skills,
        "run_events": [
            f"merge_and_compute: postings={demand.total_postings}, "
            f"disclosed_pay={comp.disclosed_count}, top_skills={len(skills)}"
        ],
    }


def write_brief(state: AgentState, store: BaseStore) -> dict[str, Any]:
    """
    Step 5: Generate the final structured `MarketBrief` (Pydantic -> JSON & Markdown)
    and persist user currency preference in LangGraph `Store`.
    """
    settings = get_settings()
    req = state["request"]
    postings = state.get("postings") or []
    demand = state["demand_metrics"]
    comp = state["compensation_metrics"]
    skills = state["top_skills"]

    # Persist user's currency preference in long-term LangGraph Store.
    store.put(
        ("users", state.get("user_id") or "default_csm"),
        "preferences",
        {"currency": req.currency, "last_role": req.role, "last_location": req.location},
    )

    assumptions = list(state.get("broaden_reason") or [])
    if state.get("search_retries", 0) >= settings.max_search_retries and demand.total_postings < settings.min_postings_threshold:
        assumptions.append(
            f"Fewer than {settings.min_postings_threshold} postings ({demand.total_postings}) remained "
            "even after 2 search-broadening retries; insights should be treated as directional."
        )
    if comp.disclosed_count > 0:
        assumptions.append(
            f"Salaries normalized to annual {comp.target_currency} (hourly x2080, monthly x12)."
        )
    else:
        assumptions.append("No postings in this sample disclosed explicit salary figures.")

    run_notes = RunNotes(
        questions_asked=state.get("clarifying_questions") or [],
        answers_given=state.get("clarification_answers") or {},
        postings_fetched_raw=state.get("raw_postings_count", len(postings)),
        postings_analysed=demand.total_postings,
        search_retries_used=state.get("search_retries", 0),
        sources_used=state.get("sources_used") or [],
        assumptions=assumptions + (state.get("error_notes") or []),
    )

    sample_ids = [p.id for p in postings[:5]]
    synthesis: BriefSynthesis

    if not settings.offline_demo_mode and settings.has_llm_key:
        try:
            llm = get_structured_llm(BriefSynthesis, temperature=0.2)
            facts_payload = {
                "request": req.model_dump(),
                "demand_metrics": demand.model_dump(),
                "compensation_metrics": comp.model_dump(),
                "top_skills": [s.model_dump() for s in skills[:10]],
                "sample_posting_ids": sample_ids,
                "confidence_rule": run_notes.confidence_thresholds,
            }
            synthesis = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a senior Joveo Customer Success strategist writing a client-ready "
                            "Talent Market Brief. Use ONLY the verified numbers in the JSON payload. "
                            "Every InsightItem must cite the exact posting_count and confidence tag "
                            "(High >=20, Medium 8-19, Low <8). Hiring outlook must be one of: "
                            "'Favourable', 'Competitive', or 'Hard to fill'."
                        )
                    ),
                    HumanMessage(content=json.dumps(facts_payload)),
                ]
            )
        except Exception:  # noqa: BLE001
            synthesis = _deterministic_brief_synthesis(req, demand, comp, skills, sample_ids, settings)
    else:
        synthesis = _deterministic_brief_synthesis(req, demand, comp, skills, sample_ids, settings)

    brief = MarketBrief(
        role=req.role,
        location=req.location,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        summary=synthesis.summary,
        hiring_outlook=synthesis.hiring_outlook,
        outlook_reason=synthesis.outlook_reason,
        insights=synthesis.insights,
        recommendations=synthesis.recommendations,
        demand_metrics=demand,
        compensation_metrics=comp,
        top_skills=skills,
        run_notes=run_notes,
    )

    return {
        "brief": brief,
        "run_events": [f"write_brief: completed brief with outlook='{brief.hiring_outlook}'"],
    }


def _deterministic_brief_synthesis(
    req: HiringRequest,
    demand: Any,
    comp: Any,
    skills: list[Any],
    sample_ids: list[str],
    settings: Any,
) -> BriefSynthesis:
    """Grounded deterministic synthesis used in offline mode or if LLM fails."""
    overall_conf = determine_confidence(demand.total_postings, settings)
    comp_conf = "Low" if comp.disclosed_count < 5 else overall_conf
    top_skill_names = [s.skill for s in skills[:6]]

    if demand.total_postings >= 20:
        outlook = "Competitive"
        outlook_reason = f"{demand.total_postings} active postings across multiple employers indicate strong competition for talent."
    elif demand.total_postings >= 8:
        outlook = "Competitive"
        outlook_reason = f"Moderate demand ({demand.total_postings} postings) with concentrated skill requirements."
    else:
        outlook = "Hard to fill"
        outlook_reason = f"Low posting volume ({demand.total_postings} postings) suggests a niche or tight local talent market."

    if comp.median_salary is not None:
        sal_band = f"{comp.target_currency} {comp.p25_salary:,.0f} – {comp.p75_salary:,.0f}/yr"
        comp_finding = (
            f"Median annual pay is {comp.target_currency} {comp.median_salary:,.0f} "
            f"(middle 50%: {comp.p25_salary:,.0f}–{comp.p75_salary:,.0f}), "
            f"disclosed in {comp.disclosed_count}/{demand.total_postings} postings ({comp.disclosed_share_pct:.0f}%)."
        )
    else:
        sal_band = f"Market-competitive ({comp.target_currency}; insufficient disclosed data)"
        comp_finding = f"0 of {demand.total_postings} postings disclosed explicit salary figures."

    top_emp = ", ".join(e["company"] for e in demand.top_employers[:3]) or "diverse employers"
    top_sk_str = ", ".join(f"{s.skill} ({s.share_pct:.0f}%)" for s in skills[:4]) or "core domain skills"

    return BriefSynthesis(
        summary=(
            f"The {req.location} market for {req.role} shows {demand.total_postings} active deduplicated "
            f"postings, led by employers including {top_emp}. "
            f"Demand centers on {top_sk_str}, with {demand.remote_share_pct:.0f}% offering remote flexibility."
        ),
        insights=[
            InsightItem(
                dimension="Demand & Volume",
                finding=(
                    f"Analysed {demand.total_postings} unique postings ({demand.recent_7d_count} posted in the last 7 days); "
                    f"top hiring employers include {top_emp}."
                ),
                confidence=overall_conf,
                posting_count=demand.total_postings,
                evidence_posting_ids=sample_ids,
            ),
            InsightItem(
                dimension="Compensation",
                finding=comp_finding,
                confidence=comp_conf,  # type: ignore[arg-type]
                posting_count=comp.disclosed_count,
                evidence_posting_ids=sample_ids,
            ),
            InsightItem(
                dimension="Skills",
                finding=f"Most requested skills across postings: {top_sk_str}.",
                confidence=overall_conf,
                posting_count=demand.total_postings,
                evidence_posting_ids=sample_ids,
            ),
        ],
        recommendations=Recommendations(
            suggested_job_title=req.role,
            title_ab_variants=[
                req.role,
                f"Senior {req.role}" if "senior" not in req.role.lower() else req.role,
                f"{req.role} ({top_skill_names[0]})" if top_skill_names else f"{req.role} Specialist",
            ],
            salary_band=sal_band,
            top_skills_to_lead=top_skill_names or ["SQL", "Python", "Communication"],
            publisher_channel_tips=(
                "Lead with transparent salary in ad copy (boosts apply rate) and split budget across "
                "broad aggregators plus specialized tech/analytics job boards."
            ),
        ),
        hiring_outlook=outlook,  # type: ignore[arg-type]
        outlook_reason=outlook_reason,
    )


# ==============================================================================
# Conditional Routing Functions (The Two Required Graph Decisions + Fan-Out)
# ==============================================================================

def route_after_clarity(state: AgentState) -> str:
    """Decision 1: Pause for clarification if ambiguous, otherwise plan search."""
    return "plan_search" if state.get("is_clear", True) else "clarify_with_user"


def route_after_plan(state: AgentState) -> str:
    """Optional 2nd HITL gate: pause for plan approval if requested."""
    return "approve_plan" if state.get("require_plan_approval", False) else "fetch_postings"


def route_after_fetch(state: AgentState) -> str | list[Send]:
    """
    Decision 2: If too few postings AND retries < 2, broaden and retry.
    Otherwise, fan out parallel `analyse_batch` nodes via LangGraph `Send` API.
    """
    settings = get_settings()
    postings = state.get("postings") or []
    retries = state.get("search_retries", 0)

    if len(postings) < settings.min_postings_threshold and retries < settings.max_search_retries:
        return "broaden_search"

    batch_size = max(1, settings.analysis_batch_size)
    if not postings:
        return [
            Send(
                "analyse_batch",
                {
                    "batch_index": 0,
                    "total_batches": 1,
                    "role": state["request"].role,
                    "location": state["request"].location,
                    "postings_batch": [],
                },
            )
        ]

    batches = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]
    return [
        Send(
            "analyse_batch",
            {
                "batch_index": idx,
                "total_batches": len(batches),
                "role": state["request"].role,
                "location": state["request"].location,
                "postings_batch": [p.model_dump() for p in batch],
            },
        )
        for idx, batch in enumerate(batches)
    ]


# ==============================================================================
# Graph Builder & Compiler
# ==============================================================================

def build_scout_graph(
    checkpointer: MemorySaver | None = None,
    store: InMemoryStore | None = None,
):
    """
    Construct and compile the Talent Market Scout LangGraph StateGraph.

    Returns:
        CompiledGraph ready for `.invoke()` / `.stream()` with thread_id config.
    """
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("intake_request", intake_request)
    builder.add_node("assess_clarity", assess_clarity)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("merge_and_compute", merge_and_compute)
    builder.add_node("write_brief", write_brief)

    # Linear & conditional edges
    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "assess_clarity")

    builder.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"clarify_with_user": "clarify_with_user", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_with_user", "plan_search")

    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("approve_plan", "fetch_postings")

    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyse_batch"],
    )
    builder.add_edge("broaden_search", "fetch_postings")

    # Fan-in from parallel Send("analyse_batch", ...) workers
    builder.add_edge("analyse_batch", "merge_and_compute")
    builder.add_edge("merge_and_compute", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
    )
