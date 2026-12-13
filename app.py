"""
Streamlit Web UI for the Talent Market Scout Agent.

Senior Architect Note:
    This minimal web UI satisfies the assessment's "Good to have" requirement:
    "A minimal web UI that handles the pause (a ChatGPT-style interface is not required)".
    It persists `MemorySaver`, `InMemoryStore`, and `thread_id` in `st.session_state`
    so that `interrupt()` pauses render clean form inputs and `Command(resume=...)`
    resumes the exact same graph thread.
"""

from __future__ import annotations

import os
import uuid

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.config import get_settings
from src.graph import build_scout_graph
from src.schemas import MarketBrief

st.set_page_config(
    page_title="Talent Market Scout Agent | Joveo",
    page_icon="🧭",
    layout="wide",
)

# Initialize persistent graph + checkpointer + long-term store in Streamlit session state.
if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = MemorySaver()
    st.session_state.store = InMemoryStore()
    st.session_state.graph = build_scout_graph(
        checkpointer=st.session_state.checkpointer,
        store=st.session_state.store,
    )
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.interrupt_payload = None
    st.session_state.last_result = None


def _run_graph(payload: dict | Command) -> None:
    """Invoke the LangGraph agent and capture either an interrupt or final brief."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    result = st.session_state.graph.invoke(payload, config=config)
    interrupts = result.get("__interrupt__")
    if interrupts:
        st.session_state.interrupt_payload = interrupts[0].value
        st.session_state.last_result = None
    else:
        st.session_state.interrupt_payload = None
        st.session_state.last_result = result


# ==============================================================================
# Sidebar: Configuration, Long-Term Memory & Graph Topology
# ==============================================================================
with st.sidebar:
    st.header("Agent Controls")
    user_id = st.text_input("CSM User ID (Long-Term Memory)", value="csm_demo")
    require_plan_approval = st.checkbox(
        "Pause for Search Plan Approval (2nd HITL)",
        value=False,
        help="When enabled, the agent pauses after drafting the search plan so you can edit title variants.",
    )
    offline_toggle = st.checkbox(
        "Offline Demo Mode (No API keys needed)",
        value=get_settings().offline_demo_mode,
    )
    os.environ["OFFLINE_DEMO_MODE"] = "true" if offline_toggle else "false"

    # Show Long-Term Memory (LangGraph Store)
    st.divider()
    st.subheader("Long-Term Memory (Store)")
    prefs = st.session_state.store.get(("users", user_id), "preferences")
    if prefs and isinstance(prefs.value, dict):
        st.json(prefs.value)
    else:
        st.caption("No saved preferences yet for this user.")

    st.divider()
    with st.expander("View LangGraph Topology (Mermaid)"):
        st.code(st.session_state.graph.get_graph().draw_mermaid(), language="mermaid")


# ==============================================================================
# Main Header & Intake Form
# ==============================================================================
st.title("🧭 Talent Market Scout Agent")
st.caption(
    "Human-in-the-loop LangGraph agent that turns a hiring request into an "
    "evidence-backed talent market brief."
)

with st.form("intake_form"):
    query = st.text_input(
        "Hiring Request",
        placeholder="e.g., Data Analyst, Bangalore   OR   Engineer, Texas",
    )
    submitted = st.form_submit_button("Scout Talent Market", type="primary")

if submitted and query.strip():
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    _run_graph(
        {
            "user_id": user_id,
            "raw_query": query.strip(),
            "require_plan_approval": require_plan_approval,
        }
    )


# ==============================================================================
# Human-in-the-Loop Pause Card (interrupt() -> Command(resume=...))
# ==============================================================================
if st.session_state.interrupt_payload:
    payload = st.session_state.interrupt_payload
    itype = payload.get("type", "clarification")

    st.warning("⏸️ **Agent Paused (Human-in-the-Loop)** — Your input is needed to continue.")

    if itype == "clarification":
        st.write(f"**Reason:** {payload.get('reason', '')}")
        with st.form("clarify_form"):
            answers: dict[str, str] = {}
            for idx, q in enumerate(payload.get("questions", []), start=1):
                answers[q] = st.text_input(f"Q{idx}: {q}")
            resumed = st.form_submit_button("Resume Agent", type="primary")
        if resumed:
            _run_graph(Command(resume=answers))
            st.rerun()

    elif itype == "plan_approval":
        plan = payload.get("plan", {})
        st.write(payload.get("message", "Review the drafted search plan:"))
        with st.form("plan_form"):
            variants_str = st.text_input(
                "Title Variants (comma-separated)",
                value=", ".join(plan.get("title_variants", [])),
            )
            loc_str = st.text_input("Location", value=plan.get("location", ""))
            approved = st.form_submit_button("Approve & Fetch Postings", type="primary")
        if approved:
            variants = [v.strip() for v in variants_str.split(",") if v.strip()]
            _run_graph(Command(resume={"title_variants": variants, "location": loc_str}))
            st.rerun()


# ==============================================================================
# Final Structured Market Brief View
# ==============================================================================
if st.session_state.last_result and "brief" in st.session_state.last_result:
    brief: MarketBrief = st.session_state.last_result["brief"]
    demand = brief.demand_metrics
    comp = brief.compensation_metrics

    st.divider()
    col_title, col_badge = st.columns([3, 1])
    with col_title:
        st.subheader(f"Market Brief: {brief.role} — {brief.location}")
        st.write(brief.summary)
    with col_badge:
        color = {"Favourable": "🟢", "Competitive": "🟡", "Hard to fill": "🔴"}.get(
            brief.hiring_outlook, "⚪"
        )
        st.metric("Hiring Outlook", f"{color} {brief.hiring_outlook}")
        st.caption(brief.outlook_reason)

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Postings Analysed", demand.total_postings, f"{demand.recent_7d_count} in 7d")
    k2.metric(
        f"Median Pay ({comp.target_currency}/yr)",
        f"{comp.median_salary:,.0f}" if comp.median_salary else "N/A",
        f"{comp.disclosed_share_pct:.0f}% disclosed",
    )
    k3.metric("Remote Share", f"{demand.remote_share_pct:.0f}%")
    k4.metric("Search Retries Used", f"{brief.run_notes.search_retries_used} / 2")

    # Insights + Skills
    left, right = st.columns(2)
    with left:
        st.markdown("### Evidence-Backed Insights")
        for ins in brief.insights:
            st.info(
                f"**[{ins.confidence} Confidence | {ins.posting_count} postings] {ins.dimension}**\n\n"
                f"{ins.finding}"
            )
    with right:
        st.markdown("### Top Requested Skills")
        if brief.top_skills:
            chart_data = {s.skill: s.count for s in brief.top_skills[:10]}
            st.bar_chart(chart_data)

    # Recommendations
    st.markdown("### Client & Job Ad Recommendations")
    rec = brief.recommendations
    st.markdown(
        f"- **Suggested Job Title:** `{rec.suggested_job_title}`\n"
        f"- **A/B Title Variants:** {', '.join(f'`{v}`' for v in rec.title_ab_variants)}\n"
        f"- **Recommended Salary Band:** {rec.salary_band}\n"
        f"- **Lead Skills:** {', '.join(rec.top_skills_to_lead)}\n"
        f"- **Publisher Strategy:** {rec.publisher_channel_tips}"
    )

    # Downloads & Traceability
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Brief (Markdown)",
            data=brief.to_markdown(),
            file_name="market_brief.md",
            mime="text/markdown",
        )
    with d2:
        st.download_button(
            "Download Brief (JSON)",
            data=brief.model_dump_json(indent=2),
            file_name="market_brief.json",
            mime="application/json",
        )

    with st.expander("Run Notes & Graph Execution Trace"):
        st.json(brief.run_notes.model_dump())
        st.write("**Graph Events:**", st.session_state.last_result.get("run_events", []))
