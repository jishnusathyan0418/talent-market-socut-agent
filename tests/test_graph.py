"""Integration tests for the LangGraph StateGraph (HITL, retries, Send batching, Store)."""

import os
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.graph import build_scout_graph, route_after_fetch
from src.schemas import HiringRequest, JobPosting


def test_clear_request_skips_clarify_pause(monkeypatch):
    """A clear request like 'Data Analyst, Bangalore' must not trigger interrupt()."""
    monkeypatch.setenv("OFFLINE_DEMO_MODE", "true")
    graph = build_scout_graph(MemorySaver(), InMemoryStore())
    config = {"configurable": {"thread_id": "test-clear-1"}}

    result = graph.invoke(
        {"user_id": "u1", "raw_query": "Data Analyst, Bangalore"},
        config=config,
    )
    assert "__interrupt__" not in result
    brief = result["brief"]
    assert brief.role == "Data Analyst"
    assert brief.run_notes.questions_asked == []
    assert brief.demand_metrics.total_postings >= 15


def test_ambiguous_request_pauses_and_resumes_on_same_thread(monkeypatch):
    """An ambiguous request like 'Engineer, Texas' must pause, then resume with Command."""
    monkeypatch.setenv("OFFLINE_DEMO_MODE", "true")
    graph = build_scout_graph(MemorySaver(), InMemoryStore())
    config = {"configurable": {"thread_id": "test-ambig-1"}}

    first = graph.invoke(
        {"user_id": "u2", "raw_query": "Engineer, Texas"},
        config=config,
    )
    assert "__interrupt__" in first
    payload = first["__interrupt__"][0].value
    assert payload["type"] == "clarification"
    assert 1 <= len(payload["questions"]) <= 3

    answers = {q: "Software Engineer, Austin, TX" for q in payload["questions"]}
    resumed = graph.invoke(Command(resume=answers), config=config)
    assert "__interrupt__" not in resumed
    brief = resumed["brief"]
    assert "Software" in brief.role
    assert brief.run_notes.questions_asked == payload["questions"]


def test_vague_answer_does_not_crash_or_reloop(monkeypatch):
    """A vague answer like 'idk' must be handled gracefully and logged in assumptions."""
    monkeypatch.setenv("OFFLINE_DEMO_MODE", "true")
    graph = build_scout_graph(MemorySaver(), InMemoryStore())
    config = {"configurable": {"thread_id": "test-vague-1"}}

    first = graph.invoke({"user_id": "u3", "raw_query": "Engineer, Texas"}, config=config)
    questions = first["__interrupt__"][0].value["questions"]

    resumed = graph.invoke(Command(resume={questions[0]: "idk"}), config=config)
    assert "__interrupt__" not in resumed
    assert any("non-specific" in a.lower() for a in resumed["brief"].run_notes.assumptions)


def test_send_fanout_splits_over_200_postings(monkeypatch):
    """More than 200 postings must be split into multiple Send('analyse_batch', ...) tasks."""
    monkeypatch.setenv("ANALYSIS_BATCH_SIZE", "50")
    monkeypatch.setenv("MIN_POSTINGS_THRESHOLD", "10")
    postings = [
        JobPosting(id=f"p{i}", source="Test", title="Engineer", company=f"Co{i}", location="Remote")
        for i in range(210)
    ]
    sends = route_after_fetch(
        {
            "postings": postings,
            "search_retries": 0,
            "request": HiringRequest(role="Engineer", location="Remote"),
        }
    )
    assert isinstance(sends, list)
    assert len(sends) == 5  # 50 + 50 + 50 + 50 + 10


def test_long_term_store_remembers_currency(monkeypatch):
    """LangGraph Store should persist user currency preference across runs."""
    monkeypatch.setenv("OFFLINE_DEMO_MODE", "true")
    store = InMemoryStore()
    graph = build_scout_graph(MemorySaver(), store)

    graph.invoke(
        {"user_id": "csm_priya", "raw_query": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "run-1"}},
    )
    prefs = store.get(("users", "csm_priya"), "preferences")
    assert prefs is not None
    assert prefs.value["currency"] == "INR"
