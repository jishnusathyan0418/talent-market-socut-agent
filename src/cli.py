"""
Interactive CLI runner for the Talent Market Scout Agent.

Usage:
    python -m src.cli "Data Analyst, Bangalore"
    python -m src.cli "Engineer, Texas" --save-dir outputs/engineer_texas
    python -m src.cli --export-graph
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.graph import build_scout_graph
from src.schemas import MarketBrief


def run_interactive(
    query: str,
    user_id: str = "default_csm",
    require_plan_approval: bool = False,
    save_dir: str | None = None,
) -> MarketBrief:
    """Run the LangGraph agent interactively, handling any `interrupt()` pauses."""
    checkpointer = MemorySaver()
    store = InMemoryStore()
    graph = build_scout_graph(checkpointer=checkpointer, store=store)

    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[Scout Agent] Starting run (thread_id={thread_id})")
    print(f"[Scout Agent] Query: {query}\n")

    current_input: Any = {
        "user_id": user_id,
        "raw_query": query,
        "require_plan_approval": require_plan_approval,
    }

    while True:
        result = graph.invoke(current_input, config=config)
        interrupts = result.get("__interrupt__")
        if not interrupts:
            break

        payload = interrupts[0].value
        itype = payload.get("type", "clarification")

        if itype == "clarification":
            print(f"\n[PAUSE - Clarification Needed] {payload.get('reason', '')}")
            answers: dict[str, str] = {}
            for idx, q in enumerate(payload.get("questions", []), start=1):
                ans = input(f"  Q{idx}: {q}\n  > ").strip()
                answers[q] = ans
            current_input = Command(resume=answers)
        elif itype == "plan_approval":
            print("\n[PAUSE - Search Plan Approval]")
            print(json.dumps(payload.get("plan", {}), indent=2))
            resp = input("Press Enter to approve, or type comma-separated title variants to override:\n  > ").strip()
            if resp:
                variants = [v.strip() for v in resp.split(",") if v.strip()]
                current_input = Command(resume={"title_variants": variants})
            else:
                current_input = Command(resume={"approved": True})
        else:
            ans = input(f"\n[PAUSE] {payload}\n  > ").strip()
            current_input = Command(resume=ans)

    brief: MarketBrief = result["brief"]
    md = brief.to_markdown()
    print("\n" + "=" * 72)
    print(md)
    print("=" * 72)

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (out / "brief.md").write_text(md, encoding="utf-8")
        (out / "run_events.json").write_text(
            json.dumps(result.get("run_events", []), indent=2), encoding="utf-8"
        )
        print(f"\n[Saved] Outputs written to {out.resolve()}")

    return brief


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("query", nargs="?", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--user-id", default="default_csm", help="User ID for LangGraph Store memory")
    parser.add_argument("--require-plan-approval", action="store_true", help="Enable 2nd HITL pause for search plan")
    parser.add_argument("--save-dir", default=None, help="Directory to save brief.json and brief.md")
    parser.add_argument("--offline", action="store_true", help="Run in deterministic offline demo mode")
    parser.add_argument("--export-graph", action="store_true", help="Print Mermaid diagram of the compiled graph")
    args = parser.parse_args()

    if args.offline:
        os.environ["OFFLINE_DEMO_MODE"] = "true"

    if args.export_graph:
        graph = build_scout_graph()
        print(graph.get_graph().draw_mermaid())
        return

    query = args.query or input("Enter hiring request (e.g. 'Data Analyst, Bangalore'): ").strip()
    run_interactive(
        query=query,
        user_id=args.user_id,
        require_plan_approval=args.require_plan_approval,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
