"""LangGraph workflow assembly and execution runner for Sagebot."""

from typing import Literal
import uuid
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from sagebot.nodes import (
    ask_continue_node,
    ask_quiz_node,
    ask_topic_node,
    display_grade_node,
    display_summary_node,
    execute_search_node,
    generate_quiz_node,
    grade_quiz_node,
    no_results_node,
    plan_search_node,
    reset_state_node,
    search_failed_node,
    summarize_node,
    validate_topic_node,
)
from sagebot.state import SagebotState


def route_after_validation(state: SagebotState) -> Literal["valid", "invalid"]:
    """Send health-related topics on to search; send anything else back to the topic prompt."""
    return "valid" if state.get("topic_valid", False) else "invalid"


def route_after_search(state: SagebotState) -> Literal["found", "error", "empty"]:
    """Summarize when trusted sources came back; otherwise report a failed or empty search."""
    if state.get("sources"):
        return "found"
    if state.get("search_error"):
        return "error"
    return "empty"


def route_after_search_failure(state: SagebotState) -> Literal["retry", "exit"]:
    """Ask for another topic after a temporary failure; end the session if it cannot recover."""
    return "retry" if state.get("continue_session", False) else "exit"


def route_after_session(state: SagebotState) -> Literal["restart", "exit"]:
    """Decide whether to wipe state for a new topic or end the session."""
    return "restart" if state.get("continue_session", False) else "exit"


def create_initial_state() -> SagebotState:
    """Return a clean initial state dictionary for starting Sagebot."""
    return {
        "messages": [],
        "topic": "",
        "topic_valid": False,
        "search_results": "",
        "sources": [],
        "search_error": "",
        "summary": "",
        "quiz_question": "",
        "patient_answer": "",
        "grade_feedback": "",
        "continue_session": True,
    }


def build_graph(with_memory: bool = True):
    """Assemble and compile the Sagebot LangGraph workflow."""
    builder = StateGraph(SagebotState)

    # Register single-responsibility nodes
    builder.add_node("ask_topic", ask_topic_node)
    builder.add_node("validate_topic", validate_topic_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("execute_search", execute_search_node)
    builder.add_node("no_results", no_results_node)
    builder.add_node("search_failed", search_failed_node)
    builder.add_node("summarize", summarize_node)
    builder.add_node("display_summary", display_summary_node)
    builder.add_node("generate_quiz", generate_quiz_node)
    builder.add_node("ask_quiz", ask_quiz_node)
    builder.add_node("grade_quiz", grade_quiz_node)
    builder.add_node("display_grade", display_grade_node)
    builder.add_node("ask_continue", ask_continue_node)
    builder.add_node("reset_state", reset_state_node)

    # Wire sequential workflow edges
    builder.add_edge(START, "ask_topic")
    builder.add_edge("ask_topic", "validate_topic")
    builder.add_edge("plan_search", "execute_search")
    builder.add_edge("summarize", "display_summary")
    builder.add_edge("display_summary", "generate_quiz")
    builder.add_edge("generate_quiz", "ask_quiz")
    builder.add_edge("ask_quiz", "grade_quiz")
    builder.add_edge("grade_quiz", "display_grade")
    builder.add_edge("display_grade", "ask_continue")

    # Conditional branch: only health-related topics proceed to search
    builder.add_conditional_edges(
        "validate_topic",
        route_after_validation,
        {
            "valid": "plan_search",
            "invalid": "ask_topic",
        },
    )

    # Conditional branch: summarize only when trusted sources were found, and keep
    # a failed search (bad key, quota, network) separate from a genuinely empty one
    builder.add_conditional_edges(
        "execute_search",
        route_after_search,
        {
            "found": "summarize",
            "error": "search_failed",
            "empty": "no_results",
        },
    )
    builder.add_edge("no_results", "ask_topic")
    builder.add_conditional_edges(
        "search_failed",
        route_after_search_failure,
        {
            "retry": "ask_topic",
            "exit": END,
        },
    )

    # Conditional branch: loop back through privacy reset or exit
    builder.add_conditional_edges(
        "ask_continue",
        route_after_session,
        {
            "restart": "reset_state",
            "exit": END,
        },
    )
    builder.add_edge("reset_state", "ask_topic")

    checkpointer = MemorySaver() if with_memory else None
    return builder.compile(checkpointer=checkpointer)


def print_welcome_banner() -> None:
    """Greet the patient once at the start of a session."""
    print("\n" + "=" * 60)
    print("Welcome to Sagebot — Your Patient Education Assistant")
    print("=" * 60)


def run_sagebot(session_id: str | None = None) -> dict:
    """Launch an interactive Sagebot session and return the final state."""
    print_welcome_banner()
    graph = build_graph(with_memory=True)
    thread_id = session_id or f"sagebot-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 100,
    }
    return graph.invoke(create_initial_state(), config=config)


def main() -> None:
    """CLI entry point for running Sagebot from the terminal."""
    try:
        run_sagebot()
    except KeyboardInterrupt:
        print("\nSession ended. Goodbye!")


if __name__ == "__main__":
    main()