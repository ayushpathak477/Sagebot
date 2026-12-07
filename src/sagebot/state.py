"""LangGraph state definition and privacy-safe session reset for Sagebot."""

from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, RemoveMessage
from langgraph.graph.message import add_messages


class SagebotState(TypedDict):
    """Shared state passed across all nodes in the Sagebot patient education workflow."""

    messages: Annotated[list[BaseMessage], add_messages]
    topic: str
    topic_valid: bool
    search_results: str
    sources: list[dict]
    search_error: str
    summary: str
    quiz_question: str
    patient_answer: str
    grade_feedback: str
    continue_session: bool


def build_reset_payload(messages: list[BaseMessage]) -> dict:
    """Return a state update that wipes prior messages and patient topic data.

    Ensures zero carryover between health topics for patient privacy and accuracy.
    """
    removals = [
        RemoveMessage(id=msg.id)
        for msg in messages
        if getattr(msg, "id", None) is not None
    ]
    return {
        "messages": removals,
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