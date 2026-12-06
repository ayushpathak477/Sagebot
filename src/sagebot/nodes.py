"""Single-responsibility LangGraph nodes for the Sagebot workflow."""

import json
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from sagebot.config import get_llm, get_search_tool
from sagebot.prompts import (
    GRADING_SYSTEM_PROMPT,
    QUIZ_SYSTEM_PROMPT,
    SEARCH_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
    TOPIC_VALIDATION_SYSTEM_PROMPT,
)
from sagebot.state import SagebotState, build_reset_payload


def ask_topic_node(state: SagebotState) -> dict:
    """Ask the patient what health topic or medical condition they want to learn about."""
    topic = ""
    while not topic:
        topic = input("What health topic or medical condition would you like to learn about? ").strip()
        if not topic:
            print("Please enter a health topic or condition to continue.")

    return {
        "topic": topic,
        "messages": [HumanMessage(content=f"I would like to learn about: {topic}")],
    }


def validate_topic_node(state: SagebotState) -> dict:
    """Check that the requested topic is health-related before spending a search on it."""
    llm = get_llm(temperature=0.0)
    prompt_messages = [
        SystemMessage(content=TOPIC_VALIDATION_SYSTEM_PROMPT),
        HumanMessage(content=f"<patient_input>{state['topic']}</patient_input>"),
    ]
    response = llm.invoke(prompt_messages)
    verdict = str(response.content).strip().upper()

    if verdict.startswith("VALID"):
        return {"topic_valid": True}

    print(
        f"\nSorry, '{state['topic']}' doesn't look like a health or medical topic. "
        "Sagebot can explain conditions, symptoms, medications, treatments, and other health topics."
    )
    # Drop the rejected request from history so it never reaches later nodes
    last_message = state["messages"][-1] if state["messages"] else None
    removals = (
        [RemoveMessage(id=last_message.id)]
        if last_message is not None and getattr(last_message, "id", None)
        else []
    )
    return {"topic_valid": False, "topic": "", "messages": removals}


def plan_search_node(state: SagebotState) -> dict:
    """Have the LLM generate a Tavily search tool call for reputable medical info."""
    print(f"\nSearching reputable medical sources for '{state['topic']}'...")
    search_tool = get_search_tool(max_results=4)
    llm_with_tools = get_llm(temperature=0.0).bind_tools([search_tool])

    prompt_messages = [
        SystemMessage(content=SEARCH_SYSTEM_PROMPT),
        HumanMessage(content=f"Find reliable medical information about: {state['topic']}"),
    ]
    ai_msg = llm_with_tools.invoke(prompt_messages)
    return {"messages": [ai_msg]}


def execute_search_node(state: SagebotState) -> dict:
    """Execute the Tavily tool call requested by the LLM and store the raw results."""
    search_tool = get_search_tool(max_results=4)
    last_message = state["messages"][-1]

    tool_messages = []
    collected_snippets = []

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        for call in last_message.tool_calls:
            query = call["args"].get("query", state["topic"])
            raw_results = search_tool.invoke(query)
            formatted = json.dumps(raw_results, indent=2)
            collected_snippets.append(formatted)
            tool_messages.append(
                ToolMessage(content=formatted, tool_call_id=call["id"])
            )
    else:
        # Fallback in case the model skips emitting a structured tool call
        raw_results = search_tool.invoke(f"{state['topic']} reputable medical overview")
        formatted = json.dumps(raw_results, indent=2)
        collected_snippets.append(formatted)
        tool_messages.append(
            ToolMessage(content=formatted, tool_call_id="fallback_tavily_call")
        )

    return {
        "search_results": "\n\n".join(collected_snippets),
        "messages": tool_messages,
    }


def summarize_node(state: SagebotState) -> dict:
    """Summarize the Tavily search results into a 3-4 paragraph patient-friendly explanation."""
    llm = get_llm(temperature=0.2)
    prompt_messages = [
        SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Health Topic: {state['topic']}\n\n"
                f"Tavily Search Results:\n{state['search_results']}\n\n"
                "Please write a 3-4 paragraph patient-friendly summary using ONLY the search results above."
            )
        ),
    ]
    response = llm.invoke(prompt_messages)
    summary_text = response.content.strip()

    return {
        "summary": summary_text,
        "messages": [AIMessage(content=summary_text)],
    }


def display_summary_node(state: SagebotState) -> dict:
    """Present the medical summary to the patient and wait until they are ready for the quiz."""
    print("\n" + "-" * 60)
    print(f"Health Summary: {state['topic']}")
    print("-" * 60)
    print(state["summary"])
    print("-" * 60)

    input("\nTake your time reading. Press Enter when you are ready for a quick comprehension check...")
    return {}


def generate_quiz_node(state: SagebotState) -> dict:
    """Create a single comprehension question based strictly on the summary."""
    llm = get_llm(temperature=0.3)
    prompt_messages = [
        SystemMessage(content=QUIZ_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Patient Summary:\n{state['summary']}\n\n"
                "Create one comprehension check question based strictly on this summary."
            )
        ),
    ]
    response = llm.invoke(prompt_messages)
    question_text = response.content.strip()

    return {
        "quiz_question": question_text,
        "messages": [AIMessage(content=question_text)],
    }


def ask_quiz_node(state: SagebotState) -> dict:
    """Display the quiz question and collect the patient's answer."""
    print("\n" + "-" * 60)
    print("Comprehension Check")
    print("-" * 60)
    print(state["quiz_question"])

    answer = ""
    while not answer:
        answer = input("\nYour answer: ").strip()
        if not answer:
            print("Please enter an answer so Sagebot can give you feedback.")

    return {
        "patient_answer": answer,
        "messages": [HumanMessage(content=answer)],
    }


def grade_quiz_node(state: SagebotState) -> dict:
    """Grade the patient's answer using only the summary and include citations."""
    llm = get_llm(temperature=0.1)
    prompt_messages = [
        SystemMessage(content=GRADING_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Patient Summary (Source of Truth):\n{state['summary']}\n\n"
                f"Quiz Question:\n{state['quiz_question']}\n\n"
                f"Patient's Answer:\n{state['patient_answer']}\n\n"
                "Provide a letter grade and feedback with direct citations from the summary."
            )
        ),
    ]
    response = llm.invoke(prompt_messages)
    feedback_text = response.content.strip()

    return {
        "grade_feedback": feedback_text,
        "messages": [AIMessage(content=feedback_text)],
    }


def display_grade_node(state: SagebotState) -> dict:
    """Display the grade and cited feedback to the patient."""
    print("\n" + "-" * 60)
    print("Your Comprehension Check Results")
    print("-" * 60)
    print(state["grade_feedback"])
    print("-" * 60)
    return {}


def ask_continue_node(state: SagebotState) -> dict:
    """Ask if the patient wants to learn about another health topic or exit."""
    while True:
        choice = input("\nWould you like to learn about another health topic? (yes/no): ").strip().lower()
        if choice in ("yes", "y"):
            return {"continue_session": True}
        if choice in ("no", "n"):
            print("\nThank you for using Sagebot. Wishing you good health!")
            return {"continue_session": False}
        print("Please type 'yes' or 'no'.")


def reset_state_node(state: SagebotState) -> dict:
    """Clear previous topic data and messages before starting a new topic."""
    print("\nResetting session state for your privacy...")
    return build_reset_payload(state.get("messages", []))