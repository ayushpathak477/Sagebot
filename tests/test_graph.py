"""Unit and workflow tests for Sagebot."""

from langchain_core.messages import AIMessage, HumanMessage
from sagebot import nodes
from sagebot.graph import (
    build_graph,
    create_initial_state,
    route_after_session,
    route_after_validation,
)
from sagebot.prompts import TOPIC_VALIDATION_SYSTEM_PROMPT
from sagebot.state import build_reset_payload


class FakeBoundLLM:
    """Stub LLM that emits a valid Tavily tool call."""

    def invoke(self, messages):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "tavily_search_results_json",
                    "args": {"query": "reputable medical overview"},
                    "id": "call_test_1",
                }
            ],
        )


NON_HEALTH_TOPICS = {"best pizza in new york", "asdfgh"}


class FakeLLM:
    """Stub LLM returning deterministic responses based on node temperature."""

    def __init__(self, temperature: float = 0.2):
        self.temperature = temperature

    def bind_tools(self, tools):
        return FakeBoundLLM()

    def invoke(self, messages):
        prompt_text = messages[-1].content
        if messages[0].content == TOPIC_VALIDATION_SYSTEM_PROMPT:
            topic = prompt_text.removeprefix("<patient_input>").removesuffix("</patient_input>")
            return AIMessage(content="INVALID" if topic.lower() in NON_HEALTH_TOPICS else "VALID")
        if self.temperature == 0.2:
            topic_line = prompt_text.splitlines()[0]
            return AIMessage(
                content=(
                    f"Paragraph 1 about {topic_line}.\n\n"
                    "Paragraph 2 covering key symptoms from search results.\n\n"
                    "Paragraph 3 covering care options from search results."
                )
            )
        if self.temperature == 0.3:
            return AIMessage(content="Based on the summary, what are the key symptoms mentioned?")
        return AIMessage(
            content="Grade: A\nFeedback: Accurate answer. As noted in the summary, 'key symptoms from search results'."
        )


class FakeSearchTool:
    """Stub Tavily search tool returning deterministic medical snippets."""

    def invoke(self, query: str):
        return [
            {
                "url": "https://www.mayoclinic.org/example",
                "content": f"Trusted clinical overview for query: {query}",
            }
        ]


def test_create_initial_state_defaults():
    state = create_initial_state()
    assert state["messages"] == []
    assert state["topic"] == ""
    assert state["continue_session"] is True


def test_route_after_session():
    state = create_initial_state()
    state["continue_session"] = True
    assert route_after_session(state) == "restart"

    state["continue_session"] = False
    assert route_after_session(state) == "exit"


def test_route_after_validation():
    state = create_initial_state()
    assert route_after_validation(state) == "invalid"

    state["topic_valid"] = True
    assert route_after_validation(state) == "valid"


def test_build_reset_payload_wipes_messages_and_fields():
    messages = [
        HumanMessage(content="Secret patient condition", id="msg-1"),
        AIMessage(content="Private summary", id="msg-2"),
    ]
    payload = build_reset_payload(messages)

    assert len(payload["messages"]) == 2
    assert payload["topic"] == ""
    assert payload["search_results"] == ""
    assert payload["summary"] == ""
    assert payload["quiz_question"] == ""
    assert payload["patient_answer"] == ""
    assert payload["grade_feedback"] == ""


def test_graph_contains_expected_nodes():
    graph = build_graph(with_memory=False)
    node_names = set(graph.get_graph().nodes.keys())
    expected_nodes = {
        "ask_topic",
        "validate_topic",
        "plan_search",
        "execute_search",
        "summarize",
        "display_summary",
        "generate_quiz",
        "ask_quiz",
        "grade_quiz",
        "display_grade",
        "ask_continue",
        "reset_state",
    }
    assert expected_nodes.issubset(node_names)


def test_full_two_topic_workflow_resets_state_for_privacy(monkeypatch):
    """Simulate two back-to-back topics and verify zero data leaks from Topic 1 into Topic 2."""
    user_inputs = iter(
        [
            "Type 2 Diabetes",       # Topic 1
            "",                      # Ready for quiz 1
            "Key symptoms listed.",  # Answer 1
            "yes",                   # Continue to new topic
            "Asthma",                # Topic 2
            "",                      # Ready for quiz 2
            "Airway symptoms.",      # Answer 2
            "no",                    # Exit session
        ]
    )

    monkeypatch.setattr("builtins.input", lambda _: next(user_inputs))
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.2: FakeLLM(temperature=temperature))
    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: FakeSearchTool())

    graph = build_graph(with_memory=True)
    final_state = graph.invoke(
        create_initial_state(),
        config={"configurable": {"thread_id": "pytest-privacy-check"}, "recursion_limit": 100},
    )

    assert final_state["topic"] == "Asthma"
    assert final_state["continue_session"] is False
    assert "Grade: A" in final_state["grade_feedback"]

    # Privacy check: Topic 1 must be completely purged from state and message history
    all_message_text = " ".join(str(m.content) for m in final_state["messages"])
    assert "Type 2 Diabetes" not in final_state["summary"]
    assert "Type 2 Diabetes" not in all_message_text
    assert "Asthma" in all_message_text


def test_non_health_topic_is_rejected_and_reprompted(monkeypatch):
    """Unrelated input must not be searched or summarized; the patient is asked again."""
    user_inputs = iter(
        [
            "best pizza in New York",  # Rejected: not health-related
            "asdfgh",                  # Rejected: gibberish
            "Migraine",                # Accepted
            "",                        # Ready for quiz
            "Headache triggers.",      # Answer
            "no",                      # Exit session
        ]
    )
    searched_queries = []

    class RecordingSearchTool(FakeSearchTool):
        def invoke(self, query: str):
            searched_queries.append(query)
            return super().invoke(query)

    monkeypatch.setattr("builtins.input", lambda _: next(user_inputs))
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.2: FakeLLM(temperature=temperature))
    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: RecordingSearchTool())

    graph = build_graph(with_memory=True)
    final_state = graph.invoke(
        create_initial_state(),
        config={"configurable": {"thread_id": "pytest-topic-validation"}, "recursion_limit": 100},
    )

    assert final_state["topic"] == "Migraine"
    assert final_state["topic_valid"] is True
    assert len(searched_queries) == 1

    all_message_text = " ".join(str(m.content) for m in final_state["messages"])
    assert "pizza" not in all_message_text.lower()
    assert "asdfgh" not in all_message_text
    assert "pizza" not in final_state["summary"].lower()
