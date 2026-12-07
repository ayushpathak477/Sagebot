"""Unit and workflow tests for Sagebot."""

from langchain_core.messages import AIMessage, HumanMessage
from sagebot import config, nodes
from sagebot.graph import (
    build_graph,
    create_initial_state,
    route_after_search,
    route_after_search_failure,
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


def test_route_after_search():
    state = create_initial_state()
    assert route_after_search(state) == "empty"

    state["search_error"] = "HTTPError('401 Client Error: Unauthorized')"
    assert route_after_search(state) == "error"

    # Sources win: if one search worked, a failure in another call is ignored
    state["sources"] = [{"title": "Overview", "url": "https://www.mayoclinic.org/x"}]
    assert route_after_search(state) == "found"


def test_route_after_search_failure():
    state = create_initial_state()
    assert route_after_search_failure(state) == "retry"

    state["continue_session"] = False
    assert route_after_search_failure(state) == "exit"


def test_classify_search_error():
    unauthorized = "HTTPError('401 Client Error: Unauthorized for url: https://api.tavily.com/search')"
    assert nodes.classify_search_error(unauthorized) == "auth"
    assert nodes.classify_search_error("HTTPError('403 Client Error: Forbidden')") == "auth"
    assert nodes.classify_search_error("HTTPError('432 Client Error')") == "limit"
    assert nodes.classify_search_error("HTTPError('429 Client Error: Too Many Requests')") == "limit"
    network = "ConnectionError(MaxRetryError('Failed to establish a new connection'))"
    assert nodes.classify_search_error(network) == "other"


def test_search_tool_is_limited_to_trusted_medical_domains(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(config, "load_environment", lambda: None)

    tool = config.get_search_tool(max_results=3)

    assert tool.include_domains == config.TRUSTED_MEDICAL_DOMAINS
    assert tool.exclude_domains == config.EXCLUDED_RESEARCH_DOMAINS
    assert tool.max_results == 3


def test_execute_search_numbers_and_dedupes_sources(monkeypatch):
    class DuplicateSearchTool:
        def invoke(self, query: str):
            return [
                {"title": "Asthma - Mayo Clinic", "url": "https://www.mayoclinic.org/asthma", "content": "Airways narrow."},
                {"title": "Asthma - Mayo Clinic", "url": "https://www.mayoclinic.org/asthma", "content": "Airways narrow."},
                {"title": "Empty page", "url": "https://www.cdc.gov/empty", "content": "   "},
                {"url": "https://medlineplus.gov/asthma.html", "content": "Asthma causes wheezing."},
            ]

    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: DuplicateSearchTool())
    state = create_initial_state()
    state["topic"] = "Asthma"
    state["messages"] = [FakeBoundLLM().invoke([])]

    update = nodes.execute_search_node(state)

    assert [s["url"] for s in update["sources"]] == [
        "https://www.mayoclinic.org/asthma",
        "https://medlineplus.gov/asthma.html",
    ]
    # A result without a title falls back to its URL
    assert update["sources"][1]["title"] == "https://medlineplus.gov/asthma.html"
    assert update["search_results"].startswith("Source 1: Asthma - Mayo Clinic")
    assert "Source 2: https://medlineplus.gov/asthma.html" in update["search_results"]
    assert "Empty page" not in update["search_results"]


def test_failed_search_is_recorded_as_an_error_not_as_no_sources(monkeypatch):
    class FailingSearchTool:
        def invoke(self, query: str):
            return "HTTPError('432 Client Error')"

    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: FailingSearchTool())
    state = create_initial_state()
    state["topic"] = "Asthma"
    state["messages"] = [FakeBoundLLM().invoke([])]

    update = nodes.execute_search_node(state)

    assert update["sources"] == []
    assert update["search_results"] == ""
    assert update["search_error"] == "HTTPError('432 Client Error')"
    assert "Search failed" in update["messages"][0].content


def test_search_tool_exception_is_recorded_as_an_error(monkeypatch):
    class RaisingSearchTool:
        def invoke(self, query: str):
            raise ConnectionError("network unreachable")

    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: RaisingSearchTool())
    state = create_initial_state()
    state["topic"] = "Asthma"
    state["messages"] = [FakeBoundLLM().invoke([])]

    update = nodes.execute_search_node(state)

    assert update["sources"] == []
    assert "network unreachable" in update["search_error"]


def test_build_reset_payload_wipes_messages_and_fields():
    messages = [
        HumanMessage(content="Secret patient condition", id="msg-1"),
        AIMessage(content="Private summary", id="msg-2"),
    ]
    payload = build_reset_payload(messages)

    assert len(payload["messages"]) == 2
    assert payload["topic"] == ""
    assert payload["search_results"] == ""
    assert payload["sources"] == []
    assert payload["search_error"] == ""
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
        "no_results",
        "search_failed",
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


def test_topic_with_no_trusted_results_is_reprompted(monkeypatch, capsys):
    """An empty search must not be summarized; the patient is told and asked for another topic."""
    user_inputs = iter(
        [
            "Obscure Syndrome X",  # Valid topic, but no trusted results
            "Migraine",            # Accepted and found
            "",                    # Ready for quiz
            "Headache triggers.",  # Answer
            "no",                  # Exit session
        ]
    )
    summarized_inputs = []

    class EmptyThenFoundSearchTool(FakeSearchTool):
        def invoke(self, query: str):
            return [] if not summarized_inputs and "obscure" in query.lower() else super().invoke(query)

    class TopicQueryBoundLLM:
        def invoke(self, messages):
            topic = messages[-1].content.removeprefix("Find reliable medical information about: ")
            return AIMessage(
                content="",
                tool_calls=[{"name": "tavily_search_results_json", "args": {"query": topic}, "id": "call_1"}],
            )

    class RecordingLLM(FakeLLM):
        def bind_tools(self, tools):
            return TopicQueryBoundLLM()

        def invoke(self, messages):
            if self.temperature == 0.2:
                summarized_inputs.append(messages[-1].content)
            return super().invoke(messages)

    monkeypatch.setattr("builtins.input", lambda _: next(user_inputs))
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.2: RecordingLLM(temperature=temperature))
    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: EmptyThenFoundSearchTool())

    graph = build_graph(with_memory=True)
    final_state = graph.invoke(
        create_initial_state(),
        config={"configurable": {"thread_id": "pytest-no-results"}, "recursion_limit": 100},
    )

    output = capsys.readouterr().out
    assert "couldn't find information about 'Obscure Syndrome X'" in output
    assert "Sources:" in output
    assert "https://www.mayoclinic.org/example" in output

    # Only the successful topic reached the summarizer, and the failed attempt left no trace
    assert len(summarized_inputs) == 1
    assert "Migraine" in summarized_inputs[0]
    assert final_state["topic"] == "Migraine"
    all_message_text = " ".join(str(m.content) for m in final_state["messages"])
    assert "Obscure" not in all_message_text


def test_invalid_search_key_explains_the_problem_and_ends_session(monkeypatch, capsys):
    """A rejected key fails for every topic, so Sagebot says so and stops instead of re-prompting."""
    user_inputs = iter(["Asthma"])  # Only one prompt should ever be shown
    summarized = []

    class UnauthorizedSearchTool:
        def invoke(self, query: str):
            return "HTTPError('401 Client Error: Unauthorized for url: https://api.tavily.com/search')"

    class RecordingLLM(FakeLLM):
        def invoke(self, messages):
            if self.temperature == 0.2:
                summarized.append(messages[-1].content)
            return super().invoke(messages)

    monkeypatch.setattr("builtins.input", lambda _: next(user_inputs))
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.2: RecordingLLM(temperature=temperature))
    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: UnauthorizedSearchTool())

    graph = build_graph(with_memory=True)
    final_state = graph.invoke(
        create_initial_state(),
        config={"configurable": {"thread_id": "pytest-bad-key"}, "recursion_limit": 100},
    )

    output = capsys.readouterr().out
    assert "rejected Sagebot's API key" in output
    assert "TAVILY_API_KEY" in output
    assert "couldn't find information" not in output
    assert summarized == []
    assert final_state["continue_session"] is False
    assert final_state["messages"] == []


def test_used_up_search_quota_explains_the_problem_and_ends_session(monkeypatch, capsys):
    user_inputs = iter(["Asthma"])

    class QuotaSearchTool:
        def invoke(self, query: str):
            return "HTTPError('432 Client Error')"

    monkeypatch.setattr("builtins.input", lambda _: next(user_inputs))
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.2: FakeLLM(temperature=temperature))
    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: QuotaSearchTool())

    graph = build_graph(with_memory=True)
    final_state = graph.invoke(
        create_initial_state(),
        config={"configurable": {"thread_id": "pytest-quota"}, "recursion_limit": 100},
    )

    output = capsys.readouterr().out
    assert "usage limit has been reached" in output
    assert "couldn't find information" not in output
    assert final_state["continue_session"] is False


def test_temporary_search_failure_asks_for_topic_again(monkeypatch, capsys):
    """A network hiccup may clear up, so the patient is asked again and can finish the session."""
    user_inputs = iter(
        [
            "Asthma",              # Search fails with a network error
            "Asthma",              # Retry succeeds
            "",                    # Ready for quiz
            "Airway symptoms.",    # Answer
            "no",                  # Exit session
        ]
    )
    calls = []

    class FlakySearchTool(FakeSearchTool):
        def invoke(self, query: str):
            calls.append(query)
            if len(calls) == 1:
                return "ConnectionError(MaxRetryError('Failed to establish a new connection'))"
            return super().invoke(query)

    monkeypatch.setattr("builtins.input", lambda _: next(user_inputs))
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0.2: FakeLLM(temperature=temperature))
    monkeypatch.setattr(nodes, "get_search_tool", lambda max_results=4: FlakySearchTool())

    graph = build_graph(with_memory=True)
    final_state = graph.invoke(
        create_initial_state(),
        config={"configurable": {"thread_id": "pytest-flaky"}, "recursion_limit": 100},
    )

    output = capsys.readouterr().out
    assert "couldn't be reached just now" in output
    assert "couldn't find information" not in output
    assert len(calls) == 2
    assert "Grade: A" in final_state["grade_feedback"]
    assert final_state["search_error"] == ""
