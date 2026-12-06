# Sagebot — AI-Powered Patient Education System

Sagebot is a stateful, interactive LangGraph workflow that helps patients understand medical conditions in plain English and checks their comprehension with grounded, citation-backed quizzes.

## Key Features

- **Reputable Medical Search:** Uses LLM tool-calling with the LangChain community Tavily search tool to retrieve up-to-date clinical information.
- **Grounded Summarization:** Translates search results into a 3–4 paragraph patient-friendly explanation strictly based on retrieved content.
- **Comprehension Check & Cited Grading:** Generates a single open-ended question from the summary, grades the patient's answer (`A`–`F`), and quotes supporting phrases from the summary.
- **Privacy-Safe Session Loop:** Allows patients to explore multiple topics in one run while completely wiping prior messages and health fields between topics.

## Architecture

```mermaid
flowchart TD
    START([START]) --> ask_topic
    ask_topic --> validate_topic
    validate_topic -- "health topic" --> plan_search
    validate_topic -- "not health-related" --> ask_topic
    plan_search --> execute_search
    execute_search --> summarize
    summarize --> display_summary
    display_summary --> generate_quiz
    generate_quiz --> ask_quiz
    ask_quiz --> grade_quiz
    grade_quiz --> display_grade
    display_grade --> ask_continue
    ask_continue -- "yes (restart)" --> reset_state
    reset_state --> ask_topic
    ask_continue -- "no (exit)" --> END([END])
```

## Project Structure

```text
Sagebot/
├── config.env.example         # API key template
├── requirements.txt           # Project dependencies
├── pyproject.toml             # uv project metadata
├── src/
│   └── sagebot/
│       ├── config.py          # Environment loader & Groq/Tavily factories
│       ├── state.py           # LangGraph state schema & privacy reset helper
│       ├── prompts.py         # Grounded system prompts
│       ├── nodes.py           # Single-responsibility workflow nodes
│       └── graph.py           # Graph builder, conditional edges & runner
├── notebooks/
│   └── sagebot_demo.ipynb     # Interactive Jupyter notebook demo
└── tests/
    └── test_graph.py          # Automated pytest unit & workflow tests
```

## Setup & Usage

1. **Create and activate the environment**
   ```powershell
   uv venv --python 3.11.13
   .\.venv\Scripts\Activate
   uv add -r requirements.txt
   ```

2. **Configure API keys**
   Copy `config.env.example` to `config.env` and add your keys:
   ```env
   GROQ_API_KEY="gsk_..."
   TAVILY_API_KEY="tvly-..."
   ```

3. **Run Sagebot in the terminal**
   ```powershell
   $env:PYTHONPATH="src"
   python -m sagebot.graph
   ```

4. **Run the interactive Jupyter notebook**
   Open `notebooks/sagebot_demo.ipynb` using the `.venv` kernel and run all cells.

5. **Run the test suite**
   ```powershell
   $env:PYTHONPATH="src"
   pytest -v
   ```