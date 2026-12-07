# Sagebot — AI-Powered Patient Education System

Sagebot is a stateful, interactive LangGraph workflow that helps patients understand medical conditions in plain English and checks their comprehension with grounded, citation-backed quizzes.

> **Capstone project:** Accenture Stream Assessment
> **Author:** Ayush Pathak
>
> Sagebot is my implementation of the *HealthBot: AI-Powered Patient Education System* brief. A patient picks a health topic, Sagebot searches trusted medical sources, explains the topic in patient-friendly language, checks understanding with a one-question quiz, grades the answer with feedback, and then starts a fresh, privacy-safe session or exits.

## Key Features

- **Reputable Medical Search:** Uses LLM tool-calling with the LangChain community Tavily search tool, limited by `include_domains` to trusted medical sites (Mayo Clinic, Cleveland Clinic, Johns Hopkins, MedlinePlus, NIH, CDC, WHO, NHS, and others listed in `config.py`).
- **Grounded Summarization:** Translates the numbered search results into a 3–4 paragraph patient-friendly explanation based strictly on retrieved content. The summary stays clean prose, and the sources it came from are listed underneath it.
- **No-Results Handling:** If no trusted source covers a topic, Sagebot says so and asks for another topic instead of summarizing nothing.
- **Clear Search Errors:** A failed search is reported separately from an empty one. A rejected Tavily key or a used-up quota ends the session with instructions to fix it; a temporary problem such as a network error asks for the topic again.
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
    execute_search -- "sources found" --> summarize
    execute_search -- "no trusted sources" --> no_results
    no_results --> ask_topic
    execute_search -- "search failed" --> search_failed
    search_failed -- "temporary error" --> ask_topic
    search_failed -- "bad key / quota used up" --> END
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

## Getting Started

These steps take you from a fresh copy of the project to a running Sagebot session. The commands are for Windows PowerShell; macOS and Linux differences are noted where needed.

### 1. Install the prerequisites

- **uv** (Python package and project manager):
  ```powershell
  pip install uv
  ```
  You do not need to install Python 3.11 yourself. uv downloads the version the project needs (3.11.13) automatically.

- **Two free API keys:**
  - **Groq** (the language model): create a key at [console.groq.com/keys](https://console.groq.com/keys)
  - **Tavily** (medical web search): create a key at [app.tavily.com/home](https://app.tavily.com/home)

### 2. Install the project

From the project folder, run:

```powershell
uv sync
```

This creates the `.venv` virtual environment, installs every dependency from `uv.lock`, and installs Sagebot itself, which also sets up the `sage` command.

### 3. Add your API keys

Copy the template to `config.env`:

```powershell
copy config.env.example config.env     # macOS/Linux: cp config.env.example config.env
```

Open `config.env` and paste in your keys:

```env
GROQ_API_KEY="gsk_..."
TAVILY_API_KEY="tvly-..."
```

`config.env` is listed in `.gitignore`, so your keys are never committed.

### 4. Start Sagebot

```powershell
uv run sage
```

That's it. To type just `sage`, activate the virtual environment first:

```powershell
.\.venv\Scripts\Activate     # macOS/Linux: source .venv/bin/activate
sage
```

To quit at any point, press `Ctrl+C`.

### What a session looks like

1. Type a health topic, for example `type 2 diabetes` or `migraine`. Non-health topics are politely rejected.
2. Read the summary and the list of sources it came from, then press **Enter** when you're ready.
3. Answer the comprehension question in your own words.
4. Read your grade (A–F) and the feedback, which quotes the summary.
5. Type `yes` to learn about another topic (all previous data is cleared first) or `no` to exit.

## Other Ways to Run

**Jupyter notebook demo**

```powershell
uv run jupyter notebook notebooks/sagebot_demo.ipynb
```

Run all cells. The notebook draws the workflow graph, then starts an interactive session using Jupyter's input boxes. In VS Code, you can instead open the notebook and select the `.venv` kernel.

**Test suite**

```powershell
uv run pytest -v
```

The tests use stand-in models and search results, so they need no API keys and make no network calls.

**API connection check**

```powershell
uv run python -m sagebot.config
```

This sends one test message to Groq and one search to Tavily to confirm your keys work.

## Troubleshooting

- **`Missing required environment variables`:** `config.env` is missing, misnamed, or one of the keys is empty. It must be in the project root, next to `pyproject.toml`.
- **"The medical search service rejected Sagebot's API key":** the Tavily key in `config.env` is wrong. Copy it again from [app.tavily.com/home](https://app.tavily.com/home), check there are no extra spaces or missing quotes, then start Sagebot again.
- **"The medical search service's usage limit has been reached":** your Tavily plan's monthly searches are used up (the free plan includes 1,000), or you searched too quickly. Wait a minute, or check your usage at [app.tavily.com](https://app.tavily.com).
- **A traceback ending in `AuthenticationError` or `401` right after you enter a topic:** the Groq key in `config.env` is wrong. Copy it again from [console.groq.com/keys](https://console.groq.com/keys).
- **`Rate limit reached` (error 429) from Groq:** the free tier allows about 8,000 tokens per minute, and each topic uses several model calls. Wait about a minute, then try again.
- **`Activate` is blocked in PowerShell:** use `uv run sage` instead, or allow local scripts with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **`sage` is not recognized:** run `uv sync` again, and make sure the virtual environment is activated (or use `uv run sage`).
