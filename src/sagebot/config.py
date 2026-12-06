"""Environment configuration and client factories for Sagebot."""

from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / "config.env"

# Tavily only returns pages from these sites (subdomains included), so every
# summary is built from established medical authorities rather than the open web.
TRUSTED_MEDICAL_DOMAINS = [
    "mayoclinic.org",
    "clevelandclinic.org",
    "hopkinsmedicine.org",
    "medlineplus.gov",
    "nih.gov",
    "cancer.gov",
    "cdc.gov",
    "who.int",
    "nhs.uk",
    "heart.org",
]

# nih.gov also hosts PubMed and PubMed Central research papers; they are reliable
# but written for clinicians, so keep NIH results to its patient-facing pages.
EXCLUDED_RESEARCH_DOMAINS = [
    "pubmed.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
]


def load_environment() -> None:
    """Load API credentials from config.env and verify required keys exist."""
    load_dotenv(dotenv_path=ENV_PATH)

    missing_keys = [
        key for key in ("GROQ_API_KEY", "TAVILY_API_KEY") if not os.getenv(key)
    ]
    if missing_keys:
        raise EnvironmentError(
            f"Missing required environment variables in {ENV_PATH}: {', '.join(missing_keys)}"
        )


def get_llm(model_name: str = "openai/gpt-oss-120b", temperature: float = 0.2) -> ChatGroq:
    """Return a configured Groq chat model instance."""
    load_environment()
    return ChatGroq(model=model_name, temperature=temperature)


def get_search_tool(max_results: int = 4) -> TavilySearchResults:
    """Return the LangChain community Tavily search tool limited to trusted medical sites."""
    load_environment()
    return TavilySearchResults(
        max_results=max_results,
        include_domains=TRUSTED_MEDICAL_DOMAINS,
        exclude_domains=EXCLUDED_RESEARCH_DOMAINS,
    )


if __name__ == "__main__":
    print("Checking Sagebot API connections...")
    load_environment()
    print("[OK] Environment variables loaded from config.env")

    llm = get_llm()
    llm_reply = llm.invoke("Reply with the single word: READY")
    print(f"[OK] Groq response: {llm_reply.content.strip()}")

    search_tool = get_search_tool(max_results=1)
    search_results = search_tool.invoke("Mayo Clinic hypertension overview")
    print(f"[OK] Tavily returned {len(search_results)} result(s).")