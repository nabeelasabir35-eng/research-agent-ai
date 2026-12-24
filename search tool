"""A free web search tool for the agent, using DuckDuckGo (no API key needed)."""

from typing import Type

from crewai.tools import BaseTool
from ddgs import DDGS
from pydantic import BaseModel, Field, PrivateAttr


class SearchInput(BaseModel):
    """What the agent has to send to the tool."""

    query: str = Field(..., description="A short web search query.")


class DuckDuckGoSearchTool(BaseTool):
    name: str = "web_search"
    description: str = "Search the web with DuckDuckGo. Returns titles, links and short summaries."
    args_schema: Type[BaseModel] = SearchInput

    # Remembers the links found, so the app can show them to the user.
    _found: dict = PrivateAttr(default_factory=dict)

    @property
    def found(self) -> dict:
        return self._found

    def _run(self, query: str) -> str:
        results = []

        # Try DuckDuckGo first. If it blocks or fails, let ddgs pick another search engine.
        for backend in ("duckduckgo", "auto"):
            try:
                results = DDGS(timeout=10).text(query, max_results=4, backend=backend)
            except Exception:
                results = []
            if results:
                break

        if not results:
            return "No search results. Do not invent facts or links."

        lines = []
        for item in results:
            title = item.get("title", "No title")
            link = item.get("href", "")
            # Keep summaries short: Groq's free plan limits tokens per minute.
            summary = item.get("body", "")[:250]
            self._found[link] = title
            lines.append(f"Title: {title}\nLink: {link}\nSummary: {summary}")

        return "\n\n".join(lines)
