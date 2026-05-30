import logging
from typing import Dict, Any, Type
from pydantic import BaseModel, Field
import httpx
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

from aria.tools.base import AgentCommand

logger = logging.getLogger("aria.tools.web_search")


class WebSearchSchema(BaseModel):
    query: str = Field(description="The search query keywords to look up on the web.")


class WebSearchCommand(AgentCommand):
    """
    Queries DuckDuckGo search and scrapes top matching web pages.
    """

    def __init__(self, max_results: int = 3, scrape_timeout: float = 5.0) -> None:
        super().__init__()
        self.max_results = max_results
        self.scrape_timeout = scrape_timeout

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Queries the web for real-time information using DuckDuckGo search "
            "and crawls the top page results, filtering out boilerplate navigation and ads."
        )

    @property
    def args_schema(self) -> Type[BaseModel]:
        return WebSearchSchema

    def _scrape_page(self, url: str) -> str:
        """Helper to scrape text content from a URL safely."""
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        try:
            with httpx.Client(
                headers=headers, timeout=self.scrape_timeout, follow_redirects=True
            ) as client:
                response = client.get(url)

                if response.status_code != 200:
                    return f"[Error: HTTP Status {response.status_code} - Scrape blocked or page unavailable]"

                soup = BeautifulSoup(response.text, "html.parser")

                # Strip out formatting/script tags that clutter text
                for element in soup(
                    [
                        "script",
                        "style",
                        "nav",
                        "header",
                        "footer",
                        "aside",
                        "form",
                        "button",
                        "iframe",
                    ]
                ):
                    element.decompose()

                blocks = []
                for tag in soup.find_all(["p", "h1", "h2", "h3", "h4", "li"]):
                    text = tag.get_text().strip()
                    if text:
                        blocks.append(text)

                content = "\n".join(blocks)

                # Restrict context length so as not to exhaust local model context windows
                if len(content) > 2000:
                    content = (
                        content[:2000]
                        + "\n... [Scraped text truncated to 2000 characters]"
                    )

                return content if content.strip() else "[No text content found on page]"

        except httpx.ConnectTimeout:
            return "[Error: Connection timeout. The server took too long to respond.]"
        except httpx.HTTPStatusError as exc:
            return f"[Error: HTTP Status Error: {exc.response.status_code}]"
        except Exception as exc:
            return f"[Error: Scraper exception: {str(exc)}]"

    def execute(self, args: Dict[str, Any]) -> str:
        query = args.get("query", "")
        if not query.strip():
            return "[Error: No query was provided for search.]"

        logger.info(f"Running web search query: '{query}'")

        search_results = []
        try:
            with DDGS() as ddgs:
                results = ddgs.text(query, max_results=self.max_results)
                if results:
                    search_results = list(results)
        except Exception as exc:
            return f"[Error: DuckDuckGo search failed: {exc}]"

        if not search_results:
            return "[No search results found on the web for your query]"

        compiled_responses = []
        for rank, result in enumerate(search_results, start=1):
            title = result.get("title", "No Title")
            url = result.get("href", "")
            snippet = result.get("body", "No snippet")

            compiled_responses.append(
                f"### [Result {rank}] {title}\nURL: {url}\nSnippet: {snippet}"
            )

            if url:
                logger.info(f"Scraping page: {url}")
                page_text = self._scrape_page(url)
                compiled_responses.append(f"Scraped Content:\n{page_text}\n")
            else:
                compiled_responses.append("Scraped Content:\n[No URL to scrape]\n")

            compiled_responses.append("-" * 40 + "\n")

        return "\n".join(compiled_responses)
