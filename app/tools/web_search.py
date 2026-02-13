"""
Web Search & Scraping Tools

Search the web using DuckDuckGo and scrape website content using BeautifulSoup.
No external API keys required — uses only requests + BeautifulSoup.
"""

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from urllib.parse import urlparse, parse_qs, unquote


_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def _extract_real_url(ddg_href: str) -> str:
    """Extract the actual destination URL from a DuckDuckGo redirect link.

    DuckDuckGo wraps results in redirect URLs like:
      //duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=...

    This extracts and decodes the real URL from the 'uddg' parameter.
    Falls back to the original href if parsing fails.
    """
    # Normalize protocol-relative URLs
    if ddg_href.startswith("//"):
        ddg_href = "https:" + ddg_href

    try:
        parsed = urlparse(ddg_href)
        params = parse_qs(parsed.query)
        if "uddg" in params:
            return unquote(params["uddg"][0])
    except Exception:
        pass

    return ddg_href


@tool
def search_google(query: str) -> str:
    """Search the web for information. Only use this tool when the user
    explicitly asks to search, Google something, or look something up online."""

    try:
        # Use DuckDuckGo HTML lite (no API key, no JS required)
        params = {"q": query}
        response = requests.get(
            "https://html.duckduckgo.com/html/",
            params=params,
            headers=_HEADERS,
            timeout=15,
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # DuckDuckGo lite puts results in <a class="result__a"> tags
        results = []
        for i, link in enumerate(soup.select("a.result__a"), 1):
            title = link.get_text(strip=True)
            raw_href = link.get("href", "")
            url = _extract_real_url(raw_href)

            # Get the snippet text (sibling element)
            snippet_tag = link.find_parent("div")
            snippet = ""
            if snippet_tag:
                snippet_el = snippet_tag.find("a", class_="result__snippet")
                if snippet_el:
                    snippet = snippet_el.get_text(strip=True)

            results.append(f"{i}. **{title}**\n   {snippet}\n   Source: {url}")

            if i >= 5:  # Limit to top 5 results
                break

        if not results:
            return f"No search results found for: {query}"

        return "\n\n".join(results)

    except Exception as e:
        return f"Search error: {e}"


@tool
def scrape_url(url: str) -> str:
    """Scrape a website URL and return its text content. Only use this tool
    when the user explicitly asks to visit, read, or scrape a specific URL
    or website link."""

    try:
        response = requests.get(url, headers=_HEADERS, timeout=15)
        response.raise_for_status()
    except requests.exceptions.MissingSchema:
        # Try adding https:// if the user forgot
        try:
            url = f"https://{url}"
            response = requests.get(url, headers=_HEADERS, timeout=15)
            response.raise_for_status()
        except Exception as e:
            return f"Error fetching URL: {e}"
    except Exception as e:
        return f"Error fetching URL: {e}"

    # Parse HTML and extract text
    soup = BeautifulSoup(response.text, "html.parser")

    # Remove script, style, nav, header, footer elements
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
        tag.decompose()

    # Get text content
    text = soup.get_text(separator="\n", strip=True)

    # Clean up excessive whitespace
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    clean_text = "\n".join(lines)

    # Truncate if too long
    max_chars = 10_000
    if len(clean_text) > max_chars:
        clean_text = clean_text[:max_chars] + f"\n\n[... truncated - page was {len(text)} chars total ...]"

    if not clean_text:
        return "Could not extract text from this page (it may require JavaScript to render)."

    return f"Content from {url}:\n\n{clean_text}"
