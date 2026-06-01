"""
Web Search Module — DuckDuckGo-based search, no API key required.

Usage:
    searcher = WebSearcher()
    urls = searcher.search("Python binary search tree tutorial", n=5)
"""

from __future__ import annotations

import re
from typing import List

# Domains to exclude from search results (low-quality / non-text)
BLOCKED_DOMAINS = {
    "youtube.com", "youtu.be",
    "reddit.com", "twitter.com", "x.com",
    "instagram.com", "facebook.com",
    "linkedin.com", "tiktok.com",
    "pinterest.com", "quora.com",
}


class WebSearcher:
    """
    Search the web for relevant URLs using DuckDuckGo.
    No API key needed.
    """

    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    def search(self, query: str, n: int = 5) -> List[str]:
        """
        Search DuckDuckGo and return up to n filtered, deduplicated URLs.

        Args:
            query: Search query string.
            n:     Maximum number of URLs to return.

        Returns:
            List of URL strings.
        """
        try:
            from ddgs import DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS
            except ImportError:
                raise ImportError(
                    "Search package not installed. Run: pip install ddgs"
                )

        results = []
        seen_urls: set[str] = set()

        try:
            with DDGS() as ddgs:
                # Request extra results to account for filtering
                raw = list(ddgs.text(query, max_results=n * 3))
        except Exception as exc:
            print(f"[WebSearcher] ⚠️  DuckDuckGo search failed: {exc}")
            return []

        for item in raw:
            url = item.get("href", "")
            if not url or url in seen_urls:
                continue
            if self._is_blocked(url):
                continue
            seen_urls.add(url)
            results.append(url)
            if len(results) >= n:
                break

        return results

    def _is_blocked(self, url: str) -> bool:
        """Return True if the URL's domain is in the blocklist."""
        # Extract domain from URL
        match = re.search(r"https?://(?:www\.)?([^/]+)", url)
        if not match:
            return True
        domain = match.group(1).lower()
        return any(blocked in domain for blocked in BLOCKED_DOMAINS)
