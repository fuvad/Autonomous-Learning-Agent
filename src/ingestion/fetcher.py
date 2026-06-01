"""
Content Fetcher & Chunker — fetch web pages and split into text chunks.

Usage:
    fetcher = ContentFetcher()
    text = fetcher.fetch("https://docs.python.org/...")
    chunks = fetcher.chunk(text)
"""

from __future__ import annotations

import re
from typing import List, Optional

import requests
from bs4 import BeautifulSoup


class ContentFetcher:
    """
    Fetches raw HTML from a URL, extracts clean text, and chunks it
    into overlapping segments suitable for embedding.
    """

    # Tags that don't add meaningful educational content
    SKIP_TAGS = {"script", "style", "nav", "footer", "header", "aside", "form"}

    def __init__(
        self,
        timeout: int = 10,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.timeout = timeout
        self.chunk_size = chunk_size      # words per chunk
        self.chunk_overlap = chunk_overlap  # words of overlap

    # ──────────────────────────────────────────────────────────────
    # Fetch
    # ──────────────────────────────────────────────────────────────

    def fetch(self, url: str) -> Optional[str]:
        """
        Fetch a URL and return clean extracted text.
        Returns None on failure.
        """
        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/120 Safari/537.36"
                )
            }
            response = requests.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            return self._extract_text(response.text)
        except Exception as exc:
            print(f"[ContentFetcher] ⚠️  Failed to fetch {url}: {exc}")
            return None

    def _extract_text(self, html: str) -> str:
        """Parse HTML and extract meaningful text content."""
        soup = BeautifulSoup(html, "lxml")

        # Remove noisy tags
        for tag in soup.find_all(self.SKIP_TAGS):
            tag.decompose()

        # Prefer article / main content area
        content_area = (
            soup.find("article")
            or soup.find("main")
            or soup.find(id=re.compile(r"content|main|article", re.I))
            or soup.body
        )

        if content_area is None:
            return ""

        text = content_area.get_text(separator=" ", strip=True)
        return self._clean(text)

    @staticmethod
    def _clean(text: str) -> str:
        """Normalise whitespace and remove junk characters."""
        text = re.sub(r"\s+", " ", text)           # collapse whitespace
        text = re.sub(r"[^\x00-\x7F]+", " ", text)  # remove non-ASCII
        text = re.sub(r"\.{3,}", ".", text)          # collapse ellipses
        return text.strip()

    # ──────────────────────────────────────────────────────────────
    # Chunk
    # ──────────────────────────────────────────────────────────────

    def chunk(self, text: str) -> List[str]:
        """
        Split text into overlapping word-based chunks.

        Args:
            text: Clean text string.

        Returns:
            List of text chunk strings.
        """
        if not text:
            return []

        words = text.split()
        chunks: List[str] = []
        start = 0

        while start < len(words):
            end = start + self.chunk_size
            chunk_words = words[start:end]
            chunks.append(" ".join(chunk_words))
            if end >= len(words):
                break
            start = end - self.chunk_overlap  # slide with overlap

        return [c for c in chunks if len(c.split()) >= 20]  # discard tiny chunks

    # ──────────────────────────────────────────────────────────────
    # Convenience
    # ──────────────────────────────────────────────────────────────

    def fetch_and_chunk(self, url: str) -> List[str]:
        """Fetch a URL and return its text chunks in one step."""
        text = self.fetch(url)
        if not text:
            return []
        return self.chunk(text)
