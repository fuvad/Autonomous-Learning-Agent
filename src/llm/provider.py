"""
LLM Provider — unified interface for Ollama (offline) and Groq (online).

Usage:
    llm = LLMProvider(backend="groq")
    response = llm.chat("Explain linked lists in Python")
"""

from __future__ import annotations

import os
import time
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


class LLMProvider:
    """
    Unified wrapper around Ollama (local) and Groq (cloud) LLM backends.
    Automatically falls back to Groq if Ollama is unreachable and
    `fallback_to_groq` is enabled in the config.
    """

    SUPPORTED_BACKENDS = ("ollama", "groq")

    def __init__(
        self,
        backend: str = "groq",
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        fallback_to_groq: bool = True,
        ollama_base_url: str = "http://localhost:11434",
    ):
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"backend must be one of {self.SUPPORTED_BACKENDS}")

        self.backend = backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fallback_to_groq = fallback_to_groq
        self.ollama_base_url = ollama_base_url
        self._active_backend = backend  # tracks which is actually used

        # Set default models per backend
        if backend == "ollama":
            self.model = model or "llama3.2:3b"
        else:
            self.model = model or "llama-3.3-70b-versatile"

        self._groq_client = None
        self._init_backend()

    # ──────────────────────────────────────────────────────────────
    # Initialization
    # ──────────────────────────────────────────────────────────────

    def _init_backend(self) -> None:
        """Initialize the chosen backend, with fallback logic."""
        if self.backend == "ollama":
            if self._ollama_reachable():
                self._active_backend = "ollama"
            elif self.fallback_to_groq:
                print(
                    "[LLMProvider] ⚠️  Ollama not reachable — falling back to Groq."
                )
                self._active_backend = "groq"
                self._init_groq()
            else:
                raise RuntimeError(
                    "Ollama is not running and fallback_to_groq=False. "
                    "Start Ollama with: ollama serve"
                )
        else:
            self._init_groq()
            self._active_backend = "groq"

    def _ollama_reachable(self) -> bool:
        """Ping the Ollama server to check if it's running."""
        try:
            import requests
            r = requests.get(f"{self.ollama_base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def _init_groq(self) -> None:
        """Initialize Groq client, loading API key from env."""
        try:
            from groq import Groq
        except ImportError:
            raise ImportError("groq package not installed. Run: pip install groq")

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Set it in your .env file.\n"
                "Get a free key at: https://console.groq.com/keys"
            )
        self._groq_client = Groq(api_key=api_key)

    # ──────────────────────────────────────────────────────────────
    # Core Interface
    # ──────────────────────────────────────────────────────────────

    def chat(
        self,
        prompt: str,
        system: Optional[str] = None,
        retries: int = 3,
        retry_delay: float = 2.0,
    ) -> str:
        """
        Send a prompt to the active LLM backend and return the text response.

        Args:
            prompt:      User message.
            system:      Optional system instruction.
            retries:     Number of retry attempts on failure.
            retry_delay: Seconds to wait between retries.

        Returns:
            LLM response as a plain string.
        """
        last_error = None
        for attempt in range(1, retries + 1):
            try:
                if self._active_backend == "ollama":
                    return self._chat_ollama(prompt, system)
                else:
                    return self._chat_groq(prompt, system)
            except Exception as exc:
                err_str = str(exc)
                # ── Rate limit: don't retry, raise immediately ───────
                if (
                    "429" in err_str
                    or "rate_limit" in err_str.lower()
                    or "rate limit" in err_str.lower()
                    or "too many requests" in err_str.lower()
                ):
                    if self._active_backend == "groq" and self._ollama_reachable():
                        print("[LLMProvider] ⚠️  Groq rate-limited. Dynamically switching to Ollama...")
                        self._active_backend = "ollama"
                        self.model = "llama3.2:3b"  # Default local model
                        continue  # Let the retry loop handle the Ollama call
                    
                    raise RuntimeError(
                        f"429 Rate limit reached on {self._active_backend}. "
                        f"Original error: {exc}"
                    ) from exc
                last_error = exc
                if attempt < retries:
                    time.sleep(retry_delay)
        raise RuntimeError(
            f"LLM call failed after {retries} attempts. Last error: {last_error}"
        )

    def _chat_ollama(self, prompt: str, system: Optional[str]) -> str:
        """Call Ollama via the ollama Python SDK."""
        try:
            import ollama
        except ImportError:
            raise ImportError("ollama package not installed. Run: pip install ollama")

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = ollama.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        )
        return response["message"]["content"].strip()

    def _chat_groq(self, prompt: str, system: Optional[str]) -> str:
        """Call Groq cloud API."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        completion = self._groq_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return completion.choices[0].message.content.strip()

    # ──────────────────────────────────────────────────────────────
    # Info
    # ──────────────────────────────────────────────────────────────

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def active_model(self) -> str:
        if self._active_backend == "groq" and self.backend == "ollama":
            return "llama-3.3-70b-versatile"
        return self.model

    def __repr__(self) -> str:
        return (
            f"LLMProvider(backend={self._active_backend!r}, "
            f"model={self.active_model!r})"
        )
