"""
Provider-independent LLM interface for CareVision AI:
  - Primary : Google Gemini (google-genai SDK, default 'gemini-3.5-flash-lite')
  - Backup  : Groq (groq SDK, default 'openai/gpt-oss-120b')
  - Offline : Grounded Extractive Fallback (returns retrieved official excerpts + citations cleanly)

API keys are read strictly from environment variables (GEMINI_API_KEY / GROQ_API_KEY).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod

from rag.config import RAGConfig


class BaseLLM(ABC):
    provider_name: str = "base"
    model_name: str = ""
    is_generative: bool = True

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 900, temperature: float = 0.2) -> str:
        raise NotImplementedError


class GeminiLLM(BaseLLM):
    provider_name = "gemini"

    def __init__(self, model_name: str = "gemini-3.5-flash-lite", api_key: str | None = None):
        from google import genai
        from google.genai import types

        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY environment variable is not set.")
        self.model_name = model_name
        self._client = genai.Client(api_key=key)
        self._types = types

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 900, temperature: float = 0.2) -> str:
        cfg = self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        resp = self._client.models.generate_content(model=self.model_name, contents=user_prompt, config=cfg)
        return (resp.text or "").strip()


class GroqLLM(BaseLLM):
    provider_name = "groq"

    def __init__(self, model_name: str = "openai/gpt-oss-120b", api_key: str | None = None):
        from groq import Groq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY environment variable is not set.")
        self.model_name = model_name
        self._client = Groq(api_key=key)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 900, temperature: float = 0.2) -> str:
        resp = self._client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


class ExtractiveFallbackLLM(BaseLLM):
    """Offline fallback when no API key is configured; returns grounded retrieved excerpts verbatim."""

    provider_name = "extractive_offline"
    model_name = "grounded-retrieval-only"
    is_generative = False

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 900, temperature: float = 0.0) -> str:
        # Extract the retrieved evidence section cleanly
        for marker in ("VERIFIED MEDICAL REFERENCE:", "RETRIEVED VERIFIED MEDICAL EVIDENCE:"):
            if marker in user_prompt:
                evidence = user_prompt.split(marker, 1)[1].split("USER QUESTION:", 1)[0].strip()
                return (
                    "*(Offline Retrieval Mode — set `GEMINI_API_KEY` or `GROQ_API_KEY` for synthesized answers)*\n\n"
                    f"{evidence[:1800]}\n\n"
                    "**Note:** This information is for educational support only and is not a medical diagnosis."
                )
        return "Set GEMINI_API_KEY or GROQ_API_KEY to enable synthesized responses."


def create_llm(cfg: RAGConfig) -> BaseLLM:
    """Instantiate configured LLM provider with automatic fallback (Gemini -> Groq -> Offline)."""
    pref = cfg.llm_provider.lower()

    def _try_gemini():
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            try:
                return GeminiLLM(model_name=cfg.gemini_model)
            except Exception:
                return None
        return None

    def _try_groq():
        if os.getenv("GROQ_API_KEY"):
            try:
                return GroqLLM(model_name=cfg.groq_model)
            except Exception:
                return None
        return None

    if pref == "gemini":
        return _try_gemini() or _try_groq() or ExtractiveFallbackLLM()
    if pref == "groq":
        return _try_groq() or _try_gemini() or ExtractiveFallbackLLM()
    if pref == "extractive":
        return ExtractiveFallbackLLM()

    # Default 'auto': Gemini primary, Groq backup, Extractive offline fallback
    return _try_gemini() or _try_groq() or ExtractiveFallbackLLM()
