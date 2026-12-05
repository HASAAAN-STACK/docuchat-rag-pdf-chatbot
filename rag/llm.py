"""Thin wrappers around an OpenAI-compatible API for embeddings and chat.

Any provider with an OpenAI-compatible endpoint works (OpenAI, Azure OpenAI,
Groq, Together, a local Ollama server, ...) by setting OPENAI_BASE_URL.
"""

from __future__ import annotations

import os

from openai import OpenAI


def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )


class Embedder:
    def __init__(self, client: OpenAI | None = None, model: str | None = None):
        self.client = client or get_client()
        self.model = model or os.getenv("EMBED_MODEL", "text-embedding-3-small")

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


class ChatModel:
    def __init__(self, client: OpenAI | None = None, model: str | None = None):
        self.client = client or get_client()
        self.model = model or os.getenv("CHAT_MODEL", "gpt-4o-mini")

    def complete(self, messages: list[dict], temperature: float = 0.1) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature
        )
        return resp.choices[0].message.content or ""
