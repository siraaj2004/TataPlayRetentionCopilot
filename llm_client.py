"""A reliable client for the chat API (Part D, task 1).

Canonical implementation lives in
src/part_d_support_copilot/llm_client.py; this root module re-exports
it so the client is importable as `llm_client` from the repository
root, as the brief's file list names it.
"""
from src.part_d_support_copilot.llm_client import (
    BASE_DELAY,
    FALLBACK_ANSWER,
    LLMError,
    MODEL,
    call_llm,
    demonstrate_client,
)

__all__ = [
    "BASE_DELAY",
    "FALLBACK_ANSWER",
    "LLMError",
    "MODEL",
    "call_llm",
    "demonstrate_client",
]

if __name__ == "__main__":
    demonstrate_client()
