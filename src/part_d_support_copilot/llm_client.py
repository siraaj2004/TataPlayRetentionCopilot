"""A reliable client for the chat API (brief task 1).

call_llm(messages, temperature=0.0, max_tokens=300) builds the
Authorization: Bearer ... and Content-Type headers, builds the payload
(model "openai/gpt-4o-mini", messages, temperature, max_tokens) and
calls mock_llm.post(mock_llm.URL, ...) by default. It returns the
text only on status 200; retries on 429 only, at most 3 retries,
waiting BASE_DELAY x 2**n seconds before retry number n (n = 0, 1, 2;
BASE_DELAY = 0.05); raises a clear error without retrying for 400,
401 and 404; and notes when finish_reason is "length".

A real endpoint is reachable by configuration alone: when the
environment variable LLM_MODE=live is set, the same function uses
requests.post against the real URL with the key read from the
environment (LLM_API_KEY). No key is ever in the code, and no live
call is made during grading. See the README for the switch.
"""
import os
import time

import mock_llm
import requests

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
FALLBACK_ANSWER = "I don't have enough information to answer that."


class LLMError(Exception):
    """Raised when the chat API answers with a non-retryable error."""


def _post(messages, temperature, max_tokens):
    """Send one request and return the mock/requests response object.

    Uses mock_llm.post by default; when LLM_MODE=live is set, uses
    requests.post against the real URL with the key from the
    environment (LLM_API_KEY). The URL defaults to mock_llm.URL and
    can be overridden with LLM_URL.
    """
    headers = {
        "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', 'mock-key')}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if os.environ.get("LLM_MODE") == "live":
        url = os.environ.get("LLM_URL", mock_llm.URL)
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(mock_llm.URL, headers=headers, json=payload)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the chat API and return the assistant's text.

    messages is a list of {"role": ..., "content": ...} dicts.
    Retries on 429 only (at most 3 retries, waiting
    BASE_DELAY x 2**n seconds); raises LLMError without retrying on
    400, 401 and 404. Prints a note when finish_reason is "length".
    """
    for attempt in range(4):
        resp = _post(messages, temperature, max_tokens)
        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                print("Note: response truncated (finish_reason='length').")
            return choice["message"]["content"]
        if resp.status_code == 429 and attempt < 3:
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        raise LLMError(
            f"Chat API returned status {resp.status_code}: "
            f"{resp.text[:200]}")
    raise LLMError("Chat API kept returning 429 after 3 retries.")


def demonstrate_client():
    """Run the four brief task-1 demonstrations, each after
    mock_llm.reset(). Prints the observed results."""
    print("--- (a) 401 with no Authorization header; 404 on a wrong URL ---")
    mock_llm.reset()
    resp = mock_llm.post(mock_llm.URL, headers={}, json={
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}]})
    print(f"no Authorization header -> status {resp.status_code}")
    resp = mock_llm.post("https://example.invalid/chat/completions",
                         headers={"Authorization": "Bearer mock-key"},
                         json={"model": MODEL, "messages": [
                             {"role": "user", "content": "Hello"}]})
    print(f"wrong URL -> status {resp.status_code}")

    print("--- (b) max_tokens=3 returns finish_reason 'length' ---")
    mock_llm.reset()
    resp = mock_llm.post(
        mock_llm.URL,
        headers={"Authorization": "Bearer mock-key",
                 "Content-Type": "application/json"},
        json={"model": MODEL, "messages": [
            {"role": "user", "content": "Say something long about churn."}],
            "temperature": 0.0, "max_tokens": 3})
    print(f"finish_reason: {resp.json()['choices'][0]['finish_reason']!r}, "
          f"content: {resp.json()['choices'][0]['message']['content']!r}")

    print("--- (c) the model has no memory ---")
    mock_llm.reset()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    print(f"asking alone -> {alone!r}")
    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"with the earlier turn in the same messages list -> "
          f"{with_history!r}")

    print("--- (d) 30 calls, rate limits recovered ---")
    mock_llm.reset()
    before = mock_llm._state["calls"]
    recovered = 0
    for _ in range(30):
        start = mock_llm._state["calls"]
        call_llm([{"role": "user", "content": "Hello"}])
        # A 429 that the retry recovered from shows up as an extra
        # post for this one call_llm invocation.
        if mock_llm._state["calls"] - start > 1:
            recovered += mock_llm._state["calls"] - start - 1
    total = mock_llm._state["calls"] - before
    print(f"30 call_llm invocations used {total} calls to post in "
          f"total; {recovered} rate-limited responses were recovered "
          f"from by retry.")
