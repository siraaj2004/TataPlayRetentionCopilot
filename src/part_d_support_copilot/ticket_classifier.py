"""Prompt design and few-shot classification (brief task 2).

The classifier is built with ChatPromptTemplate.from_messages and
the pipe operator: prompt | _call_llm | StrOutputParser(), where
_call_llm is a plain Python function that receives the prompt value
(use .to_messages(); each message has .type — system, human or ai —
and .content), calls call_llm and returns the text.

Three system prompts are run over the 146 readable tickets of
tickets.csv (the four "..." tickets are dropped), with
mock_llm.reset() before each run:
  weak     — "TICKET CLASSIFIER. Classify the ticket."
  zero-shot — marker, role, task, exactly the four allowed labels,
              respond with only the label, do not create new labels.
  few-shot — the strong prompt plus the 13 examples from
              few_shot_examples.csv in the exact format the mock reads
              ("Ticket: <text>" newline "Label: <label>").
"""
from pathlib import Path

import mock_llm
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .llm_client import call_llm

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["billing", "signal", "plan_change", "cancellation"]

WEAK_SYSTEM = "TICKET CLASSIFIER. Classify the ticket."

STRONG_SYSTEM = """TICKET CLASSIFIER. You are a support-desk ticket classifier for Tata Play.
Classify the ticket into exactly one of these four labels: billing, signal, plan_change, cancellation.
Respond with only the label. Do not create any new labels and do not add any other words."""

ROLE_BY_TYPE = {"system": "system", "human": "user", "ai": "assistant"}


def _call_llm(prompt_value):
    """Plain function for the chain: prompt value -> call_llm -> text."""
    messages = [
        {"role": ROLE_BY_TYPE[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages)


def few_shot_system():
    """Strong system prompt plus the 13 few-shot examples in the
    exact format the mock reads."""
    examples = pd.read_csv(ROOT / "data" / "raw" / "few_shot_examples.csv")
    lines = [STRONG_SYSTEM, ""]
    for row in examples.itertuples(index=False):
        lines.append(f"Ticket: {row.text}")
        lines.append(f"Label: {row.label}")
    return "\n".join(lines)


def run_classification():
    """Run the three prompts over the 146 readable tickets.

    Returns (results_df, summary) where results_df has columns
    ticket_id, true_category, zero_shot, few_shot and summary maps
    each prompt name to {"valid": n, "correct": n, "recovered_429": n}.
    """
    tickets = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv")
    readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    assert len(readable) == 146, len(readable)

    prompts = {
        "weak": WEAK_SYSTEM,
        "zero_shot": STRONG_SYSTEM,
        "few_shot": few_shot_system(),
    }
    outputs = {}
    summary = {}
    for name, system in prompts.items():
        mock_llm.reset()
        before = mock_llm._state["calls"]
        prompt = ChatPromptTemplate.from_messages(
            [("system", system), ("human", "{ticket}")])
        chain = prompt | _call_llm | StrOutputParser()
        labels = []
        for ticket in readable["text"]:
            labels.append(chain.invoke({"ticket": ticket}).strip())
        total_posts = mock_llm._state["calls"] - before
        recovered = total_posts - len(readable)
        valid = sum(1 for lab in labels if lab in LABELS)
        correct = sum(
            1 for lab, true in zip(labels, readable["true_category"])
            if lab == true)
        outputs[name] = labels
        summary[name] = {
            "valid": valid,
            "correct": correct,
            "accuracy": round(correct / len(readable), 4),
            "recovered_429": recovered,
        }
        print(f"{name}: {valid} of {len(readable)} valid labels, "
              f"{correct} correct ({correct / len(readable):.2%}), "
              f"{recovered} rate-limited calls recovered.")

    results = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": outputs["zero_shot"],
        "few_shot": outputs["few_shot"],
    })
    wrong = results[results["few_shot"] != results["true_category"]]
    print(f"\nFew-shot still wrong on {len(wrong)} tickets:")
    print(wrong.to_string(index=False))
    return results, summary, wrong
