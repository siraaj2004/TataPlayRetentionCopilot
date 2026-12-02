"""The Retention Copilot (brief task 5).

build_brief(subscriber_id) runs one subscriber through the whole
Copilot for the 15 subscribers of outputs/retention_priority.csv:
  (i)   tenure_months and the number of failed recharges
        (n_failed_6m) are read from the SQLite database of Part A
        with SQL, and the subscriber's full feature row is built with
        the same feature-building function Part B uses (kept in the
        shared file src/part_b_churn_prediction/feature_engineering.py,
        imported by both); n_success_6m, n_failed_6m and recency_days
        are computed from recharges as of 2026-03-31, with SQL NULL
        sums treated as 0 as in Part B. Missing values read from
        SQLite can arrive as Python None; they are converted to NaN
        (df.replace({None: np.nan})) before calling the pipeline.
  (ii)  churn_probability is taken from the file (it came from the
        model saved in Part B) — and the subscriber is also re-scored
        with outputs/churn_model.joblib loaded here, asserting the
        two agree to 4 decimals — and risk_band is derived: High if
        the probability is at least 0.40, Medium if at least 0.20,
        otherwise Low.
  (iii) the segment name is read from outputs/segments.csv.
  (iv)  the top 3 policy chunks are retrieved with the query
        "retention offer for a {risk_band} risk subscriber with
        {tenure_months} months tenure and {n_failed} failed
        recharges".
  (v)   the model is called with a system message that starts with
        RETENTION BRIEF, tells it to reply with one JSON object only
        and to use only the policy context, and a user message of
        exactly the form FACTS: / lines / blank line /
        POLICY CONTEXT: / the three chunks.
  (vi)  the reply is validated with the Pydantic model
        RetentionBrief using the same parse-and-retry approach as
        task 3, plus consistency checks: the returned subscriber_id
        and risk_band must equal the ones sent and policy_source
        must be the name of a real policy file.
"""
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ..part_b_churn_prediction.feature_engineering import build_modelling_table
from .llm_client import call_llm
from .policy_assistant import format_context
from .policy_retrieval import build_collection, load_policy_chunks, retrieve
from .validation import RetentionBrief

ROOT = Path(__file__).resolve().parents[2]
POLICY_FILES = {
    p.name for p in (ROOT / "data" / "policies").glob("*.txt")
}
BRIEF_SYSTEM = ("RETENTION BRIEF. Reply with one JSON object only, "
                "using only the policy context below.")
ROLE_BY_TYPE = {"system": "system", "human": "user", "ai": "assistant"}

_collection = None


def _get_collection():
    """Build the policy collection once and reuse it for all briefs."""
    global _collection
    if _collection is None:
        _collection = build_collection(load_policy_chunks(size=400, overlap=60))
    return _collection


def _call_llm(prompt_value):
    """Plain function for the chain: prompt value -> call_llm -> text."""
    messages = [
        {"role": ROLE_BY_TYPE[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages)


def risk_band(probability):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber.

    Returns a dict with the facts and the validated brief
    (brief fields flattened at the top level).
    """
    # ---- (i) tenure / failed recharges from SQLite (SQL) ----
    conn = sqlite3.connect(ROOT / "data" / "tataplay.db")
    tenure_row = conn.execute(
        "SELECT tenure_months FROM subscribers WHERE subscriber_id = ?",
        (subscriber_id,)).fetchone()
    failed_row = conn.execute(
        "SELECT COUNT(*) FROM recharges WHERE subscriber_id = ? "
        "AND LOWER(status) = 'failed' "
        "AND DATE(recharge_date) >= DATE('2026-03-31', '-6 months') "
        "AND DATE(recharge_date) <= DATE('2026-03-31')",
        (subscriber_id,)).fetchone()
    conn.close()
    tenure_months = int(tenure_row[0])
    n_failed_sql = int(failed_row[0])

    # Full feature row with Part B's shared feature builder.
    subs = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv")
    rech = pd.read_csv(ROOT / "data" / "clean" / "recharges.csv")
    X, _, ids = build_modelling_table(subs, rech)
    row = X[ids == subscriber_id]
    assert len(row) == 1, subscriber_id
    row = row.replace({None: np.nan})
    assert int(row["n_failed_6m"].iloc[0]) == n_failed_sql
    assert int(row["tenure_months"].iloc[0]) == tenure_months

    # ---- (ii) probability from the file + re-score, risk band ----
    priority = pd.read_csv(ROOT / "outputs" / "retention_priority.csv")
    filed_prob = float(priority.loc[
        priority["subscriber_id"] == subscriber_id,
        "churn_probability"].iloc[0])
    model = joblib.load(ROOT / "outputs" / "churn_model.joblib")
    rescored = float(model.predict_proba(row)[0, 1])
    assert round(filed_prob, 4) == round(rescored, 4), (
        subscriber_id, filed_prob, rescored)
    band = risk_band(filed_prob)

    # ---- (iii) segment name ----
    segments = pd.read_csv(ROOT / "outputs" / "segments.csv")
    segment = str(segments.loc[
        segments["subscriber_id"] == subscriber_id,
        "segment_name"].iloc[0])

    # ---- (iv) retrieve retention-offer chunks ----
    query = (f"retention offer for a {band} risk subscriber with "
             f"{tenure_months} months tenure and {n_failed_sql} "
             f"failed recharges")
    chunks = retrieve(_get_collection(), query, k=3)

    # ---- (v)+(vi) call, validate, retry, consistency-check ----
    facts_lines = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed_sql}\n"
        f"segment: {segment}")
    user_text = (f"FACTS:\n{facts_lines}\n\nPOLICY CONTEXT:\n"
                 f"{format_context(chunks)}")
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    history = []
    brief = None
    attempts = 0
    while attempts < 3:
        attempts += 1
        prompt = ChatPromptTemplate.from_messages(
            [("system", BRIEF_SYSTEM), ("human", "{user_text}")] + history)
        chain = prompt | _call_llm | parser
        try:
            candidate = chain.invoke({"user_text": user_text})
        except OutputParserException as exc:
            raw = getattr(exc, "llm_output", None) or ""
            if attempts >= 3:
                raise RuntimeError(
                    f"brief for {subscriber_id} failed to parse after "
                    f"3 attempts: {exc}") from exc
            # Same parse-and-retry pattern as task 3, then re-send
            # the FACTS user message last: the mock's RETENTION BRIEF
            # behaviour reads the last user message for the facts.
            history += [
                ("ai", raw),
                ("human", f"VALIDATION ERROR: {exc}"),
                ("human", user_text),
            ]
            continue
        if (candidate.subscriber_id != subscriber_id
                or candidate.risk_band != band
                or candidate.policy_source not in POLICY_FILES):
            if attempts >= 3:
                raise RuntimeError(
                    f"brief for {subscriber_id} failed its consistency "
                    f"checks: {candidate}")
            history += [
                ("ai", candidate.model_dump_json()),
                ("human", "VALIDATION ERROR: the brief does not match "
                          "the facts sent (subscriber_id / risk_band / "
                          "policy_source)."),
                ("human", user_text),
            ]
            continue
        brief = candidate
        break
    assert brief is not None
    return {
        "subscriber_id": subscriber_id,
        "churn_probability": round(filed_prob, 4),
        "risk_band": band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed_sql,
        "segment": segment,
        "recommended_action": brief.recommended_action,
        "policy_source": brief.policy_source,
        "attempts": attempts,
    }


def run_briefs():
    """Build briefs for the 15 subscribers of
    outputs/retention_priority.csv. Returns the list of brief dicts."""
    import mock_llm

    mock_llm.reset()
    priority = pd.read_csv(ROOT / "outputs" / "retention_priority.csv")
    briefs = [build_brief(sid) for sid in priority["subscriber_id"]]
    by_band = pd.Series([b["risk_band"] for b in briefs]).value_counts().to_dict()
    by_action = pd.Series(
        [b["recommended_action"] for b in briefs]).value_counts().to_dict()
    print(f"briefs valid and consistent: {len(briefs)} of {len(priority)}")
    print(f"per risk_band: {by_band}")
    print("per recommended action:")
    for action, count in by_action.items():
        print(f"  {count} x {action}")
    return briefs
