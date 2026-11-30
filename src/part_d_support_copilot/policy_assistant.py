"""Retrieval-augmented policy assistant — evaluation, calibration
and grounded answers (brief task 4c–4e).

answer(question): if the best similarity is below the rejection
threshold, return exactly "I don't have enough information to answer
that." without calling the model; otherwise send two messages — a
system message that starts with POLICY ASSISTANT and tells the model
to answer using only the context below and to say it does not have
enough information otherwise, and a user message of exactly the form
CONTEXT: newline, the three chunks each preceded by [<file name>] on
its own line and separated by blank lines, newline QUESTION: newline,
the question — and return the answer and the sources.

The ungrounded comparison uses the system message
"POLICY ASSISTANT. Answer the question." with no threshold and no
context.
"""
import re
from pathlib import Path

import mock_llm
import pandas as pd

from .llm_client import FALLBACK_ANSWER, call_llm
from .policy_retrieval import build_collection, load_policy_chunks, retrieve

ROOT = Path(__file__).resolve().parents[2]
REJECTION_THRESHOLD = 0.32

GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer the question using only "
                   "the context below. If the context does not have "
                   "enough information, say you do not have enough "
                   "information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def keyword_baseline(question, policy_texts):
    """Lower-case words minus mock_llm.STOP, counted per policy file;
    the file with the most shared words wins, ties to the
    alphabetically first file."""
    words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file, best_count = None, -1
    for name in sorted(policy_texts):
        file_words = set(re.findall(r"[a-z]+", policy_texts[name].lower()))
        count = len(words & file_words)
        if count > best_count:
            best_file, best_count = name, count
    return best_file


def evaluate_retrieval(collection):
    """Evaluate retrieval on the 16 questions of policy_eval.csv.

    Returns (eval_df, summary): eval_df has one row per question with
    the top-1 source and similarity and the top-3 hit flag; summary
    has the top-3 / top-1 file accuracies on the 12 answerable
    questions, the top-1 similarity ranges, and the keyword-baseline
    top-1 accuracy.
    """
    eval_rows = pd.read_csv(
        ROOT / "data" / "raw" / "policy_eval.csv", keep_default_na=False)
    policy_texts = {
        p.name: p.read_text()
        for p in sorted((ROOT / "data" / "policies").glob("*.txt"))
    }
    rows = []
    for q in eval_rows.itertuples(index=False):
        hits = retrieve(collection, q.question, k=3)
        top1 = hits[0]
        rows.append({
            "question": q.question,
            "expected_file": q.expected_file,
            "expected_fact": q.expected_fact,
            "top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "top3_sources": [h["source"] for h in hits],
            "hit_at_3": bool(q.expected_file) and q.expected_file in
                         [h["source"] for h in hits],
            "top1_correct": bool(q.expected_file) and
                            top1["source"] == q.expected_file,
            "keyword_top1": keyword_baseline(q.question, policy_texts),
        })
    df = pd.DataFrame(rows)
    answerable = df[df["expected_file"] != ""]
    unanswerable = df[df["expected_file"] == ""]
    summary = {
        "top3_hits": int(answerable["hit_at_3"].sum()),
        "top1_correct": int(answerable["top1_correct"].sum()),
        "n_answerable": len(answerable),
        "answerable_top1_min": float(answerable["top1_similarity"].min()),
        "answerable_top1_max": float(answerable["top1_similarity"].max()),
        "answerable_top1_mean": round(
            float(answerable["top1_similarity"].mean()), 3),
        "unanswerable_top1": [
            round(float(s), 3) for s in unanswerable["top1_similarity"]],
        "keyword_top1_correct": int(sum(
            1 for r in answerable.itertuples(index=False)
            if r.keyword_top1 == r.expected_file)),
    }
    return df, summary


def format_context(chunks):
    """The three chunks, each preceded by [<file name>] on its own
    line and separated by blank lines."""
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)


def answer(collection, question, threshold=REJECTION_THRESHOLD,
           grounded=True):
    """Answer one question. Returns (answer_text, sources, top1_sim).

    Grounded: below the threshold, the exact fallback sentence with
    no model call; otherwise the grounded prompt over the top-3
    chunks. Ungrounded: the ungrounded prompt, no threshold, no
    context.
    """
    if not grounded:
        text = call_llm([
            {"role": "system", "content": UNGROUNDED_SYSTEM},
            {"role": "user", "content": question},
        ])
        return text, [], None
    hits = retrieve(collection, question, k=3)
    top1_sim = hits[0]["similarity"]
    sources = [h["source"] for h in hits]
    if top1_sim < threshold:
        return FALLBACK_ANSWER, sources, top1_sim
    user = (f"CONTEXT:\n{format_context(hits)}\n"
            f"QUESTION:\n{question}")
    text = call_llm([
        {"role": "system", "content": GROUNDED_SYSTEM},
        {"role": "user", "content": user},
    ])
    return text, sources, top1_sim


def run_rag_evaluation():
    """Run the full task-4 evaluation: retrieval on 400/60 chunks,
    grounded vs ungrounded answers for all 16 questions, and the
    200/30 chunk-size comparison. Returns (rag_df, summary)."""
    chunks = load_policy_chunks(size=400, overlap=60)
    collection = build_collection(chunks)
    eval_df, summary = evaluate_retrieval(collection)
    print(f"chunks (400/60): {len(chunks)}")
    print(f"retrieval: top-3 file hits {summary['top3_hits']} of "
          f"{summary['n_answerable']}; top-1 file "
          f"{summary['top1_correct']} of {summary['n_answerable']}")
    print(f"answerable top-1 similarity "
          f"{summary['answerable_top1_min']:.3f} to "
          f"{summary['answerable_top1_max']:.3f} "
          f"(mean {summary['answerable_top1_mean']}); unanswerable "
          f"{summary['unanswerable_top1']}")
    print(f"keyword baseline top-1 correct: "
          f"{summary['keyword_top1_correct']} of {summary['n_answerable']}")

    mock_llm.reset()
    grounded_answers, ungrounded_answers = [], []
    for q in eval_df.itertuples(index=False):
        grounded, _, _ = answer(collection, q.question, grounded=True)
        grounded_answers.append(grounded)
        ungrounded, _, _ = answer(collection, q.question, grounded=False)
        ungrounded_answers.append(ungrounded)
    eval_df["grounded_answer"] = grounded_answers
    eval_df["ungrounded_answer"] = ungrounded_answers
    grounded_ok = sum(
        1 for r in eval_df.itertuples(index=False)
        if r.expected_file and r.expected_fact in r.grounded_answer)
    fallback_ok = sum(
        1 for r in eval_df.itertuples(index=False)
        if not r.expected_file and r.grounded_answer == FALLBACK_ANSWER)
    print(f"grounded answers containing the expected fact: {grounded_ok} "
          f"of {summary['n_answerable']}; unanswerable fallbacks: "
          f"{fallback_ok} of 4")

    # ---- chunk-size comparison: rebuild with size=200, overlap=30
    small_chunks = load_policy_chunks(size=200, overlap=30)
    small_collection = build_collection(small_chunks, name="policies_200_30")
    mock_llm.reset()
    facts_in_top3, grounded_ok_small = 0, 0
    for q in eval_df.itertuples(index=False):
        if not q.expected_file:
            continue
        hits = retrieve(small_collection, q.question, k=3)
        if any(q.expected_fact in h["text"] for h in hits):
            facts_in_top3 += 1
        ans, _, _ = answer(small_collection, q.question, grounded=True)
        if q.expected_fact in ans:
            grounded_ok_small += 1
    summary["small_chunks"] = len(small_chunks)
    summary["small_facts_in_top3"] = facts_in_top3
    summary["small_grounded_ok"] = grounded_ok_small
    summary["grounded_ok"] = grounded_ok
    summary["fallback_ok"] = fallback_ok
    # Overall accuracy (added 2026-11-30, second audit): grounded
    # answers on the 12 answerable questions plus correct fallbacks
    # on the 4 unanswerable ones, out of all 16 questions. It was
    # previously only implied by the two separate counts.
    summary["overall_accuracy"] = round(
        (grounded_ok + fallback_ok) / len(eval_df), 4)
    summary["n_questions"] = int(len(eval_df))
    print(f"overall RAG accuracy: {grounded_ok + fallback_ok} of "
          f"{len(eval_df)} = {summary['overall_accuracy']:.2%}")
    print(f"chunks (200/30): {len(small_chunks)}; expected fact in "
          f"top-3 chunks: {facts_in_top3} of 12; grounded answers "
          f"containing it: {grounded_ok_small} of 12")
    rag_df = eval_df[[
        "question", "expected_file", "top1_source", "top1_similarity",
        "hit_at_3", "grounded_answer", "ungrounded_answer",
    ]]
    return rag_df, summary
