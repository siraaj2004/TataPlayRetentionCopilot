"""Part D — Support Copilot: Prompts, Validation, Retrieval,
Retention Briefs.

Reads data/raw/tickets.csv, few_shot_examples.csv and policy_eval.csv,
data/policies/*.txt (Part A data), outputs/churn_model.joblib and
outputs/test_scores.csv (Part B), and outputs/segments.csv plus
outputs/retention_priority.csv (Part C).

Run from the repository root:
    python -m src.part_d_support_copilot
    python run_project.py --part d

Outputs:
  outputs/ticket_classification.csv  ticket_id, true_category,
                                     zero_shot, few_shot (146 rows)
  outputs/ticket_extractions.jsonl   one line per ticket (150):
                                     ticket_id, status, attempts, record
  outputs/extraction_ground_truth.csv  ground-truth evaluation of the
                                     extractions (150): extracted category
                                     vs true_category, extracted
                                     subscriber_id vs the ID stated in
                                     the ticket text (regex TP#####),
                                     existence in the subscriber table,
                                     match to the ID in the ticket text
  outputs/rag_eval.csv               question, expected_file,
                                     top1_source, top1_similarity,
                                     hit_at_3, grounded_answer,
                                     ungrounded_answer (16 rows)
  outputs/rag_summary.csv            one row per RAG measure
                                     (top-3/top-1 hits, grounded and
                                     fallback counts, overall accuracy)
  outputs/retention_briefs.jsonl     one line per priority subscriber
                                     (15): facts + validated brief

Every language-model call goes through the supplied offline
mock_llm.py; no API key, account, network or money is needed. The
embedding function is Chroma's built-in ONNXMiniLM_L6_V2 (the same
all-MiniLM-L6-v2 model, no PyTorch) — see README Part D.
"""
import json
from pathlib import Path

import pandas as pd

from .llm_client import demonstrate_client
from .policy_assistant import run_rag_evaluation
from .retention_brief import run_briefs
from .ticket_classifier import run_classification
from .ticket_extractor import run_extraction
from .validation import demonstrate_pydantic

ROOT = Path(__file__).resolve().parents[2]


def run_part_d():
    """Run the whole of Part D, in order: client demo, classifier,
    extractor, retrieval + policy assistant, retention briefs."""
    out = ROOT / "outputs"

    print("########## D.1 Client demonstrations ##########")
    demonstrate_client()
    demonstrate_pydantic()

    print("\n########## D.2 Ticket classification ##########")
    classification, _, _ = run_classification()
    classification.to_csv(out / "ticket_classification.csv", index=False)

    print("\n########## D.3 Ticket extraction ##########")
    extractions, _ = run_extraction()
    with open(out / "ticket_extractions.jsonl", "w") as f:
        for row in extractions:
            f.write(json.dumps(row) + "\n")

    print("\n########## D.4 Retrieval + policy assistant ##########")
    rag_df, rag_summary = run_rag_evaluation()
    rag_df.to_csv(out / "rag_eval.csv", index=False)
    # Explicit RAG summary (added 2026-11-30, second audit): the
    # overall accuracy was previously only implied by the separate
    # grounded/fallback counts. Writing it changes no number.
    pd.DataFrame([
        {"measure": "n_questions", "value": rag_summary["n_questions"]},
        {"measure": "n_answerable", "value": rag_summary["n_answerable"]},
        {"measure": "top3_hits", "value": rag_summary["top3_hits"]},
        {"measure": "top1_correct", "value": rag_summary["top1_correct"]},
        {"measure": "keyword_top1_correct",
         "value": rag_summary["keyword_top1_correct"]},
        {"measure": "grounded_ok", "value": rag_summary["grounded_ok"]},
        {"measure": "fallback_ok", "value": rag_summary["fallback_ok"]},
        {"measure": "overall_accuracy",
         "value": rag_summary["overall_accuracy"]},
    ]).to_csv(out / "rag_summary.csv", index=False)
    print(f"wrote {out / 'rag_summary.csv'} "
          f"(overall accuracy {rag_summary['overall_accuracy']:.2%})")

    print("\n########## D.5 Retention briefs ##########")
    briefs = run_briefs()
    with open(out / "retention_briefs.jsonl", "w") as f:
        for brief in briefs:
            f.write(json.dumps(brief) + "\n")
    print(f"\nWrote {out / 'ticket_classification.csv'} "
          f"({len(classification)} rows), "
          f"{out / 'ticket_extractions.jsonl'} ({len(extractions)} lines), "
          f"{out / 'extraction_ground_truth.csv'}, "
          f"{out / 'rag_eval.csv'} ({len(rag_df)} rows) and "
          f"{out / 'retention_briefs.jsonl'} ({len(briefs)} lines).")


__all__ = ["run_part_d"]
