"""Validated structured extraction with retry and graceful failure
(brief task 3).

Chain: PydanticOutputParser(pydantic_object=TicketRecord); a system
message that starts with TICKET EXTRACTOR and embeds
parser.get_format_instructions(); a human message that is exactly the
ticket text and nothing else (no prefix such as "Ticket:" and no
suffix — the mock's exact counts depend on the exact text); then the
call_llm function, then the parser. Note: the instructions are
embedded in a concrete SystemMessage rather than through the
prompt's partial method, because the JSON schema's braces (for
example {'subscriber_id': ...}) are re-parsed as prompt variables
by ChatPromptTemplate in langchain-core 1.8.4 and break the chain;
the resulting system message is identical.

All 150 tickets of tickets.csv are processed in file order after
mock_llm.reset(). When parsing fails, retry up to 2 times, each time
appending the model's bad reply as an assistant message and a user
message that starts with "VALIDATION ERROR:" followed by the error
text. A ticket that still fails after the retries is recorded with
status manual_review and the run carries on.

Output: outputs/ticket_extractions.jsonl — one line per ticket:
ticket_id, status, attempts, and the record via model_dump_json()
or null.
"""
import json
import re
from pathlib import Path

import mock_llm
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .llm_client import call_llm
from .validation import TicketRecord

ROOT = Path(__file__).resolve().parents[2]
ROLE_BY_TYPE = {"system": "system", "human": "user", "ai": "assistant"}


def _call_llm(prompt_value):
    """Plain function for the chain: prompt value -> call_llm -> text."""
    messages = [
        {"role": ROLE_BY_TYPE[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages)


def extract_one(ticket_text):
    """Extract one ticket with parse-and-retry.

    Returns (record_or_None, status, attempts, first_failure_kind).
    first_failure_kind is None, "not_valid_json" or "schema_error".
    """
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    system = ("TICKET EXTRACTOR. Extract the ticket fields as a JSON "
              "object.\n" + parser.get_format_instructions())
    # The system message is passed as a concrete SystemMessage (not a
    # template string): the format instructions contain JSON braces
    # such as {'subscriber_id': ...}, which a template would
    # misread as prompt variables.
    base_messages = [
        SystemMessage(content=system),
        ("human", "{ticket}"),
    ]
    history = []  # extra BaseMessage objects appended on retries
    attempts = 0
    first_failure = None
    bad_reply = None
    while attempts < 3:
        attempts += 1
        prompt = ChatPromptTemplate.from_messages(base_messages + history)
        chain = prompt | _call_llm | parser
        try:
            record = chain.invoke({"ticket": ticket_text})
            return record, "valid", attempts, first_failure
        except OutputParserException as exc:
            raw = getattr(exc, "llm_output", None) or ""
            bad_reply = raw
            err_text = str(exc)
            if first_failure is None:
                # The mock's two first-attempt failure kinds: a reply
                # that is not valid JSON (chatty prose / unreadable
                # ticket) versus valid JSON that breaks the schema.
                try:
                    json.loads(raw)
                    first_failure = "schema_error"
                except (ValueError, TypeError):
                    first_failure = "not_valid_json"
            if attempts >= 3:
                break
            history += [
                AIMessage(content=raw),
                HumanMessage(content=f"VALIDATION ERROR: {err_text}"),
            ]
    return None, "manual_review", attempts, first_failure


def evaluate_extraction_ground_truth(rows, tickets, valid_subscriber_ids):
    """Score extracted records against the tickets' ground truth.

    Reporting / evaluation only — it never changes an extraction.
    tickets.csv carries the ground truth for every ticket:
    true_category and the subscriber_id column. For each valid
    extraction it checks:
      * extracted category == true_category
      * extracted subscriber_id == the ID stated in the ticket text
        (regex TP#####), or None when the text states no ID
      * extracted subscriber_id exists in the subscriber table
        (or is None when the text carries no ID)
    tickets.subscriber_id is recorded in the frame as
    true_subscriber_id for reference, but it is NOT the correctness
    standard: the model cannot see that column, and judging against
    it scored the 75 correctly-None extractions as wrong (71/146).
    subscriber_id_correct therefore equals id_matches_text.
    Returns (eval_df, summary_dict).
    """
    by_id = tickets.set_index("ticket_id")
    eval_rows = []
    for row in rows:
        ticket = by_id.loc[row["ticket_id"]]
        record = json.loads(row["record"]) if row["record"] else None
        id_in_text_match = re.search(r"TP\d{5}", str(ticket["text"]))
        id_in_text = id_in_text_match.group(0) if id_in_text_match else None
        if record is None:
            eval_rows.append({
                "ticket_id": row["ticket_id"], "status": row["status"],
                "true_category": ticket["true_category"],
                "extracted_category": None, "category_correct": None,
                "true_subscriber_id": ticket["subscriber_id"],
                "extracted_subscriber_id": None,
                "subscriber_id_correct": None,
                "subscriber_id_exists_in_subscribers": None,
                "id_in_text": id_in_text, "id_matches_text": None,
            })
            continue
        extracted_id = record.get("subscriber_id")
        # Fixed 2026-11-30 (third audit): subscriber_id_correct is
        # judged against the ID stated in the ticket text, not
        # against tickets.subscriber_id (which the model cannot see
        # when the text states no ID — that comparison scored the 75
        # correctly-None extractions as wrong and made the column
        # read as 71/146 = 48.6%). subscriber_id_correct therefore
        # equals id_matches_text.
        id_matches = bool(
            extracted_id == id_in_text if id_in_text else extracted_id is None)
        eval_rows.append({
            "ticket_id": row["ticket_id"], "status": row["status"],
            "true_category": ticket["true_category"],
            "extracted_category": record.get("category"),
            "category_correct": bool(record.get("category") == ticket["true_category"]),
            "true_subscriber_id": ticket["subscriber_id"],
            "extracted_subscriber_id": extracted_id,
            "subscriber_id_correct": id_matches,
            "subscriber_id_exists_in_subscribers": bool(
                extracted_id is None or extracted_id in valid_subscriber_ids),
            "id_in_text": id_in_text,
            "id_matches_text": id_matches,
        })
    eval_df = pd.DataFrame(eval_rows)
    valid = eval_df[eval_df["status"] == "valid"]
    # NOTE: do NOT use (~series).sum() here — the column is object
    # dtype (None in manual_review rows), so ~True is -2 in Python.
    # Compare with == False instead.
    # subscriber_id: only 71 ticket texts actually state an ID.
    # The headline subscriber_id_correct already judges against the
    # ID stated in the text (see above); the breakdown below keeps
    # the two cases separate for the report.
    present = valid[valid["id_in_text"].notna()]
    absent = valid[valid["id_in_text"].isna()]
    summary = {
        "n_valid": int(len(valid)),
        "category_correct": int(valid["category_correct"].sum()),
        "category_accuracy_valid": round(float(valid["category_correct"].mean()), 4)
        if len(valid) else None,
        "subscriber_id_correct": int(valid["subscriber_id_correct"].sum()),
        "subscriber_id_accuracy_valid": round(
            float(valid["subscriber_id_correct"].mean()), 4) if len(valid) else None,
        "subscriber_id_correct_when_id_in_text": int(
            present["subscriber_id_correct"].sum()),
        "n_id_in_text": int(len(present)),
        "subscriber_id_correctly_none_when_no_id_in_text": int(
            absent["extracted_subscriber_id"].isna().sum()),
        "n_no_id_in_text": int(len(absent)),
        "subscriber_id_exists_failures": int(
            (valid["subscriber_id_exists_in_subscribers"] == False).sum()),
        "id_matches_text_failures": int(
            (valid["id_matches_text"] == False).sum()),
    }
    return eval_df, summary


def run_extraction():
    """Process all 150 tickets in file order. Returns (rows, summary)
    where rows are the dicts written to ticket_extractions.jsonl."""
    tickets = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv")
    assert len(tickets) == 150, len(tickets)
    mock_llm.reset()
    before = mock_llm._state["calls"]
    rows = []
    first_failures = {"not_valid_json": 0, "schema_error": 0}
    for ticket in tickets.itertuples(index=False):
        record, status, attempts, first_failure = extract_one(ticket.text)
        if first_failure:
            first_failures[first_failure] += 1
        rows.append({
            "ticket_id": ticket.ticket_id,
            "status": status,
            "attempts": attempts,
            "record": record.model_dump_json() if record else None,
        })
    total_posts = mock_llm._state["calls"] - before
    attempts_total = sum(r["attempts"] for r in rows)
    recovered = total_posts - attempts_total
    summary = {
        "valid_first_attempt": sum(
            1 for r in rows if r["status"] == "valid" and r["attempts"] == 1),
        "valid_after_retry": sum(
            1 for r in rows if r["status"] == "valid" and r["attempts"] > 1),
        "manual_review": sum(1 for r in rows if r["status"] == "manual_review"),
        "first_attempt_failures": sum(first_failures.values()),
        "first_failure_kinds": first_failures,
        "recovered_429": recovered,
        "wants_refund_true": sum(
            1 for r in rows
            if r["record"] and json.loads(r["record"])["wants_refund"]),
        "null_subscriber_id": sum(
            1 for r in rows
            if r["record"] and json.loads(r["record"])["subscriber_id"] is None),
    }
    print(f"valid on first attempt: {summary['valid_first_attempt']}; "
          f"valid after retry: {summary['valid_after_retry']}; "
          f"manual_review: {summary['manual_review']}")
    print(f"first-attempt failures: {summary['first_attempt_failures']} "
          f"({first_failures})")
    print(f"rate-limited responses recovered: {recovered}")
    print(f"wants_refund true: {summary['wants_refund_true']}; "
          f"null subscriber_id: {summary['null_subscriber_id']}")
    # Ground-truth evaluation (added 2026-11-30, reporting only):
    # extracted category vs tickets.true_category, extracted
    # subscriber_id vs tickets.subscriber_id, existence in the
    # subscriber table, and match to the ID stated in the ticket text.
    clean_subs = ROOT / "data" / "clean" / "subscribers.csv"
    if clean_subs.exists():
        valid_ids = set(pd.read_csv(clean_subs)["subscriber_id"])
    else:  # Part A has not been run in this checkout
        valid_ids = set(pd.read_csv(
            ROOT / "data" / "raw" / "subscribers.csv"
        )["subscriber_id"].drop_duplicates())
    eval_df, gt_summary = evaluate_extraction_ground_truth(
        rows, tickets, valid_ids)
    eval_df.to_csv(ROOT / "outputs" / "extraction_ground_truth.csv",
                   index=False)
    summary["ground_truth"] = gt_summary
    print(f"ground truth (valid only, n={gt_summary['n_valid']}): "
          f"category {gt_summary['category_correct']} correct "
          f"({gt_summary['category_accuracy_valid']:.2%}); "
          f"subscriber_id {gt_summary['subscriber_id_correct']} correct "
          f"vs the ID stated in the ticket text "
          f"({gt_summary['subscriber_id_accuracy_valid']:.2%}) — "
          f"{gt_summary['subscriber_id_correct_when_id_in_text']}/"
          f"{gt_summary['n_id_in_text']} when the text states an ID, "
          f"{gt_summary['subscriber_id_correctly_none_when_no_id_in_text']}/"
          f"{gt_summary['n_no_id_in_text']} correctly None when it does not; "
          f"ID-existence failures: {gt_summary['subscriber_id_exists_failures']}; "
          f"ID-vs-text failures: {gt_summary['id_matches_text_failures']}")
    print("wrote outputs/extraction_ground_truth.csv")
    return rows, summary
