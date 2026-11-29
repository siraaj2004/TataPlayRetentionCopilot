"""Pydantic models for Part D validation (brief tasks 3 and 5).

TicketRecord is the structured extraction of one support ticket.
RetentionBrief is the validated retention brief for one subscriber.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class TicketRecord(BaseModel):
    """One extracted ticket record.

    subscriber_id is None when the ticket text carries no subscriber
    ID; category is one of the four ticket intents (or "other");
    urgency is an integer from 1 to 5; wants_refund says whether the
    subscriber asks for money back.
    """

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


class RetentionBrief(BaseModel):
    """One validated retention brief.

    risk_band is High / Medium / Low; recommended_action is the
    single action the brief recommends; policy_source is the policy
    file the action is grounded in.
    """

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def demonstrate_pydantic():
    """Show what Pydantic does with three hand-made inputs.

    Prints: a string "3" for urgency is converted to the integer 3;
    urgency=9 raises ValidationError; category="refund" raises
    ValidationError — with the field and error type each reported.
    """
    from pydantic import ValidationError

    print("--- Pydantic demonstration ---")
    ok = TicketRecord(
        subscriber_id="TP00001", category="billing", urgency="3",
        wants_refund=True)
    print(f'urgency="3" -> {ok.urgency!r} (type {type(ok.urgency).__name__})')
    for bad in [
        {"subscriber_id": "TP00001", "category": "billing", "urgency": 9,
         "wants_refund": False},
        {"subscriber_id": "TP00001", "category": "refund", "urgency": 3,
         "wants_refund": False},
    ]:
        try:
            TicketRecord(**bad)
        except ValidationError as exc:
            for err in exc.errors():
                print(f"input {bad} -> ValidationError: field "
                      f"{'.'.join(str(p) for p in err['loc'])} "
                      f"({err['type']})")
