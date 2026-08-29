"""
models.py
---------
Pydantic schema for the audit trail plus small helpers to persist/read
audit entries to `audit_log.json`.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

AUDIT_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_log.json")

# All actions the agent is allowed to propose. Kept here so both graph.py
# (agent reasoning / policy) and app.py (the "Edit" dropdown) share one
# source of truth.
#   - send_email:            low/moderate churn probability -> nudge, no
#                             financial exposure.
#   - increase_credit_limit: high churn probability -> retention lever with
#                             real financial exposure.
ALL_ACTIONS = [
    "send_email",
    "increase_credit_limit",
]

# Actions that are always routed to a human, no matter how confident the
# agent is (Policy Override / hard rule). A high confidence_score does NOT
# let the agent bypass this - route_action (graph.py) checks this set
# before it ever looks at confidence.
HIGH_RISK_ACTIONS = {
    "increase_credit_limit",
}

# Below this confidence, even a "safe" action is escalated to a human
# (Escalate/Suggest) instead of being auto-executed.
CONFIDENCE_THRESHOLD = 0.85

# churn_probability at/above this is considered "high risk" by the agent's
# reasoning step (evaluate_customer) when deciding between send_email and
# increase_credit_limit.
CHURN_PROBABILITY_THRESHOLD = 0.55


class AuditEntry(BaseModel):
    """One row of the audit trail: what the agent proposed and who decided
    what actually happened."""

    timestamp: datetime = Field(default_factory=datetime.utcnow)
    agent_id: str = "churn_risk_agent_v1"
    customer_id: str
    action: str                       # final action that was actually taken
    proposed_action: str              # what the agent originally proposed
    confidence: float
    reasoning: str
    route: str                        # "auto_execute" | "human_review"
    reviewer_id: Optional[str] = None       # None when auto-executed
    decision: str                     # "auto_approved" | "approve" | "reject" | "edit"

    def to_json_dict(self) -> dict:
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        return data


def append_audit_entry(entry: AuditEntry) -> None:
    """Append one AuditEntry to audit_log.json (creates the file if needed).

    Called from every terminal node in graph.py (execute_low_risk_action,
    execute_high_risk_action) so every decision - agent auto-approval or
    a human's approve/reject/edit - is traceable, no exceptions.

    This local JSON file is a lab-scale stand-in for a real audit store.
    In production this would be an append-only table (e.g. PostgreSQL,
    insert-only, no UPDATE/DELETE grants for the app role) so the trail
    itself can't be tampered with after the fact.
    """
    entries = read_audit_log()
    entries.append(entry.to_json_dict())
    with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)


def read_audit_log() -> List[dict]:
    """Return the full audit trail as a list of dicts (newest last)."""
    if not os.path.exists(AUDIT_LOG_PATH):
        return []
    try:
        with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
            return json.loads(content) if content else []
    except (json.JSONDecodeError, OSError):
        return []
