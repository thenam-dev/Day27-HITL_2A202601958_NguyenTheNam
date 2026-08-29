"""
graph.py
--------
LangGraph workflow for churn-risk evaluation with a Human-in-the-Loop
approval step.

Flow (see README.md for the diagram):

    START -> evaluate_customer -> [route_action] -> execute_low_risk_action -> END
                                                   -> execute_high_risk_action -> END

`execute_high_risk_action` is registered in `interrupt_before`, so the
compiled graph pauses right before that node runs whenever the router sends
it there. app.py (Streamlit) reads the paused state, lets a human
Approve / Reject / Edit, writes that decision back into the state, and
resumes the graph so `execute_high_risk_action` can run with the human's
final call already attached.
"""

from __future__ import annotations

import random
from typing import Literal, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from models import (
    ALL_ACTIONS,
    CHURN_PROBABILITY_THRESHOLD,
    CONFIDENCE_THRESHOLD,
    HIGH_RISK_ACTIONS,
    AuditEntry,
    append_audit_entry,
)


# ---------------------------------------------------------------------------
# Persistent state
# ---------------------------------------------------------------------------
class HumanDecision(TypedDict, total=False):
    decision: str            # "approve" | "reject" | "edit"
    reviewer_id: str
    edited_action: Optional[str]
    note: Optional[str]


class GraphState(TypedDict, total=False):
    customer_id: str
    customer_data: dict                # raw features used to reason about the customer
    estimated_toi: float                 # Total Operating Income the agent attributes to this customer
    churn_probability: float             # 0..1, the agent's estimate
    proposed_action: str                # what the agent wants to do
    confidence_score: float             # 0..1
    reasoning: str                       # agent's explanation
    route: str                            # "low_risk" | "high_risk"
    route_reason: str                     # which of the 3 routing rules fired, and why
    human_decision: Optional[HumanDecision]
    final_action: Optional[str]
    executed: bool


# ---------------------------------------------------------------------------
# Node 1: Agent reasoning
# ---------------------------------------------------------------------------
def evaluate_customer(state: GraphState) -> dict:
    """Agent reasoning step: assess the customer's Total Operating Income
    (TOI) and churn probability, then propose an action.

    This is a deterministic, rule-based stand-in for an LLM call
    (`langchain` + a chat model could replace the scoring below without
    changing the rest of the graph, or generate the same output from a
    prompt) so the lab runs end-to-end with no API key required, while
    still exercising the exact shape a real agent reasoning step would
    produce: proposed_action + confidence_score + reasoning.

    Action vocabulary is intentionally small:
      - send_email             -> low/moderate churn probability.
      - increase_credit_limit  -> high churn probability (a real financial
                                   lever, gated by TOI and, in the next
                                   step, by a hard policy rule regardless
                                   of how confident the agent is).
    """
    data = state["customer_data"]

    # Total Operating Income: revenue this customer generates for the bank
    # (e.g. interest + fees, $/month). Taken as given from the core banking
    # system - not something the agent infers from behavior.
    toi = float(data.get("toi", 0.0))

    tenure_months = data.get("tenure_months", 12)
    monthly_transactions = data.get("monthly_transactions", 10)
    complaints_90d = data.get("complaints_90d", 0)
    days_since_last_login = data.get("days_since_last_login", 0)
    competitor_offer_contact = data.get("competitor_offer_contact", False)
    payment_failed_recently = data.get("payment_failed_recently", False)

    # --- churn probability (0..1), weighted heuristic ---------------------
    probability = 0.0
    signals = []

    if tenure_months < 6:
        probability += 0.15
        signals.append(f"low tenure ({tenure_months} months)")
    elif tenure_months < 12:
        probability += 0.05

    if monthly_transactions < 5:
        probability += 0.20
        signals.append(f"low activity ({monthly_transactions} transactions/month)")
    elif monthly_transactions < 10:
        probability += 0.08

    if complaints_90d >= 2:
        probability += 0.20
        signals.append(f"{complaints_90d} complaints in the last 90 days")
    elif complaints_90d >= 1:
        probability += 0.08

    if days_since_last_login > 30:
        probability += 0.20
        signals.append(f"{days_since_last_login} days since last login")
    elif days_since_last_login > 14:
        probability += 0.08

    if competitor_offer_contact:
        probability += 0.15
        signals.append("known contact with a competitor offer")

    if payment_failed_recently:
        probability += 0.10
        signals.append("a recent payment failure")

    churn_probability = round(max(0.0, min(1.0, probability)), 2)

    # --- map churn probability -> proposed action -------------------------
    if churn_probability >= CHURN_PROBABILITY_THRESHOLD:
        proposed_action = "increase_credit_limit"
    else:
        proposed_action = "send_email"

    assert proposed_action in ALL_ACTIONS

    # --- confidence: how far churn_probability sits from the decision
    # boundary, plus a small deterministic jitter seeded by customer_id so
    # re-running the same customer is reproducible. A probability right on
    # the boundary (ambiguous) gets low confidence; a probability deep on
    # either side (clearly low-risk or clearly high-risk) gets high
    # confidence.
    distance_to_boundary = abs(churn_probability - CHURN_PROBABILITY_THRESHOLD)
    base_confidence = 0.55 + min(distance_to_boundary * 1.7, 0.40)

    rng = random.Random(state.get("customer_id", "unknown"))
    jitter = rng.uniform(-0.05, 0.05)
    confidence_score = round(max(0.05, min(0.99, base_confidence + jitter)), 2)

    signal_text = "; ".join(signals) if signals else "no significant risk signals detected"

    if proposed_action == "increase_credit_limit":
        reasoning = (
            f"Customer {state['customer_id']} has high churn probability "
            f"({churn_probability:.2f}), driven by: {signal_text}. With a TOI "
            f"of ${toi:,.2f}/month, increasing the credit limit may improve "
            f"retention (confidence {confidence_score:.2f})."
        )
    else:
        reasoning = (
            f"Customer {state['customer_id']} has moderate/low churn probability "
            f"({churn_probability:.2f}), driven by: {signal_text}. No high-risk "
            f"financial action is required - proposing 'send_email' "
            f"(confidence {confidence_score:.2f})."
        )

    return {
        "estimated_toi": toi,
        "churn_probability": churn_probability,
        "proposed_action": proposed_action,
        "confidence_score": confidence_score,
        "reasoning": reasoning,
    }


# ---------------------------------------------------------------------------
# Confidence routing + hard policy rules
# ---------------------------------------------------------------------------
def decide_route(proposed_action: str, confidence_score: float) -> tuple[str, str, str]:
    """Apply the three routing rules, in priority order, to one
    (proposed_action, confidence_score) pair.

    Returns (next_node, route, route_reason):
      1. Policy Override  - `proposed_action` is on the hard-rule high-risk
         list (currently just `increase_credit_limit`) -> always
         `execute_high_risk_action`, no matter how high `confidence_score`
         is. A confidence of 0.99 does NOT let the agent bypass this.
      2. Auto-Execute     - not high-risk AND confidence_score >= threshold
         (0.85) -> `execute_low_risk_action`.
      3. Escalate/Suggest - confidence_score < threshold, even on an
         otherwise low-risk action -> `execute_high_risk_action`, forcing
         human review.
    """
    if proposed_action in HIGH_RISK_ACTIONS:
        return (
            "execute_high_risk_action",
            "high_risk",
            f"policy_override: '{proposed_action}' always requires human "
            f"approval regardless of confidence ({confidence_score:.2f})",
        )
    if confidence_score >= CONFIDENCE_THRESHOLD:
        return (
            "execute_low_risk_action",
            "low_risk",
            f"auto_execute: confidence {confidence_score:.2f} >= "
            f"threshold {CONFIDENCE_THRESHOLD:.2f}",
        )
    return (
        "execute_high_risk_action",
        "high_risk",
        f"escalate: confidence {confidence_score:.2f} < "
        f"threshold {CONFIDENCE_THRESHOLD:.2f} (action itself is low-risk)",
    )


def route_action(state: GraphState) -> Literal["execute_low_risk_action", "execute_high_risk_action"]:
    """Conditional edge: routes straight off the agent's output
    (proposed_action, confidence_score) - see `decide_route` for the three
    rules (Policy Override, Auto-Execute, Escalate/Suggest)."""
    next_node, _, _ = decide_route(state["proposed_action"], state["confidence_score"])
    return next_node


# ---------------------------------------------------------------------------
# Node: execute_low_risk_action (low-risk, high-confidence path)
# ---------------------------------------------------------------------------
def execute_low_risk_action(state: GraphState) -> dict:
    action = state["proposed_action"]
    _, route, route_reason = decide_route(action, state["confidence_score"])

    append_audit_entry(
        AuditEntry(
            customer_id=state["customer_id"],
            action=action,
            proposed_action=action,
            confidence=state["confidence_score"],
            reasoning=state["reasoning"],
            route=route,
            reviewer_id=None,
            decision="auto_approved",
        )
    )

    return {"route": route, "route_reason": route_reason, "final_action": action, "executed": True}


# ---------------------------------------------------------------------------
# Node: execute_high_risk_action (policy-override or low-confidence path).
# The graph is interrupted BEFORE this node runs, so by the time it
# actually executes, app.py has already written `human_decision` into the
# checkpointed state and resumed the graph.
# ---------------------------------------------------------------------------
def execute_high_risk_action(state: GraphState) -> dict:
    _, route, route_reason = decide_route(state["proposed_action"], state["confidence_score"])

    human_decision: HumanDecision = state.get("human_decision") or {}
    decision = human_decision.get("decision", "reject")
    reviewer_id = human_decision.get("reviewer_id", "unknown_reviewer")

    if decision == "approve":
        final_action = state["proposed_action"]
    elif decision == "edit":
        final_action = human_decision.get("edited_action") or state["proposed_action"]
    else:  # "reject" or anything unexpected -> fail safe, do nothing
        final_action = "no_action"
        decision = "reject"

    append_audit_entry(
        AuditEntry(
            customer_id=state["customer_id"],
            action=final_action,
            proposed_action=state["proposed_action"],
            confidence=state["confidence_score"],
            reasoning=state["reasoning"],
            route=route,
            reviewer_id=reviewer_id,
            decision=decision,
        )
    )

    return {"route": route, "route_reason": route_reason, "final_action": final_action, "executed": True}


# ---------------------------------------------------------------------------
# Graph compilation
# ---------------------------------------------------------------------------
def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("evaluate_customer", evaluate_customer)
    builder.add_node("execute_low_risk_action", execute_low_risk_action)
    builder.add_node("execute_high_risk_action", execute_high_risk_action)

    builder.add_edge(START, "evaluate_customer")
    builder.add_conditional_edges(
        "evaluate_customer",
        route_action,
        {
            "execute_low_risk_action": "execute_low_risk_action",
            "execute_high_risk_action": "execute_high_risk_action",
        },
    )
    builder.add_edge("execute_low_risk_action", END)
    builder.add_edge("execute_high_risk_action", END)

    # Persistent checkpoint: without this, the graph would lose the
    # customer's proposed_action / confidence_score / reasoning the moment
    # it pauses to wait for a human reviewer.
    memory = MemorySaver()

    return builder.compile(
        checkpointer=memory,
        # Pause BEFORE execute_high_risk_action ever runs - the node is
        # never entered until a human decision has been written into state
        # and the graph is explicitly resumed (graph.invoke(None, config)).
        interrupt_before=["execute_high_risk_action"],
    )


# Module-level singleton so app.py (Streamlit reruns the whole script on every
# interaction) always talks to the same compiled graph + in-memory checkpoints.
graph = build_graph()
