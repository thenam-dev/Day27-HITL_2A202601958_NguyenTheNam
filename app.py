"""
app.py
------
Streamlit front-end for the churn-risk Human-in-the-Loop workflow.

Responsibilities:
  * Take customer data as input and run it through the compiled LangGraph
    workflow (graph.py).
  * If the graph auto-executed, show the result immediately.
  * If the graph is paused (interrupted before `execute_high_risk_action`),
    show an Approve / Reject / Edit review panel.
  * Write the human's decision back into the graph state and resume it.
  * Show the full audit trail (audit_log.json) at the bottom of the page.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import uuid

import streamlit as st

from graph import build_graph, decide_route
from models import ALL_ACTIONS, HIGH_RISK_ACTIONS, read_audit_log

st.set_page_config(page_title="Churn Risk HITL", page_icon="🛡️", layout="wide")
st.title("🛡️ Churn Risk Agent — Human-in-the-Loop")
st.caption(
    "Agent proposes an action → confidence routing + hard policy rules → "
    "high-risk actions pause for human approval → decision is logged."
)

# ---------------------------------------------------------------------------
# Session state: the compiled graph (+ its MemorySaver checkpointer) is built
# once per Streamlit session and cached in session_state, so a rerun (every
# widget interaction reruns this whole script) doesn't rebuild the graph or
# lose in-flight checkpoints. Reviewer identity + the open customer thread
# live in session_state too.
# ---------------------------------------------------------------------------
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
graph = st.session_state.graph

if "reviewer_id" not in st.session_state:
    st.session_state.reviewer_id = "reviewer_demo"
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None

with st.sidebar:
    st.subheader("Reviewer")
    st.session_state.reviewer_id = st.text_input(
        "Reviewer ID", value=st.session_state.reviewer_id
    )
    st.divider()
    st.subheader("Policy (from models.py)")
    st.write("Always human-reviewed:")
    st.code("\n".join(sorted(HIGH_RISK_ACTIONS)))
    st.write("Confidence threshold below which a *safe* action is still escalated:")
    from models import CONFIDENCE_THRESHOLD
    st.code(f"{CONFIDENCE_THRESHOLD}")

# ---------------------------------------------------------------------------
# Step 1: customer data input -> start a new graph run
# ---------------------------------------------------------------------------
st.subheader("1. Customer data")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        customer_id = st.text_input("Customer ID", value="CUST-1001")
        toi = st.number_input(
            "Total Operating Income - TOI ($/month)", min_value=0.0, value=1250.0
        )
        tenure_months = st.number_input("Tenure (months)", min_value=0, value=4)
    with col2:
        monthly_transactions = st.number_input(
            "Monthly transactions", min_value=0, value=3
        )
        complaints_90d = st.number_input(
            "Complaints (last 90 days)", min_value=0, value=2
        )
        days_since_last_login = st.number_input(
            "Days since last login", min_value=0, value=35
        )
    with col3:
        payment_failed_recently = st.checkbox("Payment failed recently", value=True)
        competitor_offer_contact = st.checkbox("Known competitor contact", value=False)

    submitted = st.form_submit_button("Run agent evaluation")

if submitted:
    customer_data = {
        "toi": toi,
        "tenure_months": tenure_months,
        "monthly_transactions": monthly_transactions,
        "complaints_90d": complaints_90d,
        "days_since_last_login": days_since_last_login,
        "payment_failed_recently": payment_failed_recently,
        "competitor_offer_contact": competitor_offer_contact,
    }

    thread_id = f"{customer_id}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    graph.invoke(
        {"customer_id": customer_id, "customer_data": customer_data},
        config=config,
    )

    st.session_state.thread_id = thread_id
    st.rerun()

st.divider()

# ---------------------------------------------------------------------------
# Step 2: show the state of the current thread (auto-executed or paused)
# ---------------------------------------------------------------------------
st.subheader("2. Agent decision & review")

if not st.session_state.thread_id:
    st.info("Submit a customer above to run the agent.")
else:
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    snapshot = graph.get_state(config)
    state = snapshot.values

    if not state:
        st.warning("No state found for this thread yet.")
    else:
        # `route`/`route_reason` are only written into the checkpoint by
        # whichever execute_* node actually runs - while the graph is
        # paused before execute_high_risk_action, recompute them from the
        # same routing rules (decide_route) purely for display.
        if "route" in state:
            route, route_reason = state["route"], state["route_reason"]
        else:
            _, route, route_reason = decide_route(
                state["proposed_action"], state["confidence_score"]
            )

        # --- Action Card ----------------------------------------------------
        with st.container(border=True):
            st.markdown(f"##### 📋 Action Card — Customer ID: `{state.get('customer_id', '—')}`")
            c1, c2, c3 = st.columns(3)
            c1.metric("TOI ($/mo)", f"{state.get('estimated_toi', 0):,.2f}")
            c2.metric("Churn probability", f"{state.get('churn_probability', 0):.2f}")
            c3.metric("Confidence", f"{state.get('confidence_score', 0):.2f}")
            st.markdown(f"**Proposed Action:** `{state.get('proposed_action', '—')}`")
            st.markdown(f"**Reasoning:** {state.get('reasoning', '—')}")
            st.markdown(f"**Route:** `{route}` — {route_reason}")

        is_paused = bool(snapshot.next)  # non-empty tuple => graph interrupted

        if is_paused:
            st.warning(
                "⏸️ Graph paused before `execute_high_risk_action` — "
                "human approval required."
            )

            edited_action = st.selectbox(
                "Edited action (used only if you click Edit)",
                ALL_ACTIONS,
                index=ALL_ACTIONS.index(state["proposed_action"])
                if state["proposed_action"] in ALL_ACTIONS
                else 0,
                key=f"edit_{st.session_state.thread_id}",
            )
            note = st.text_input("Note (optional)", key=f"note_{st.session_state.thread_id}")

            def _resolve(decision: str, edited_action_value: str | None = None) -> None:
                """Write the human's decision into the checkpointed state,
                then resume the graph. `execute_high_risk_action` reads
                `human_decision` from state to decide what actually
                happens."""
                human_decision = {
                    "decision": decision,
                    "reviewer_id": st.session_state.reviewer_id or "unknown_reviewer",
                    "edited_action": edited_action_value,
                    "note": note or None,
                }
                graph.update_state(config, {"human_decision": human_decision})
                graph.invoke(None, config=config)
                st.rerun()

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button(
                    "✅ Approve", type="primary", width='stretch',
                    key=f"approve_{st.session_state.thread_id}",
                ):
                    _resolve("approve")
            with b2:
                if st.button(
                    "❌ Reject", width='stretch',
                    key=f"reject_{st.session_state.thread_id}",
                ):
                    _resolve("reject")
            with b3:
                if st.button(
                    "✏️ Edit", width='stretch',
                    key=f"edit_btn_{st.session_state.thread_id}",
                ):
                    _resolve("edit", edited_action)

        elif state.get("executed"):
            decision_label = "Auto-executed" if route == "low_risk" else "Resolved by human"
            st.success(
                f"✅ {decision_label}. Final action: **{state.get('final_action')}**"
            )
        else:
            st.info("Graph is running…")

st.divider()

# ---------------------------------------------------------------------------
# Step 3: audit trail
# ---------------------------------------------------------------------------
st.subheader("3. Audit trail")

entries = read_audit_log()
if not entries:
    st.caption("No audit entries yet.")
else:
    st.dataframe(list(reversed(entries)), width='stretch')
