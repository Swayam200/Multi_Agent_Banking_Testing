from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vitbaih.experiment import load_experiment_context

DATASET_PATH = Path("dataset/bank_transactions_data_2.csv")
FEATURED_ACCOUNT_IDS = ["AC00013", "AC00018", "AC00043", "AC00006"]


@st.cache_resource
def get_context():
    return load_experiment_context(DATASET_PATH)


def recommendation_frame(recommendations):
    return pd.DataFrame(
        [
            {
                "Product": recommendation.product_name,
                "Score": recommendation.score,
                "Fit": recommendation.fit_label,
                "Why": recommendation.reason,
            }
            for recommendation in recommendations
        ]
    )


def proxy_frame(proxy_scores):
    return pd.DataFrame(
        [
            {
                "Proxy Target": score.target_name.replace("_", " ").title(),
                "Probability": score.probability,
                "Predicted Positive": "Yes" if score.predicted_positive else "No",
                "AUC": score.metrics.auc_roc,
                "Recall": score.metrics.recall,
            }
            for score in proxy_scores
        ]
    )


def metric_frame(proxy_scores):
    return pd.DataFrame(
        [
            {
                "Proxy Target": score.target_name.replace("_", " ").title(),
                "Accuracy": score.metrics.accuracy,
                "Precision": score.metrics.precision,
                "Recall": score.metrics.recall,
                "AUC-ROC": score.metrics.auc_roc,
                "Positive Rate": score.metrics.positive_rate,
            }
            for score in proxy_scores
        ]
    )


def feature_frame(feature_map):
    return pd.DataFrame(
        [
            {"Feature": key.replace("_", " ").title(), "Value": value}
            for key, value in feature_map.items()
        ]
    )


def account_label(context, account_id: str) -> str:
    summary = context.summary_for(account_id)
    return (
        f"{account_id} | {summary.customer_occupation} | age {summary.customer_age} | "
        f"{summary.total_transactions} txns"
    )


st.set_page_config(
    page_title="AIH Recommendation Experiment",
    page_icon="🏦",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-shell {
        padding: 1.35rem 1.5rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #153a63 0%, #206b6c 100%);
        color: #ffffff;
        margin-bottom: 1rem;
    }
    .hero-shell h1 {
        margin: 0 0 0.5rem 0;
        font-size: 3rem;
        line-height: 1.05;
    }
    .hero-shell p {
        margin: 0;
        font-size: 1.02rem;
        max-width: 60rem;
    }
    .hero-meta {
        margin-top: 0.85rem;
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .hero-pill {
        padding: 0.3rem 0.65rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

context = get_context()
account_ids = context.account_ids()
featured_accounts = [account_id for account_id in FEATURED_ACCOUNT_IDS if account_id in account_ids]
default_account = featured_accounts[0] if featured_accounts else account_ids[0]

with st.sidebar:
    st.header("Test Input")
    selected_option = st.selectbox(
        "Choose an account from the Kaggle dataset",
        options=account_ids,
        index=account_ids.index(default_account),
        format_func=lambda account_id: account_label(context, account_id),
    )
    manual_account = st.text_input(
        "Or type an AccountID",
        value="",
        placeholder=default_account,
    )
    selected_account = manual_account.strip().upper() or selected_option
    if selected_account not in context.account_summaries:
        st.error("AccountID not found in the local dataset.")
        st.stop()

    st.caption(
        "Featured demo accounts: "
        + ", ".join(featured_accounts or [default_account])
    )
    st.caption(
        f"Dataset: {context.dataset_path}\n\n"
        f"Accounts: {len(account_ids)}\n\n"
        f"Ignored columns: {', '.join(context.ignored_columns) or 'None'}"
    )

run = context.run_for_account(selected_account)
summary = run.account_summary
phase1 = run.phase1
phase2 = run.phase2

st.markdown(
    f"""
    <div class="hero-shell">
      <h1>AIH Community Recommendation Experiment</h1>
      <p>
        Compare the Phase 1 LLM-only baseline against the Phase 2 hybrid ML + LLM pipeline for the
        same account. The left side shows heuristic reasoning. The right side shows CatBoost proxy
        scores, ranking, and a grounded explanation layer.
      </p>
      <div class="hero-meta">
        <span class="hero-pill">Account: {summary.account_id}</span>
        <span class="hero-pill">Transactions: {summary.total_transactions}</span>
        <span class="hero-pill">Occupation: {summary.customer_occupation}</span>
        <span class="hero-pill">Phase 2: live CatBoost ranking</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

top_phase1 = phase1.recommendations[0]
top_phase2 = phase2.recommendations[0]

metric_cols = st.columns(5)
metric_cols[0].metric("Avg Balance", f"{summary.average_account_balance:.2f}")
metric_cols[1].metric("Avg Amount", f"{summary.average_transaction_amount:.2f}")
metric_cols[2].metric("Online Share", f"{summary.channel_distribution['online'] * 100:.1f}%")
metric_cols[3].metric("Phase 1 Top Pick", top_phase1.product_name)
metric_cols[4].metric("Phase 2 Top Pick", top_phase2.product_name)

left, right = st.columns(2)

with left.container(border=True):
    st.subheader("Option 1: LLM-Only Baseline")
    st.caption("Heuristic interpretation of the aggregated account summary.")
    st.write(f"**Financial profile:** {phase1.financial_profile}")
    st.dataframe(
        recommendation_frame(phase1.recommendations),
        use_container_width=True,
        hide_index=True,
    )
    st.write("**Behavioral insights**")
    for insight in phase1.insights:
        st.write(f"- {insight}")
    st.write("**Explanation**")
    st.write(phase1.explanation)
    st.write("**RM pitch strategy**")
    st.write(phase1.rm_pitch_strategy)
    st.write("**Limitations**")
    for limitation in phase1.limitations:
        st.write(f"- {limitation}")

with right.container(border=True):
    st.subheader("Option 2: ML + LLM Hybrid")
    st.caption(phase2.model_family)
    st.dataframe(
        recommendation_frame(phase2.recommendations),
        use_container_width=True,
        hide_index=True,
    )
    st.write("**Proxy model probabilities**")
    st.dataframe(proxy_frame(phase2.proxy_scores), use_container_width=True, hide_index=True)
    st.write("**Hybrid explanation**")
    st.write(phase2.explanation)
    st.write("**RM pitch strategy**")
    st.write(phase2.rm_pitch_strategy)
    st.write("**Limitations**")
    for limitation in phase2.limitations:
        st.write(f"- {limitation}")

st.subheader("Head-to-Head Comparison")
comparison = pd.DataFrame(
    [
        {
            "Dimension": "Top recommendation",
            "Option 1": top_phase1.product_name,
            "Option 2": top_phase2.product_name,
        },
        {
            "Dimension": "Top score",
            "Option 1": top_phase1.score,
            "Option 2": top_phase2.score,
        },
        {
            "Dimension": "Ranking basis",
            "Option 1": "Prompt-shaped heuristic rules",
            "Option 2": "CatBoost proxy probabilities + ranking rules",
        },
        {
            "Dimension": "Consistency",
            "Option 1": "Narrative and threshold driven",
            "Option 2": "Repeatable model inference and explicit filtering",
        },
        {
            "Dimension": "Explainability",
            "Option 1": "Narrative summary only",
            "Option 2": "Narrative backed by proxy probabilities and metrics",
        },
    ]
)
st.dataframe(comparison, use_container_width=True, hide_index=True)

detail_left, detail_right = st.columns(2)
with detail_left.container(border=True):
    st.subheader("Phase 2 Model Metrics")
    st.dataframe(metric_frame(phase2.proxy_scores), use_container_width=True, hide_index=True)

with detail_right.container(border=True):
    st.subheader("Engineered Feature Snapshot")
    st.dataframe(feature_frame(phase2.engineered_features), use_container_width=True, hide_index=True)

with st.expander("Inspect the Phase 1 prompt and Phase 2 target definitions"):
    st.write("**Phase 1 prompt**")
    st.code(phase1.prompt, language="text")
    st.write("**Phase 2 proxy targets**")
    for score in phase2.proxy_scores:
        st.write(
            f"- **{score.target_name.replace('_', ' ').title()}**: {score.definition} "
            f"(proxy threshold: {score.threshold})"
        )
