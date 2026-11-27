from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# Digikala Review Intelligence Dashboard
# Static, reproducible report built from the experiment outputs
# shared during this project. No API key is required to view it.
# ============================================================

st.set_page_config(
    page_title="Digikala | Review Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------
# Theme and LTR presentation
# ----------------------------
st.markdown(
    """
    <style>
      html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
      }
      .stApp { background: #0b1220; color: #e8eef8; }
      [data-testid="stSidebar"] { background: #101b2d; }
      [data-testid="stSidebar"] * { direction: ltr; text-align: left; }
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px; }
      h1, h2, h3, h4, p, label { direction: ltr; text-align: left; }
      .hero {
        background: linear-gradient(115deg, #14243b 0%, #183d52 55%, #126b70 100%);
        border: 1px solid rgba(148, 190, 210, .22);
        border-radius: 22px; padding: 25px 28px; margin-bottom: 18px;
      }
      .hero h1 { color: #f4f8ff; margin: 0 0 8px 0; font-size: 2rem; }
      .hero p { color: #c8d9e8; margin: 0; font-size: 1rem; }
      .section-card {
        background: #111d30; border: 1px solid #26374e; border-radius: 17px;
        padding: 16px 18px; margin: 8px 0 14px 0;
      }
      .note {
        background: #17263a; border-left: 4px solid #e4ad55;
        padding: 12px 15px; border-radius: 10px; color: #d8e3ef;
        direction: ltr; text-align: left; margin: 10px 0 16px 0;
      }
      .good-note {
        background: #102d2c; border-left: 4px solid #35c6a1;
        padding: 12px 15px; border-radius: 10px; color: #d7f5ed;
        direction: ltr; text-align: left; margin: 10px 0 16px 0;
      }
      .small-muted { color: #9fb0c5; font-size: .88rem; direction: ltr; text-align: left; }
      [data-testid="stMetric"] {
        background: #111d30; border: 1px solid #26374e;
        padding: 15px 17px; border-radius: 15px;
      }
      [data-testid="stMetricLabel"] { direction: ltr; text-align: left; }
      [data-testid="stMetricValue"] { color: #f2f7ff; }
      [data-testid="stTabs"] button { direction: ltr; }
      .footer { color: #8da1b8; font-size: .8rem; text-align: center; padding: 20px 0 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------
# Experiment results
# ----------------------------
CLASSES = ["recommended", "not_recommended", "no_idea"]
CLASS_LABELS = {
    "recommended": "Recommended",
    "not_recommended": "Not Recommended",
    "no_idea": "No Idea",
}

MODEL_RESULTS = pd.DataFrame(
    [
        {
            "model": "E5 + FAISS Top-5",
            "split": "Test",
            "samples": 3000,
            "accuracy": 0.6813,
            "macro_f1": 0.6707,
            "recommended_f1": 0.8057,
            "not_recommended_f1": 0.7034,
            "no_idea_f1": 0.5032,
        },
        {
            "model": "E5 + FAISS Top-15",
            "split": "Test",
            "samples": 3000,
            "accuracy": 0.7173,
            "macro_f1": 0.7123,
            "recommended_f1": 0.8416,
            "not_recommended_f1": 0.7274,
            "no_idea_f1": 0.5680,
        },
        {
            "model": "E5 + FAISS Top-25",
            "split": "Final test",
            "samples": 3000,
            "accuracy": 0.7243,
            "macro_f1": 0.7249,
            "recommended_f1": 0.8397,
            "not_recommended_f1": 0.7251,
            "no_idea_f1": 0.6098,
        },
        {
            "model": "GPT-5 mini",
            "split": "Validation",
            "samples": 30,
            "accuracy": 0.7333,
            "macro_f1": 0.7249,
            "recommended_f1": 0.8571,
            "not_recommended_f1": 0.7619,
            "no_idea_f1": 0.5556,
        },
        {
            "model": "Hybrid preserve no_idea",
            "split": "Validation",
            "samples": 30,
            "accuracy": 0.7667,
            "macro_f1": 0.7678,
            "recommended_f1": 0.9000,
            "not_recommended_f1": 0.7368,
            "no_idea_f1": 0.6667,
        },
        {
            "model": "Gemini 2.5 Flash RAG",
            "split": "Validation-like sample",
            "samples": 60,
            "accuracy": 0.7667,
            "macro_f1": 0.7333,
            "recommended_f1": 0.8837,
            "not_recommended_f1": 0.8163,
            "no_idea_f1": 0.5000,
        },
    ]
)

CONFUSION_MATRICES = {
    "Hybrid preserve no_idea · Validation (n=30)": [
        [9, 0, 1],
        [0, 7, 3],
        [1, 2, 7],
    ],
    "GPT-5 mini · Validation (n=30)": [
        [9, 0, 1],
        [0, 8, 2],
        [2, 3, 5],
    ],
    "E5 + FAISS Top-25 · Final test (n=3000)": [
        [825, 27, 148],
        [22, 740, 238],
        [118, 274, 608],
    ],
    "E5 + FAISS Top-15 · Test (n=3000)": [
        [853, 30, 117],
        [27, 779, 194],
        [147, 333, 520],
    ],
    "Gemini 2.5 Flash RAG · Evaluation (n=60)": [
        [19, 0, 1],
        [0, 20, 0],
        [4, 9, 7],
    ],
}

NO_IDEA_CONTRASTIVE = pd.DataFrame(
    [
        ("ولی", 5048, 2.1702),
        ("اما", 1836, 2.3796),
        ("معمولی", 1529, 4.6242),
        ("بد نیست", 954, 5.7240),
        ("زیاد", 943, 2.7447),
        ("خوبه ولی", 564, 3.0973),
        ("نکردم", 575, 2.8454),
        ("یکم", 616, 2.4011),
        ("بد نبود", 387, 5.9844),
        ("متوسط", 336, 4.0178),
        ("مطمئن نیستم", 146, 17.7571),
        ("استفاده نکردم", 332, 3.8328),
        ("هنوز", 483, 2.9170),
        ("نیست ولی", 308, 4.2698),
        ("خیلی معمولی", 157, 4.1721),
    ],
    columns=["term", "class_documents", "lift"],
)

NO_IDEA_EXCLUSIVE = pd.DataFrame(
    [
        ("مطمین نیستم", 25),
        ("چیز معمولی", 13),
        ("احساس نکردم", 12),
        ("ننشست", 12),
        ("معمولی بوی", 10),
        ("دلم ننشست", 10),
        ("نظر قطعی", 10),
        ("خاصی نداشته", 9),
        ("محصول خوبه", 9),
        ("معمولی بعد", 9),
    ],
    columns=["term", "class_documents"],
)

# Original full-data audit and reference-bank audit are separate stages.
DATA_AUDIT = {
    "duplicate_text_groups": 155045,
    "involved_rows": 1452152,
    "extra_rows": 1297107,
    "conflicting_label_groups": 24598,
    "multi_product_groups": 153488,
}

REFERENCE_AUDIT = {
    "rows": 60000,
    "unique_texts": 60000,
    "ambiguous_texts": 0,
    "recommended": 20000,
    "not_recommended": 20000,
    "no_idea": 20000,
}

HYBRID_AUDIT = {
    "total": 30,
    "agreement": 23,
    "disagreement": 7,
    "both_correct": 20,
    "only_rag_correct": 3,
    "only_gpt_correct": 2,
    "both_incorrect": 5,
    "api_calls": 23,
    "api_reduction": 23.33,
}

# ----------------------------
# Helpers
# ----------------------------
def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def plot_layout(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color="#dce7f4", size=12),
        margin=dict(l=18, r=18, t=48, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        title=dict(x=0.02, xanchor="left", font=dict(size=17)),
    )
    fig.update_xaxes(gridcolor="#26374e", zerolinecolor="#26374e")
    fig.update_yaxes(gridcolor="#26374e", zerolinecolor="#26374e")
    return fig


def show_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)


def section_title(title: str, subtitle: str | None = None) -> None:
    st.subheader(title)
    if subtitle:
        st.markdown(f'<div class="small-muted">{subtitle}</div>', unsafe_allow_html=True)

# ----------------------------
# Sidebar navigation
# ----------------------------
with st.sidebar:
    st.markdown("## 📊 Digikala Review Intelligence")
    st.caption("E5 · FAISS · GPT-5 mini · Hybrid")
    page = st.radio(
        "Navigation",
        [
            "Project Overview",
            "Model Comparison",
            "Hybrid Analysis",
            "Data Quality & Preprocessing",
            "no_idea Word Analysis",
            "Runtime & Resources",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Report Version**")
    st.caption("Snapshot of recorded experiment results")
    st.caption("No API key required to view this dashboard")

# ----------------------------
# Header
# ----------------------------
st.markdown(
    """
    <div class="hero">
      <h1>Digikala Customer Review Intelligence</h1>
      <p>Data preparation, semantic retrieval, model evaluation, and the E5 + FAISS + GPT-5 mini hybrid strategy</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# PAGE 1 - OVERVIEW
# ============================================================
if page == "Project Overview":
    section_title("Project Overview & Highlights", "A visual summary of the dataset, retrieval pipeline, and best recorded results")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RAG Reference Bank", "60,000", "20,000 per class")
    c2.metric("Number of Classes", "3", "Recommended · Not Recommended · No Idea")
    c3.metric("Embedding Dimension", "384", "multilingual E5")
    c4.metric("Best Exploratory Macro F1", "76.78%", "Hybrid · Validation n=30")

    st.markdown(
        '<div class="note"><b>Evaluation note:</b> The 76.78% result is from the Hybrid strategy on 30 validation samples; an independent 3,000-sample Hybrid test has not been completed. The strongest current independent test result is E5 + FAISS Top-25, with a Macro F1 of 72.49%.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1])
    with left:
        section_title("Macro F1 Across Experiments", "Experiment results with split type and sample count")
        main = MODEL_RESULTS[MODEL_RESULTS["model"].isin([
            "E5 + FAISS Top-5",
            "E5 + FAISS Top-15",
            "E5 + FAISS Top-25",
            "GPT-5 mini",
            "Hybrid preserve no_idea",
            "Gemini 2.5 Flash RAG",
        ])].copy()
        fig = px.bar(
            main,
            x="model",
            y="macro_f1",
            color="split",
            barmode="group",
            text=main["macro_f1"].map(lambda x: f"{x*100:.1f}%"),
            hover_data={"samples": True, "accuracy": ":.3f", "macro_f1": ":.4f"},
            labels={"model": "Model", "macro_f1": "Macro F1", "split": "Evaluation Split"},
            title="Macro F1 Across Main Experiments",
        )
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        fig.update_xaxes(tickangle=-15)
        fig.update_traces(textposition="outside")
        show_chart(plot_layout(fig, 430), "overview_macro")

    with right:
        section_title("Reference Bank Composition", "Balanced reference bank with no duplicate texts in the final audit")
        dist = pd.DataFrame({"class": [CLASS_LABELS[x] for x in CLASSES], "count": [20000, 20000, 20000]})
        fig = px.pie(
            dist,
            names="class",
            values="count",
            hole=0.62,
            title="Distribution of 60,000 Reference Samples",
            color="class",
            color_discrete_map={"Recommended": "#27b99a", "Not Recommended": "#f06b6b", "No Idea": "#e5b45d"},
        )
        fig.update_traces(textinfo="percent+label", textfont_size=12)
        show_chart(plot_layout(fig, 430), "overview_distribution")

    section_title("Core Pipeline Components")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown('<div class="section-card"><h3>① Embedding</h3><p>Convert each Persian review into a normalized 384-dimensional semantic vector using multilingual E5.</p></div>', unsafe_allow_html=True)
    with p2:
        st.markdown('<div class="section-card"><h3>② Retrieval</h3><p>Retrieve nearest neighbors with FAISS and apply similarity-weighted voting.</p></div>', unsafe_allow_html=True)
    with p3:
        st.markdown('<div class="section-card"><h3>③ Hybrid decision</h3><p>Preserve the Retrieval prediction for no_idea and send the other two classes to GPT-5 mini in the selected exploratory strategy.</p></div>', unsafe_allow_html=True)

# ============================================================
# PAGE 2 - MODEL COMPARISON
# ============================================================
elif page == "Model Comparison":
    section_title("Model & Retrieval Comparison", "Visual comparisons replace numeric tables; hover over chart elements for details")

    compare = MODEL_RESULTS[MODEL_RESULTS["model"].isin([
        "E5 + FAISS Top-5",
        "E5 + FAISS Top-15",
        "E5 + FAISS Top-25",
        "GPT-5 mini",
        "Hybrid preserve no_idea",
    ])].copy()
    compare_long = compare.melt(
        id_vars=["model", "split", "samples"],
        value_vars=["accuracy", "macro_f1"],
        var_name="metric",
        value_name="score",
    )
    compare_long["metric"] = compare_long["metric"].map({"accuracy": "Accuracy", "macro_f1": "Macro F1"})
    fig = px.bar(
        compare_long,
        x="model",
        y="score",
        color="metric",
        barmode="group",
        text=compare_long["score"].map(lambda x: f"{x*100:.1f}%"),
        hover_data={"split": True, "samples": True, "score": ":.4f"},
        labels={"model": "Model", "score": "Score", "metric": "Metric"},
        title="Accuracy and Macro F1 Across Selected Models",
        color_discrete_map={"Accuracy": "#43b7a4", "Macro F1": "#6e9de8"},
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_xaxes(tickangle=-12)
    fig.update_traces(textposition="outside")
    show_chart(plot_layout(fig, 480), "model_comparison")

    st.markdown(
        '<div class="note"><b>Fair comparison:</b> E5 + FAISS results use 3,000 test samples, while GPT-5 mini and Hybrid results currently use 30 validation samples. The Hybrid lead is promising validation evidence and must be confirmed on an independent test set.</div>',
        unsafe_allow_html=True,
    )

    section_title("Class-wise Performance", "F1-score for each class across the main models")
    class_rows = []
    for _, row in compare.iterrows():
        for col, label in [
            ("recommended_f1", "Recommended"),
            ("not_recommended_f1", "Not Recommended"),
            ("no_idea_f1", "No Idea"),
        ]:
            class_rows.append({"model": row["model"], "class": label, "f1": row[col], "split": row["split"], "samples": row["samples"]})
    class_df = pd.DataFrame(class_rows)
    fig = px.bar(
        class_df,
        x="model",
        y="f1",
        color="class",
        barmode="group",
        hover_data={"split": True, "samples": True, "f1": ":.4f"},
        labels={"model": "Model", "f1": "F1-score", "class": "Class"},
        title="Three-Class F1 Comparison",
        color_discrete_map={"Recommended": "#27b99a", "Not Recommended": "#f06b6b", "No Idea": "#e5b45d"},
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_xaxes(tickangle=-12)
    show_chart(plot_layout(fig, 480), "class_f1_comparison")

    selected_cm = st.selectbox("Select a Confusion Matrix", list(CONFUSION_MATRICES.keys()))
    cm = CONFUSION_MATRICES[selected_cm]
    fig = px.imshow(
        cm,
        x=[CLASS_LABELS[x] for x in CLASSES],
        y=[CLASS_LABELS[x] for x in CLASSES],
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        labels={"x": "Predicted Label", "y": "True Label", "color": "Count"},
        title=f"Confusion Matrix · {selected_cm}",
    )
    show_chart(plot_layout(fig, 450), "selected_confusion_matrix")

    st.markdown("**Error Analysis: Historical Gemini 2.5 Flash Evaluation (n=60)**")
    gemini_errors = pd.DataFrame({
        "error_type": ["All incorrect predictions", "Errors on true no_idea samples"],
        "count": [14, 13],
    })
    fig = px.bar(
        gemini_errors, x="error_type", y="count", color="error_type", text="count",
        title="Error Breakdown in the 60-Sample Gemini Evaluation",
        labels={"error_type": "Error Type", "count": "Count"},
        color_discrete_sequence=["#f06b6b", "#e5b45d"],
    )
    fig.update_traces(textposition="outside", showlegend=False)
    show_chart(plot_layout(fig, 320), "gemini_error_analysis")

# ============================================================
# PAGE 3 - HYBRID ANALYSIS
# ============================================================
elif page == "Hybrid Analysis":
    section_title("Selected Hybrid Strategy", "Preserve no_idea from Retrieval and use GPT-5 mini for the other two classes")

    a, b, c, d = st.columns(4)
    a.metric("Macro F1", "76.78%", "Validation · n=30")
    b.metric("Accuracy", "76.67%", "23 correct out of 30")
    c.metric("API Calls", "23 / 30", "For the two non-neutral classes")
    d.metric("API Call Reduction", "23.33%", "Compared with GPT on all samples")

    left, right = st.columns(2)
    with left:
        section_title("Hybrid Decision Path")
        flow = pd.DataFrame(
            {
                "route": ["Keep Retrieval no_idea", "Send to GPT-5 mini"],
                "samples": [7, 23],
            }
        )
        fig = px.pie(
            flow,
            names="route",
            values="samples",
            hole=0.58,
            title="Decision Routes Across 30 Validation Samples",
            color="route",
            color_discrete_map={"Keep Retrieval no_idea": "#e5b45d", "Send to GPT-5 mini": "#6e9de8"},
        )
        fig.update_traces(textinfo="label+value+percent")
        show_chart(plot_layout(fig, 390), "hybrid_routes")

    with right:
        section_title("Retrieval and GPT Agreement")
        agreement = pd.DataFrame(
            {"result": ["Model Agreement", "Model Disagreement"], "count": [23, 7]}
        )
        fig = px.pie(
            agreement,
            names="result",
            values="count",
            hole=0.58,
            title="Model Agreement Across 30 Samples",
            color="result",
            color_discrete_map={"Model Agreement": "#27b99a", "Model Disagreement": "#f06b6b"},
        )
        fig.update_traces(textinfo="label+value+percent")
        show_chart(plot_layout(fig, 390), "hybrid_agreement")

    section_title("Correctness Breakdown")
    correctness = pd.DataFrame(
        {
            "outcome": ["Both Correct", "Retrieval Only Correct", "GPT Only Correct", "Both Incorrect"],
            "count": [20, 3, 2, 5],
        }
    )
    fig = px.bar(
        correctness,
        x="outcome",
        y="count",
        color="outcome",
        text="count",
        title="Model Correctness on Shared Samples",
        labels={"outcome": "Outcome", "count": "Sample Count"},
        color_discrete_sequence=["#27b99a", "#6e9de8", "#e5b45d", "#f06b6b"],
    )
    fig.update_traces(textposition="outside", showlegend=False)
    show_chart(plot_layout(fig, 360), "hybrid_correctness")

    st.markdown(
        '<div class="note"><b>Important limitation:</b> This Hybrid result is still based on the same 30 validation samples. The 23.33% API reduction is calculated from this sample using the no_idea-preservation rule; an independent test evaluation is required for an operational estimate.</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# PAGE 4 - DATA QUALITY
# ============================================================
elif page == "Data Quality & Preprocessing":
    section_title("Dataset Audit & Reference Bank", "The initial dataset audit and the final reference-bank audit are shown separately")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows Involved in Duplicates", f"{DATA_AUDIT['involved_rows']:,}")
    c2.metric("Duplicate Text Groups", f"{DATA_AUDIT['duplicate_text_groups']:,}")
    c3.metric("Conflicting Label Groups", f"{DATA_AUDIT['conflicting_label_groups']:,}")
    c4.metric("Reference Bank Samples", "60,000")

    audit_plot = pd.DataFrame(
        {
            "category": ["Duplicate Text Groups", "Rows Involved", "Extra Rows", "Label Conflicts", "Multi-Product Groups"],
            "count": [
                DATA_AUDIT["duplicate_text_groups"],
                DATA_AUDIT["involved_rows"],
                DATA_AUDIT["extra_rows"],
                DATA_AUDIT["conflicting_label_groups"],
                DATA_AUDIT["multi_product_groups"],
            ],
        }
    )
    fig = px.bar(
        audit_plot,
        x="category",
        y="count",
        color="category",
        text=audit_plot["count"].map(lambda x: f"{x:,}"),
        title="Initial Dataset Audit",
        labels={"category": "Audit Metric", "count": "Count"},
        color_discrete_sequence=["#6e9de8", "#43b7a4", "#e5b45d", "#f06b6b", "#9b83dc"],
    )
    fig.update_traces(textposition="outside", showlegend=False)
    show_chart(plot_layout(fig, 420), "data_audit_chart")

    left, right = st.columns(2)
    with left:
        section_title("Final Reference Bank Distribution")
        ref_dist = pd.DataFrame({"class": [CLASS_LABELS[x] for x in CLASSES], "samples": [20000, 20000, 20000]})
        fig = px.bar(
            ref_dist,
            x="class",
            y="samples",
            color="class",
            text="samples",
            title="Class Balance Across 60,000 Samples",
            labels={"class": "Class", "samples": "Sample Count"},
            color_discrete_map={"Recommended": "#27b99a", "Not Recommended": "#f06b6b", "No Idea": "#e5b45d"},
        )
        fig.update_traces(textposition="outside", showlegend=False)
        show_chart(plot_layout(fig, 350), "reference_class_balance")

    with right:
        section_title("Reference Bank Label-Conflict Audit")
        audit_final = pd.DataFrame({"status": ["Unique, Unambiguous Texts", "Ambiguous Texts"], "count": [60000, 0]})
        fig = px.pie(
            audit_final,
            names="status",
            values="count",
            hole=0.58,
            title="Label-Conflict Audit Results",
            color="status",
            color_discrete_map={"Unique, Unambiguous Texts": "#27b99a", "Ambiguous Texts": "#f06b6b"},
        )
        fig.update_traces(textinfo="label+value")
        show_chart(plot_layout(fig, 350), "reference_conflict_audit")

    st.markdown(
        '<div class="good-note"><b>Reference-bank audit:</b> 60,000 rows, 60,000 unique texts, and zero ambiguous texts. Each class contains exactly 20,000 samples. This result applies to the final reference bank and should not be confused with label conflicts found in the initial dataset audit.</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# PAGE 5 - WORD SIGNALS
# ============================================================
elif page == "no_idea Word Analysis":
    section_title("no_idea Word Analysis", "Distinctive words and phrases extracted from the 60,000-sample reference bank")

    a, b, c = st.columns(3)
    a.metric("Vocabulary", "30,311")
    b.metric("Exclusive terms · no_idea", "120")
    c.metric("Contrastive terms · no_idea", "857")

    left, right = st.columns(2)
    with left:
        section_title("Top Contrastive Terms", "Ranked by class document frequency and reported lift")
        top_terms = NO_IDEA_CONTRASTIVE.sort_values("lift", ascending=False).head(12)
        fig = px.bar(
            top_terms,
            x="lift",
            y="term",
            orientation="h",
            color="lift",
            color_continuous_scale="Teal",
            hover_data={"class_documents": True, "lift": ":.2f"},
            title="Lift of Distinctive no_idea Terms",
            labels={"lift": "Lift", "term": "Persian Term"},
        )
        show_chart(plot_layout(fig, 480), "noidea_lift")

    with right:
        section_title("Exclusive no_idea Terms", "Terms reported by the exclusive-term analysis")
        exclusive = NO_IDEA_EXCLUSIVE.sort_values("class_documents", ascending=True)
        fig = px.bar(
            exclusive,
            x="class_documents",
            y="term",
            orientation="h",
            color="class_documents",
            color_continuous_scale="Sunset",
            text="class_documents",
            title="Document Count for Exclusive Terms",
            labels={"class_documents": "Class Documents", "term": "Persian Term"},
        )
        fig.update_traces(textposition="outside")
        show_chart(plot_layout(fig, 480), "noidea_exclusive")

    st.markdown(
        '<div class="note"><b>Interpretation:</b> Persian expressions such as “معمولی” (ordinary), “بد نیست” (not bad), “متوسط” (average), “مطمئن نیستم” (I am not sure), “انتظار” (expectation), and contrastive structures containing “ولی/اما” (but/however) are prominent in no_idea samples. These are statistical signals, not deterministic labeling rules; full sentence context remains essential.</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# PAGE 6 - PERFORMANCE
# ============================================================
elif page == "Runtime & Resources":
    section_title("Runtime Performance & API Usage", "Recorded execution times and model-evaluation resource usage")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reference Embedding", "~11 min", "60,000 texts")
    c2.metric("Test Embedding", "32.93 sec", "3,000 texts")
    c3.metric("FAISS search", "1.02 sec", "3,000 query")
    c4.metric("GPT-5 mini Latency", "2.35 sec", "Validation average")

    perf = pd.DataFrame(
        {
            "operation": ["Reference-bank embedding", "Test-set embedding", "FAISS search", "GPT-5 mini request"],
            "seconds": [664.11, 32.93, 1.02, 2.3467],
            "scope": ["60,000 samples", "3,000 samples", "3,000 queries", "30 validation samples · average"],
        }
    )
    fig = px.bar(
        perf,
        x="operation",
        y="seconds",
        color="operation",
        text=perf["seconds"].map(lambda x: f"{x:.2f}s"),
        hover_data={"scope": True, "seconds": ":.2f"},
        title="Runtime of Main Pipeline Components",
        labels={"operation": "Operation", "seconds": "Time (seconds)"},
        color_discrete_sequence=["#6e9de8", "#43b7a4", "#e5b45d", "#9b83dc"],
    )
    fig.update_traces(textposition="outside", showlegend=False)
    show_chart(plot_layout(fig, 420), "runtime_chart")

    left, right = st.columns(2)
    with left:
        section_title("GPT-5 mini Token Usage")
        tokens = pd.DataFrame({"token_type": ["Prompt tokens", "Completion tokens"], "tokens": [31534, 2520]})
        fig = px.pie(
            tokens,
            names="token_type",
            values="tokens",
            hole=0.6,
            title="Token Usage Across 30 Validation Requests",
            color="token_type",
            color_discrete_map={"Prompt tokens": "#6e9de8", "Completion tokens": "#43b7a4"},
        )
        fig.update_traces(textinfo="label+percent")
        show_chart(plot_layout(fig, 350), "token_usage")

    with right:
        section_title("Potential API Call Reduction with Hybrid")
        api_data = pd.DataFrame({"route": ["GPT API", "No API"], "count": [23, 7]})
        fig = px.pie(
            api_data,
            names="route",
            values="count",
            hole=0.6,
            title="Routing of 30 Validation Samples",
            color="route",
            color_discrete_map={"GPT API": "#6e9de8", "No API": "#e5b45d"},
        )
        fig.update_traces(textinfo="label+value+percent")
        show_chart(plot_layout(fig, 350), "api_savings")

    st.markdown(
        '<div class="note"><b>Note:</b> Reference-bank embedding time was recorded on CPU for 60,000 texts. GPT-5 mini latency and token usage come from the 30-sample validation run and should not be treated as final production cost estimates.</div>',
        unsafe_allow_html=True,
    )

# ----------------------------
# Footer
# ----------------------------
st.markdown(
    '<div class="footer">Digikala Review Intelligence · E5 + FAISS + GPT-5 mini · Visual Experiment Report</div>',
    unsafe_allow_html=True,
)
