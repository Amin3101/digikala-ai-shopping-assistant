"""Streamlit dashboard components for Part 3 recommendation prediction."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.part3_runtime import Part3Runtime, discover_rag_dir


# Historical experiment snapshot from the team's notebooks and evaluation logs.
# Results with different splits/sample sizes are intentionally labeled separately.
RESULTS = [
    {
        "model": "FAISS V1 — Top-5 Majority",
        "split": "Test (n=3,000)", "samples": 3000,
        "accuracy": 0.6813, "macro_f1": 0.6707,
        "recommended_f1": 0.8057, "not_recommended_f1": 0.7034, "no_idea_f1": 0.5032,
        "group": "Retrieval test",
    },
    {
        "model": "FAISS V2 — Top-15 Weighted",
        "split": "Test (n=3,000)", "samples": 3000,
        "accuracy": 0.7173, "macro_f1": 0.7123,
        "recommended_f1": 0.8416, "not_recommended_f1": 0.7274, "no_idea_f1": 0.5680,
        "group": "Retrieval test",
    },
    {
        "model": "FAISS V2 — Top-25 Tuned",
        "split": "Test (n=3,000)", "samples": 3000,
        "accuracy": 0.7243, "macro_f1": 0.7249,
        "recommended_f1": 0.8397, "not_recommended_f1": 0.7251, "no_idea_f1": 0.6098,
        "group": "Retrieval test",
    },
    {
        "model": "FAISS V2 — Top-15 Weighted",
        "split": "Validation (n=900)", "samples": 900,
        "accuracy": 0.6933, "macro_f1": 0.6893,
        "recommended_f1": 0.8046, "not_recommended_f1": 0.7159, "no_idea_f1": 0.5474,
        "group": "Retrieval validation",
    },
    {
        "model": "Class-Normalized Retrieval",
        "split": "Validation (n=900)", "samples": 900,
        "accuracy": 0.7100, "macro_f1": 0.7091,
        "recommended_f1": None, "not_recommended_f1": None, "no_idea_f1": 0.5966,
        "group": "Retrieval validation",
    },
    {
        "model": "E5 + FAISS",
        "split": "Validation (n=30)", "samples": 30,
        "accuracy": 0.7667, "macro_f1": 0.7585,
        "recommended_f1": 0.8696, "not_recommended_f1": 0.7000, "no_idea_f1": 0.7059,
        "group": "Same 30-sample validation",
    },
    {
        "model": "GPT-5 mini",
        "split": "Validation (n=30)", "samples": 30,
        "accuracy": 0.7333, "macro_f1": 0.7249,
        "recommended_f1": 0.8571, "not_recommended_f1": 0.7619, "no_idea_f1": 0.5556,
        "group": "Same 30-sample validation",
    },
    {
        "model": "Hybrid — Preserve no_idea",
        "split": "Validation (n=30, exploratory)", "samples": 30,
        "accuracy": 0.7667, "macro_f1": 0.7678,
        "recommended_f1": 0.9000, "not_recommended_f1": 0.7368, "no_idea_f1": 0.6667,
        "group": "Same 30-sample validation",
    },
    {
        "model": "RAG + Gemini 2.5 Flash",
        "split": "Validation (n=60)", "samples": 60,
        "accuracy": 0.7667, "macro_f1": 0.7333,
        "recommended_f1": 0.8837, "not_recommended_f1": 0.8163, "no_idea_f1": 0.5000,
        "group": "Early LLM validation",
    },
]

TEST_CONFUSION = [
    [853, 30, 117],
    [27, 779, 194],
    [147, 333, 520],
]
GPT30_CONFUSION = [
    [9, 0, 1],
    [0, 8, 2],
    [2, 3, 5],
]
HYBRID30_CONFUSION = [
    [9, 0, 1],
    [0, 7, 3],
    [1, 2, 7],
]

NO_IDEA_TERMS = [
    ("ولی", 2.1702),
    ("معمولی", 4.6242),
    ("بد نیست", 5.7240),
    ("اما", 2.3796),
    ("زیاد", 2.7447),
    ("معمولیه", 5.9592),
    ("بد نبود", 5.9844),
    ("خوبه ولی", 3.0973),
    ("نکردم", 2.8454),
    ("یکم", 2.4011),
]


def _cached_runtime(rag_dir: str):
    return Part3Runtime(rag_dir or None)


@st.cache_resource(show_spinner=False)
def _load_runtime_cached(rag_dir: str):
    return _cached_runtime(rag_dir)


def _format_pct(value: Any) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value) * 100:.2f}%"


def _plot_confusion(matrix: list[list[int]], title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    labels = ["recommended", "not_recommended", "no_idea"]
    ax.set_xticks(range(3), labels=labels, rotation=20, ha="right")
    ax.set_yticks(range(3), labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    threshold = max(max(row) for row in matrix) / 2
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > threshold else "black", fontsize=10)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _render_result(result: dict[str, Any]) -> None:
    status = result.get("status", "classified")
    if status == "out_of_scope":
        st.warning(result.get("message", "This input is outside the classifier's scope."))
        st.caption(f"Router reason: {result.get('route_reason', '—')}")
        return
    if status == "needs_clarification":
        st.info(result.get("message", "Please provide a full customer review."))
        st.caption(f"Router reason: {result.get('route_reason', '—')}")
        return

    label = result.get("label")
    label_display = {
        "recommended": "Recommended",
        "not_recommended": "Not Recommended",
        "no_idea": "No Idea",
    }.get(label, str(label))
    if label == "recommended":
        st.success(f"Prediction: {label_display}")
    elif label == "not_recommended":
        st.error(f"Prediction: {label_display}")
    else:
        st.warning(f"Prediction: {label_display}")

    st.write(result.get("reason", ""))
    metrics = st.columns(4)
    metrics[0].metric("Confidence", str(result.get("confidence", "—")).title())
    metrics[1].metric("Latency", f"{float(result.get('latency_seconds', 0)):.3f} s")
    metrics[2].metric("API called", "Yes" if result.get("api_called") else "No")
    metrics[3].metric("Cache", str(result.get("cache_type") or "—").title())

    detail_cols = st.columns(3)
    detail_cols[0].metric("Prompt tokens", result.get("prompt_tokens", 0))
    detail_cols[1].metric("Completion tokens", result.get("completion_tokens", 0))
    detail_cols[2].metric("Decision source", str(result.get("decision_source", "—")))

    router = result.get("router") or {}
    if router:
        st.caption(
            "Router similarity: "
            f"{router.get('max_similarity', '—')} | "
            f"Threshold: {router.get('router_threshold', '—')} | "
            f"Route: {router.get('route_reason', '—')}"
        )

    weighted_votes = result.get("weighted_votes") or {}
    if weighted_votes:
        st.markdown("**Similarity-weighted neighbor votes**")
        vote_frame = pd.DataFrame(
            {"Class": list(weighted_votes.keys()), "Vote share": list(weighted_votes.values())}
        ).set_index("Class")
        st.bar_chart(vote_frame, y="Vote share", height=190)

    examples = result.get("retrieved_examples") or []
    if examples:
        with st.expander("Retrieved similar reviews", expanded=False):
            evidence = pd.DataFrame(examples)
            evidence = evidence.rename(
                columns={"rank": "Rank", "review": "Review", "label": "Label", "similarity": "Similarity"}
            )
            st.dataframe(evidence, use_container_width=True, hide_index=True)

    if result.get("cache_source_review"):
        st.caption(
            f"Semantic cache source: {result['cache_source_review']} "
            f"(similarity {result.get('cache_similarity')})"
        )


def _render_live_classifier(api_key: str, artifacts_dir: str) -> None:
    st.subheader("Live Recommendation Classifier")
    st.caption(
        "Paste a real customer review. This is a review-classification playground, "
        "not a general-purpose chatbot. The pipeline routes the input, retrieves similar "
        "reviews with E5 + FAISS, and uses the Hybrid GPT-5 mini strategy when needed."
    )

    loaded = bool(st.session_state.get("part3_runtime_loaded", False))
    if not loaded:
        st.info("Load the Part 3 reference bank, FAISS index, and E5 model to start live testing.")
        if st.button("Load Part 3 classifier", type="primary", key="part3_load_runtime"):
            try:
                with st.spinner("Loading E5 model and FAISS reference index..."):
                    runtime = _load_runtime_cached(artifacts_dir or "")
                st.session_state["part3_runtime_loaded"] = True
                st.session_state["part3_runtime_path"] = str(runtime.rag_dir)
                st.success(
                    f"Classifier loaded: {runtime.metadata['reference_rows']:,} reference reviews, "
                    f"Top-K={runtime.top_k}, voting={runtime.voting_method}."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load Part 3 artifacts: {type(exc).__name__}: {exc}")
        return

    try:
        runtime = _load_runtime_cached(st.session_state.get("part3_runtime_path", artifacts_dir or ""))
    except Exception as exc:
        st.session_state["part3_runtime_loaded"] = False
        st.error(f"Runtime could not be restored: {type(exc).__name__}: {exc}")
        return

    meta = runtime.metadata
    status_cols = st.columns(4)
    status_cols[0].metric("Reference reviews", f"{meta['reference_rows']:,}")
    status_cols[1].metric("Embedding", "384 dimensions")
    status_cols[2].metric("Retrieval", f"Top-{meta['top_k']}")
    status_cols[3].metric("LLM", "GPT-5 mini")

    if not api_key:
        st.warning(
            "QBC13 API key is not configured. Out-of-scope routing, retrieval, and "
            "no_idea-preservation can still work; GPT-5 mini calls require the key."
        )

    if "part3_chat_history" not in st.session_state:
        st.session_state["part3_chat_history"] = []

    with st.form("part3_live_review_form", clear_on_submit=True):
        review_text = st.text_area(
            "Customer review",
            placeholder="مثلاً: کیفیت محصول خوبه ولی نسبت به قیمتش انتظار بیشتری داشتم",
            height=110,
        )
        use_cache = st.checkbox("Enable exact + semantic cache", value=True)
        submitted = st.form_submit_button("Classify review", type="primary")

    if submitted:
        if not review_text.strip():
            st.warning("Please enter a customer review first.")
        else:
            with st.spinner("Running Query Router → E5/FAISS → Hybrid classifier..."):
                try:
                    result = runtime.classify_review_request(
                        review_text,
                        api_key=api_key,
                        use_cache=use_cache,
                    )
                    st.session_state["part3_chat_history"].append(
                        {"review": review_text, "result": result}
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Classification failed: {type(exc).__name__}: {exc}")

    if st.session_state["part3_chat_history"]:
        top = st.columns([1, 5])
        if top[0].button("Clear chat", key="part3_clear_chat"):
            st.session_state["part3_chat_history"] = []
            st.rerun()
        for item in st.session_state["part3_chat_history"][-12:]:
            with st.chat_message("user"):
                st.write(item["review"])
            with st.chat_message("assistant"):
                _render_result(item["result"])


def _render_experiments(artifacts_dir: str = "") -> None:
    st.subheader("Experiments & Model Results")
    st.caption(
        "Results are grouped by their original split and sample size. Do not treat "
        "30-sample exploratory validation as directly comparable to the 3,000-sample test."
    )
    frame = pd.DataFrame(RESULTS)

    retrieval_test = frame[frame["group"] == "Retrieval test"].copy()
    if not retrieval_test.empty:
        st.markdown("#### Retrieval-only test comparison")
        best_test = retrieval_test.sort_values("macro_f1", ascending=False).iloc[0]
        cards = st.columns(3)
        cards[0].metric("Best retrieval Macro F1", _format_pct(best_test["macro_f1"]))
        cards[1].metric("Accuracy", _format_pct(best_test["accuracy"]))
        cards[2].metric("No Idea F1", _format_pct(best_test["no_idea_f1"]))
        chart = retrieval_test.set_index("model")[["macro_f1", "no_idea_f1"]]
        st.bar_chart(chart, height=280)

    st.markdown("#### Same 30-sample validation set")
    small_val = frame[frame["group"] == "Same 30-sample validation"].copy()
    if not small_val.empty:
        st.bar_chart(
            small_val.set_index("model")[["macro_f1", "recommended_f1", "not_recommended_f1", "no_idea_f1"]],
            height=300,
        )
        st.caption(
            "Hybrid preserve no_idea: 23 simulated GPT calls out of 30, "
            "equivalent to a potential 23.33% API-call reduction versus GPT-only. "
            "This was an exploratory strategy simulation, not a production-scale evaluation."
        )

    st.markdown("#### Validation retrieval experiments")
    val_900 = frame[frame["group"] == "Retrieval validation"].copy()
    if not val_900.empty:
        st.bar_chart(val_900.set_index("model")[["macro_f1", "no_idea_f1"]], height=230)

    st.markdown("#### Full experiment snapshot")
    view = frame[["model", "split", "samples", "accuracy", "macro_f1", "recommended_f1", "not_recommended_f1", "no_idea_f1"]].copy()
    for col in ["accuracy", "macro_f1", "recommended_f1", "not_recommended_f1", "no_idea_f1"]:
        view[col] = view[col].map(lambda x: "—" if pd.isna(x) else f"{x * 100:.2f}%")
    st.dataframe(view, use_container_width=True, hide_index=True)

    st.markdown("#### Confusion matrices")
    matrix_choice = st.selectbox(
        "Select evaluation",
        ["FAISS Top-15 — Test (3,000)", "GPT-5 mini — Validation (30)", "Hybrid — Validation (30)"],
        key="part3_confusion_choice",
    )
    matrices = {
        "FAISS Top-15 — Test (3,000)": TEST_CONFUSION,
        "GPT-5 mini — Validation (30)": GPT30_CONFUSION,
        "Hybrid — Validation (30)": HYBRID30_CONFUSION,
    }
    _plot_confusion(matrices[matrix_choice], matrix_choice)

    st.markdown("#### GPT-5 mini validation cost and latency — 30 reviews")
    usage_cols = st.columns(4)
    usage_cols[0].metric("Average latency", "2.35 s")
    usage_cols[1].metric("Prompt tokens", "31,534")
    usage_cols[2].metric("Completion tokens", "2,520")
    usage_cols[3].metric("Hybrid simulated API calls", "23 / 30", "23.33% reduction")

    st.markdown("#### Model agreement analysis — 30 validation reviews")
    agreement_cols = st.columns(4)
    agreement_cols[0].metric("Agreement", "23 / 30", "76.7%")
    agreement_cols[1].metric("Disagreement", "7 / 30")
    agreement_cols[2].metric("Both correct", "20")
    agreement_cols[3].metric("Both incorrect", "5")
    agreement_detail = pd.DataFrame(
        {"Cases": [20, 3, 2, 5]},
        index=["Both correct", "Only RAG correct", "Only GPT correct", "Both incorrect"],
    )
    st.bar_chart(agreement_detail, y="Cases", height=210)

    st.markdown("#### Failure analysis examples")
    error_examples = [
        ("فیلتر تازه نصب کردم و هنوز نمی تونم نظری در رابطه با آن بدهم", "not_recommended", "no_idea", "Insufficient usage experience was interpreted differently by the reference label and model."),
        ("از حد انتظارم بهتر بود", "no_idea", "recommended", "A short positive sentence does not necessarily mean a clear purchase recommendation."),
        ("خوب کیفیت خوب ولی بیرون ارزان تر می باشد", "not_recommended", "no_idea", "Positive quality wording conflicts with a negative price comparison."),
        ("کیفیت خوب کیفیت خوبی داره اما اندازش خیلی کوچیکه", "recommended", "no_idea", "A mixed review was classified as neutral despite the original recommended label."),
        ("پاپیون من دوست نداشتم. قشنگ نبود", "no_idea", "not_recommended", "A clear dislike was interpreted as a negative recommendation, while the dataset label was neutral."),
    ]
    with st.expander("Inspect representative incorrect predictions", expanded=False):
        for review, truth, prediction, explanation in error_examples:
            st.markdown(f"**Review:** {review}")
            st.caption(f"True: {truth}  |  Predicted: {prediction}")
            st.write(explanation)
            st.divider()

    st.markdown("#### Distinctive language in the no_idea class")
    terms = pd.DataFrame(NO_IDEA_TERMS, columns=["Term", "Lift"])
    st.bar_chart(terms.set_index("Term"), y="Lift", height=270)
    st.caption(
        "Lift is a relative-frequency contrast from the 60,000-review reference bank. "
        "Terms such as ولی and اما are not standalone classification rules."
    )
    _render_saved_artifacts(artifacts_dir)



def _render_saved_artifacts(artifacts_dir: str) -> None:
    """Show actual run artifacts when the user's Part 3 output folder is available."""
    try:
        rag_dir = discover_rag_dir(artifacts_dir or None)
    except Exception:
        st.info("Part 3 output artifacts were not found from the configured path. The historical experiment snapshot above is still available.")
        return

    v2_dir = rag_dir / "v2_gpt5mini"
    st.markdown("#### Saved results from the current Part 3 artifact directory")
    st.caption(f"Artifact directory: {rag_dir}")
    shown_any = False

    test_comparison_path = v2_dir / "retrieval_test" / "test_comparison.csv"
    if test_comparison_path.is_file():
        try:
            test_frame = pd.read_csv(test_comparison_path)
            if {"model", "macro_f1"}.issubset(test_frame.columns):
                st.markdown("**Saved retrieval test comparison**")
                plot_cols = [c for c in ["macro_f1", "accuracy", "no_idea_f1"] if c in test_frame.columns]
                chart = test_frame.set_index("model")[plot_cols].astype(float)
                st.bar_chart(chart, height=240)
                shown_any = True
        except Exception as exc:
            st.warning(f"Could not read retrieval test comparison: {exc}")

    hybrid_path = v2_dir / "hybrid_evaluation" / "hybrid_comparison.csv"
    if hybrid_path.is_file():
        try:
            hybrid_frame = pd.read_csv(hybrid_path)
            if {"strategy", "macro_f1"}.issubset(hybrid_frame.columns):
                st.markdown("**Saved Hybrid strategy comparison**")
                plot_cols = [c for c in ["macro_f1", "accuracy", "no_idea_f1"] if c in hybrid_frame.columns]
                chart = hybrid_frame.set_index("strategy")[plot_cols].astype(float)
                st.bar_chart(chart, height=260)
                shown_any = True
        except Exception as exc:
            st.warning(f"Could not read Hybrid comparison: {exc}")

    validation_dir = v2_dir / "validation_evaluation"
    metric_files = sorted(validation_dir.glob("metrics_*.json"), key=lambda path: path.stat().st_mtime) if validation_dir.is_dir() else []
    if metric_files:
        try:
            metrics = json.loads(metric_files[-1].read_text(encoding="utf-8"))
            st.markdown("**Latest GPT validation run**")
            cols = st.columns(4)
            cols[0].metric("Completed samples", f"{metrics.get('successful_samples', 0)} / {metrics.get('requested_samples', 0)}")
            cols[1].metric("Average latency", f"{float(metrics.get('average_latency', 0)):.2f} s")
            cols[2].metric("Prompt tokens", f"{int(metrics.get('total_prompt_tokens', 0)):,}")
            cols[3].metric("Completion tokens", f"{int(metrics.get('total_completion_tokens', 0)):,}")
            shown_any = True
        except Exception as exc:
            st.warning(f"Could not read latest validation metrics: {exc}")

    optimization_path = v2_dir / "retrieval_optimization.csv"
    if optimization_path.is_file():
        try:
            optimization = pd.read_csv(optimization_path)
            if {"k", "voting_method", "macro_f1"}.issubset(optimization.columns):
                st.markdown("**Saved retrieval tuning experiments**")
                optimization = optimization.copy()
                optimization["configuration"] = (
                    "K=" + optimization["k"].astype(str) + " / " + optimization["voting_method"].astype(str)
                )
                st.bar_chart(optimization.set_index("configuration")[["macro_f1", "no_idea_f1"]], height=260)
                shown_any = True
        except Exception as exc:
            st.warning(f"Could not read retrieval optimization results: {exc}")

    if not shown_any:
        st.info("No saved comparison CSV/JSON files were found yet. Run the corresponding evaluation cells in the Part 3 notebook to populate this section.")

def _render_router_cache(runtime: Part3Runtime | None) -> None:
    st.subheader("Query Router & Cache Monitoring")
    st.markdown(
        "The router accepts review-like text, rejects clear out-of-scope requests, "
        "and asks for clarification on ambiguous question-like inputs. Exact and semantic "
        "cache entries are scoped to the current model/prompt/retrieval configuration."
    )
    cols = st.columns(3)
    cols[0].metric("Offline router checks", "5 / 5", "Synthetic sanity checks")
    cols[1].metric("Exact cache self-test", "Passed")
    cols[2].metric("Semantic cache self-test", "Passed")

    st.markdown("#### Current configuration from the latest notebook run")
    config_cols = st.columns(3)
    config_cols[0].metric("Router threshold", "0.78")
    config_cols[1].metric("Ambiguity margin", "0.05")
    config_cols[2].metric("Semantic cache threshold", "0.985")

    st.warning(
        "The notebook's real API smoke test was disabled (RUN_SMOKE_TEST=False). "
        "The 5/5 router checks and cache self-tests are offline/synthetic checks, "
        "not a formal router benchmark or measured cache hit-rate experiment."
    )

    if runtime is None:
        st.info("Load the Part 3 classifier in the Live Classifier tab to view the local SQLite cache counters.")
        return

    try:
        stats = runtime.get_cache_stats()
    except Exception as exc:
        st.error(f"Could not read cache statistics: {type(exc).__name__}: {exc}")
        return

    st.markdown("#### Live cache statistics")
    metrics = stats.get("runtime_metrics", {})
    exact_hits = metrics.get("exact_cache_hits", 0)
    semantic_hits = metrics.get("semantic_cache_hits", 0)
    misses = metrics.get("cache_misses", 0)
    calls_saved = metrics.get("api_calls_saved", 0)
    calls_made = metrics.get("api_calls_made", 0)
    router_oos = metrics.get("router_out_of_scope", 0)
    clarifications = metrics.get("router_clarifications", 0)

    live_cols = st.columns(4)
    live_cols[0].metric("Cached reviews", f"{stats['total_cached_reviews']:,}")
    live_cols[1].metric("Exact cache hits", f"{exact_hits:,}")
    live_cols[2].metric("Semantic cache hits", f"{semantic_hits:,}")
    live_cols[3].metric("Cache hit rate", _format_pct(stats.get("cache_hit_rate_pct", None) / 100 if stats.get("cache_hit_rate_pct") is not None else None))

    second_cols = st.columns(4)
    second_cols[0].metric("Cache misses", f"{misses:,}")
    second_cols[1].metric("API calls saved", f"{calls_saved:,}")
    second_cols[2].metric("API calls made", f"{calls_made:,}")
    second_cols[3].metric("Router rejects / clarifications", f"{router_oos:,} / {clarifications:,}")

    if exact_hits + semantic_hits + misses:
        st.bar_chart(
            pd.DataFrame(
                {"Requests": [exact_hits, semantic_hits, misses]},
                index=["Exact hit", "Semantic hit", "Cache miss"],
            ),
            height=220,
        )
    st.caption(f"SQLite cache: {stats['cache_database']}")



def _render_team_alternative_approaches() -> None:
    """Show the team's alternative Part 3 paths without replacing our selected model."""
    st.subheader("Team Alternative Part 3 Approaches")
    st.caption(
        "These results were supplied from separate team experiments. They are displayed "
        "for methodology comparison only and do not replace the E5 + FAISS + GPT-5 mini "
        "Hybrid model used by the Live Classifier."
    )

    st.markdown("### Our selected model — kept as the active Part 3 model")
    selected_cols = st.columns(3)
    selected_cols[0].metric("Macro F1", "76.78%", "Exploratory validation")
    selected_cols[1].metric("Accuracy", "76.67%")
    selected_cols[2].metric("Evaluation size", "30 reviews")
    st.success(
        "The active Live Classifier remains our own E5 + FAISS + GPT-5 mini Hybrid "
        "strategy (Hybrid preserve no_idea). The alternative team approaches below are "
        "reported separately and are not loaded into the live prediction pipeline."
    )

    st.divider()
    st.markdown("### Alternative A — Incremental Linear SVM")
    st.caption(
        "Source: final_metrics_summary.json. The supplied metadata names the artifact "
        "final_incremental_linear_svm.joblib. Feature-extraction details are not included "
        "in that JSON file, so this dashboard does not infer them."
    )
    svm_cols = st.columns(4)
    svm_cols[0].metric("Test Macro F1", "71.41%")
    svm_cols[1].metric("Test Accuracy", "87.62%")
    svm_cols[2].metric("Test Weighted F1", "87.86%")
    svm_cols[3].metric("Validation Macro F1", "71.12%")

    svm_class_f1 = pd.Series(
        {
            "Recommended": 0.944475,
            "Not recommended": 0.718044,
            "No idea": 0.479644,
        },
        name="F1",
    )
    st.markdown("**Per-class F1 — full test split (n = 570,991)**")
    st.bar_chart(svm_class_f1, height=230)
    split_cols = st.columns(3)
    split_cols[0].metric("Train rows", "4,176,568")
    split_cols[1].metric("Validation rows", "511,349")
    split_cols[2].metric("Test rows", "570,991")
    st.caption("Alpha selected on validation: 0.000003. Test metrics are from the supplied final_metrics_summary.json.")

    st.divider()
    st.markdown("### Alternative B — Rate + E5/FAISS RAG + GPT-4.1 mini")
    st.caption(
        "Source: part3_final(1).ipynb. This team approach first maps the review's numeric "
        "rate to a recommendation class using a mapping learned from the training split; "
        "when a usable rate is unavailable, it falls back to class-specific E5/FAISS "
        "retrieval and GPT-5 mini."
    )
    rate_cols = st.columns(4)
    rate_cols[0].metric("Macro F1", "71.44%")
    rate_cols[1].metric("Accuracy", "79.73%")
    rate_cols[2].metric("Validation sample", "3,000")
    rate_cols[3].metric("Rate-based predictions", "2,669 / 3,000")

    rate_class_f1 = pd.Series(
        {
            "Recommended": 0.88,
            "Not recommended": 0.80,
            "No idea": 0.46,
        },
        name="F1",
    )
    st.markdown("**Per-class F1 — 3,000-sample validation experiment**")
    st.bar_chart(rate_class_f1, height=230)

    method_cols = st.columns(3)
    method_cols[0].metric("RAG + GPT predictions", "331")
    method_cols[1].metric("Rate mapping coverage", "89.0%")
    method_cols[2].metric("Invalid responses", "0")

    st.markdown("**Confusion matrix — Rate + RAG experiment**")
    rate_rag_cm = [
        [1859, 22, 387],
        [12, 290, 52],
        [79, 56, 243],
    ]
    _plot_confusion(rate_rag_cm, "Team Rate + RAG — Validation (n=3,000)")

    st.markdown("**Method details from the notebook**")
    detail_cols = st.columns(2)
    with detail_cols[0]:
        st.markdown(
            "- Cleaned dataset after duplicate/conflict handling: **3,920,399** rows\n"
            "- Train / validation / test: **3,136,319 / 392,040 / 392,040**\n"
            "- Embedding model: **intfloat/multilingual-e5-small**\n"
            "- Separate FAISS IVF-PQ index for each class"
        )
    with detail_cols[1]:
        st.markdown(
            "- IVF-PQ: **nlist=256, M=48, nbits=8, nprobe=32**\n"
            "- Up to **50,000** train vectors per class used to train each index\n"
            "- Retrieve **3 examples per class**, then provide class examples to GPT-4.1 mini\n"
            "- Rate-to-label mapping learned using the training split\n"
            "- 1–2 → not_recommended; >2–3 → no_idea; >3–4 and >4–5 → recommended"
        )

    st.warning(
        "Do not rank these scores as a direct head-to-head benchmark: the Incremental "
        "Linear SVM uses a 570,991-row test split, Rate + RAG uses a 3,000-row validation "
        "sample, and our selected Hybrid score comes from a 30-row exploratory validation. "
        "A fair comparison requires the same held-out sample IDs and identical label handling."
    )

def _render_methodology() -> None:
    st.subheader("Methodology & Experiment Journey")
    steps = [
        ("01 — Reference bank", "Built a balanced reference bank of 60,000 reviews: 20,000 per class. The exact-text audit reported 60,000 unique texts and zero conflicting exact-text duplicates."),
        ("02 — Embeddings", "Encoded reviews with intfloat/multilingual-e5-small, producing normalized 384-dimensional vectors. Query and passage prefixes were used in the embedding pipeline."),
        ("03 — Vector retrieval", "Indexed 60,000 vectors in FAISS using inner-product similarity. The retrieval tuning tested K values 3, 5, 7, 9, 11 and 15 with majority and similarity-weighted voting."),
        ("04 — GPT-5 mini", "Provided the review, retrieved examples, similarity scores, class votes and retrieval-only prediction to GPT-5 mini. Up to five retrieved examples were included in the prompt."),
        ("05 — Hybrid decision", "The exploratory hybrid strategy preserved retrieval predictions for no_idea and used GPT-5 mini for the other retrieval classes. It achieved Macro F1 76.78% on 30 validation samples; this is exploratory, not a final generalization estimate."),
        ("06 — Query router", "Added explicit pattern checks plus nearest-neighbor similarity routing: in-scope, out-of-scope, or needs-clarification. The latest notebook recorded five synthetic sanity checks passing."),
        ("07 — Exact + semantic cache", "Stored accepted review classifications in SQLite. Semantic reuse required similarity at least 0.985, high confidence, matching retrieval label, and matching negation signature."),
    ]
    for title, description in steps:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(description)

    st.markdown("#### Reference-bank distribution")
    st.bar_chart(
        pd.DataFrame({"Reference reviews": [20000, 20000, 20000]}, index=list(LABELS_DISPLAY.values())),
        height=220,
    )
    st.markdown("#### Important evaluation limitations")
    st.markdown(
        "- The 30-sample GPT/Hybrid comparison is exploratory and too small to establish a stable final score.\n"
        "- The 3,000-sample retrieval test is a stronger estimate for retrieval-only models, but it does not evaluate the GPT Hybrid pipeline.\n"
        "- The 900-sample class-normalized result is from a separate run; compare it only after confirming identical split IDs and preprocessing.\n"
        "- Router checks were synthetic sanity tests. A labeled out-of-scope benchmark is still needed.\n"
        "- Cache hit rate and API savings must be measured from real repeated requests; unit tests alone do not prove production savings."
    )


LABELS_DISPLAY = {
    "recommended": "Recommended",
    "not_recommended": "Not Recommended",
    "no_idea": "No Idea",
}


def render_part3_dashboard(api_key: str = "", artifacts_dir: str = "") -> None:
    st.header("Part 3 — Recommendation Status Prediction")
    st.caption(
        "E5 + FAISS + GPT-5 mini Hybrid classifier, with Query Router and Exact/Semantic Cache. "
        "The existing Part 2 product-search and analytics dashboard remains unchanged."
    )

    live_tab, results_tab, team_tab, router_tab, methodology_tab = st.tabs(
        ["Live Classifier", "Our Experiments & Results", "Team Alternative Approaches", "Router & Cache", "Methodology"]
    )
    with live_tab:
        _render_live_classifier(api_key, artifacts_dir)
    with results_tab:
        _render_experiments(artifacts_dir)
    with team_tab:
        _render_team_alternative_approaches()
    with router_tab:
        runtime = None
        if st.session_state.get("part3_runtime_loaded"):
            try:
                runtime = _load_runtime_cached(
                    st.session_state.get("part3_runtime_path", artifacts_dir or "")
                )
            except Exception:
                runtime = None
        _render_router_cache(runtime)
    with methodology_tab:
        _render_methodology()
