"""Streamlit UI: streamlit run app.py"""
import os
import sqlite3
import time
from pathlib import Path
import pandas as pd
import streamlit as st
from src import config
from src.analytics import answer, compare, manager
from src.product_search import ProductSearchEngine
from src import evaluation

st.set_page_config(page_title="Digikala Shopping Assistant", layout="wide")
st.title("🛒 Digikala AI — Integrated Project Dashboard")

with st.sidebar:
    st.header("Settings")
    db_path = Path(st.text_input("Database path", str(config.ASSISTANT_DB)))
    use_llm = st.checkbox("Enable LLM", True)
    judge_enabled = st.checkbox(
        "Enable automatic answer evaluation",
        value=True,
        disabled=not use_llm,
        help="Compares the generated answer with the retrieved customer reviews.",
    )
    provider = st.radio(
        "Model provider",
        ["Local (Ollama)", "Cloud (QBC13 API)"],
        disabled=not use_llm,
    )
    part3_api_key = os.getenv("QBC13_API_KEY", "")
    if provider == "Cloud (QBC13 API)" and use_llm:
        from src.model_cloud import AVAILABLE_MODELS, DEFAULT_MODEL, configure
        saved_key = ""
        try:
            saved_key = st.secrets.get("QBC13_API_KEY", "")
        except Exception:
            pass
        saved_key = saved_key or os.getenv("QBC13_API_KEY", "") or st.session_state.get("part3_qbc13_api_key", "")
        api_key = st.text_input(
            "QBC13 API Key", value=saved_key, type="password",
            help="Do not put your API key in source code or Git.",
        )
        part3_api_key = api_key
        cloud_model = st.selectbox(
            "Cloud model", AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(DEFAULT_MODEL),
        )
        configure(api_key, cloud_model)
        st.caption("API: https://193.93.169.12/v1")
        if st.button("Test cloud connection"):
            try:
                from src.model_cloud import test_connection
                st.success(test_connection())
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
    else:
        st.caption(f"Local model: {os.getenv('SHOP_MODEL', 'qwen3.5:4b')}")
        st.caption(f"Embedding model: {os.getenv('SHOP_EMBEDDING_MODEL', 'intfloat/multilingual-e5-small')}")
        part3_api_key = st.text_input(
            "QBC13 API Key (Part 3 GPT-5 mini)",
            value=part3_api_key,
            type="password",
            help="Used only for the Part 3 live review classifier. Never commit this key.",
            key="part3_qbc13_api_key",
        )
    part3_artifacts_dir = st.text_input(
        "Part 3 RAG artifacts directory",
        value=os.getenv("PART3_RAG_DIR", ""),
        help="Optional. Leave blank for automatic discovery of part3/outputs/rag.",
        key="part3_artifacts_dir",
    )
    st.subheader("API pricing")
    input_price_per_million = st.number_input(
        "Input price per 1M tokens (USD)",
        min_value=0.0, value=0.0, step=0.1,
        help="Enter the model/provider price. Zero means unknown. New rates apply to future queries.",
    )
    output_price_per_million = st.number_input(
        "Output price per 1M tokens (USD)",
        min_value=0.0, value=0.0, step=0.1,
        help="Enter the model/provider price. Zero means unknown. New rates apply to future queries.",
    )
    if st.button("Build demo database from demo/"):
        from src.assistant import build
        db_path.parent.mkdir(parents=True, exist_ok=True)
        build(db_path, "demo/products.csv", "demo/comments.csv")
        st.success("Demo database created.")

db_available = db_path.is_file()
if not db_available:
    st.warning(
        "Part 2 database was not found. Part 1 EDA and Part 3 classifier/results remain available; "
        "Part 2 product search, Q&A, comparison, and category analytics require the database."
    )

def get_engine(path):
    return ProductSearchEngine(path)

def get_conn():
    return sqlite3.connect(str(db_path))


DISPLAY_COLUMN_NAMES = {
    "review_id": "Review ID", "id": "ID", "pid": "Product ID",
    "quote": "Review text", "status": "Recommendation status",
    "title": "Review title", "body": "Review body",
    "advantages": "Advantages", "disadvantages": "Disadvantages",
    "aspect_topics": "Aspect topics", "aspect_phrases": "Aspect phrases",
    "معیار": "Metric", "محصولات برتر": "Top products", "مقدار": "Value",
    "پوشش": "Vote coverage", "product_id": "Product ID",
    "مزایای پرتکرار ثبت‌شده": "Frequently mentioned pros",
    "معایب پرتکرار ثبت‌شده": "Frequently mentioned cons",
    "title_display": "Product name", "reviews": "Reviews",
    "yes": "Positive votes", "votes": "Explicit votes",
    "negative_votes": "Negative votes", "positive_vote_rate_pct": "Recommendation rate (%)",
    "brand": "Brand", "products": "Products", "rating": "Catalog rating",
    "rating_count": "Rating count", "price": "Price",
    "category1": "Category 1", "category2": "Category 2",
    "Category1": "Category 1", "Category2": "Category 2",
    "title_fa_clean": "Product name", "Brand": "Brand", "Price": "Price",
    "Rate": "Catalog rating", "Rate_cnt": "Rating count",
    "bayesian_score": "Bayesian score", "bm25_score": "BM25 score",
    "relevance_score": "Relevance score", "quality_score": "Quality score",
    "hybrid_score": "Hybrid score", "Price_toman": "Price (Toman)",
}


def display_frame(data):
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    return frame.rename(columns=DISPLAY_COLUMN_NAMES)


def show_evidence(items):
    if not items:
        st.info("No supporting evidence was found.")
        return
    frame = pd.DataFrame(items).copy()
    frame.insert(0, "Evidence", [f"Review {i}" for i in range(1, len(frame) + 1)])
    st.dataframe(display_frame(frame), use_container_width=True, hide_index=True)
    st.caption("Review ID is the database record identifier, not the product ID.")

def get_model_module():
    if provider == "Cloud (QBC13 API)":
        from src import model_cloud
        return model_cloud
    from src import model
    return model

def llm_call(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        errors = st.session_state.setdefault("last_llm_errors", [])
        errors.append(f"{type(exc).__name__}: {exc}")
        st.warning(f"LLM unavailable; showing the structured result ({type(exc).__name__}: {exc}).")
        return None


def get_usage(model_module):
    if model_module is None:
        return None
    try:
        return model_module.get_last_usage()
    except (AttributeError, TypeError):
        return None


def record_qa(
    query, started_at, model_module, out=None, error=None,
    usage_override=None, judge_result=None,
):
    latency_ms = (time.perf_counter() - started_at) * 1000
    usage = usage_override if usage_override is not None else get_usage(model_module)
    input_tokens = usage.get("input_tokens") if usage else None
    output_tokens = usage.get("output_tokens") if usage else None
    active_provider = provider if use_llm else "No LLM"
    active_model = (
        cloud_model if use_llm and provider == "Cloud (QBC13 API)"
        else os.getenv("SHOP_MODEL", "qwen3.5:4b") if use_llm
        else None
    )
    cloud_cost = None
    if (
        active_provider == "Cloud (QBC13 API)"
        and input_tokens is not None and output_tokens is not None
        and (input_price_per_million > 0 or output_price_per_million > 0)
    ):
        cloud_cost = (
            input_tokens * input_price_per_million
            + output_tokens * output_price_per_million
        ) / 1_000_000
    elif active_provider != "Cloud (QBC13 API)":
        cloud_cost = 0.0

    evidence_count = len(out.get("شواهد", [])) if isinstance(out, dict) else None
    no_evidence = isinstance(out, dict) and out.get("روش بازیابی") == "no_evidence"
    llm_errors = st.session_state.get("last_llm_errors", [])
    reasons = [reason for reason in (error, *llm_errors, "No supporting evidence retrieved" if no_evidence else None) if reason]
    success = not reasons
    query_id = evaluation.log_query(
        query,
        operation="qa",
        provider=active_provider,
        model=active_model,
        success=success,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        api_cost_usd=cloud_cost,
        evidence_count=evidence_count,
        failure_reason=" | ".join(reasons) if reasons else None,
        judge_result=judge_result,
    )
    return query_id


evaluation.init_db()

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🔍 Product Search", "💬 Product Q&A", "⚖️ Product Comparison",
    "📊 Category Insights", "📈 System Evaluation", "🧠 Part 3 Classifier",
    "📚 Part 1 — Data Overview"
])

with tab1:
    q = st.text_input("Describe what you are looking for", "یک کیف برای استفاده روزمره زیر ۲ میلیون که خریدارها راضی باشند")
    relax = st.checkbox("Relax filters if no results are found", True)
    if st.button("Search", disabled=not db_available) and q:
        engine = get_engine(db_path)
        try:
            df = engine.search(q, relax=relax)
            st.caption("Parsed search filters:")
            st.json(df.attrs.get("filters", {}), expanded=False)
            st.dataframe(display_frame(df), use_container_width=True)
        finally:
            engine.close()

with tab2:
    pid = st.text_input("Product ID", key="qa_pid")
    question = st.text_input("Question", "ایرادهای پرتکرار این محصول چیست؟")
    if st.button("Generate answer", key="run_qa", disabled=not db_available) and pid and question:
        started_at = time.perf_counter()
        st.session_state["last_llm_errors"] = []
        conn = get_conn()
        model_module = None
        usage_parts = []
        judge_result = None
        try:
            if use_llm:
                model_module = get_model_module()
                try:
                    model_module.reset_usage()
                except AttributeError:
                    pass
                processed = llm_call(model_module.plan, question) or question
            else:
                processed = question

            out = answer(conn, pid, processed)

            if use_llm:
                generated = llm_call(model_module.generate_answer, question, dict(out))
                if generated:
                    out = generated
                    generation_usage = get_usage(model_module)
                    if generation_usage:
                        usage_parts.append(generation_usage)

                    if judge_enabled:
                        answer_text = out.get("پاسخ") or out.get("generation") or ""
                        try:
                            judge_result = model_module.judge_answer(
                                question, answer_text, dict(out)
                            )
                        except Exception as judge_exc:
                            judge_error = f"Judge {type(judge_exc).__name__}: {judge_exc}"
                            st.session_state.setdefault("last_llm_errors", []).append(judge_error)
                            judge_result = {
                                "error": f"{type(judge_exc).__name__}: {judge_exc}",
                                "verdict": "unavailable",
                            }
                        judge_usage = get_usage(model_module)
                        if judge_usage:
                            usage_parts.append(judge_usage)
                        out["ارزیابی خودکار"] = judge_result

            total_usage = None
            if usage_parts:
                total_usage = {
                    "input_tokens": sum(item.get("input_tokens", 0) for item in usage_parts),
                    "output_tokens": sum(item.get("output_tokens", 0) for item in usage_parts),
                }

            query_id = record_qa(
                question, started_at, model_module, out=out,
                usage_override=total_usage, judge_result=judge_result,
            )
            st.session_state["last_qa_result"] = {
                "query_id": query_id,
                "question": question,
                "output": out,
            }
        except Exception as exc:
            query_id = record_qa(
                question, started_at, model_module,
                error=f"{type(exc).__name__}: {exc}",
                judge_result=judge_result,
            )
            st.session_state["last_qa_result"] = {
                "query_id": query_id,
                "question": question,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            conn.close()

    last_qa = st.session_state.get("last_qa_result")
    if last_qa:
        if last_qa.get("error"):
            st.error(last_qa["error"])
        else:
            out = last_qa["output"]
            st.subheader("Generated answer")
            st.write(out.get("پاسخ") or out.get("answer") or "")

            judge = out.get("ارزیابی خودکار")
            if judge:
                st.divider()
                st.subheader("LLM Judge Evaluation")
                if judge.get("error"):
                    st.warning(f"Judge evaluation failed: {judge['error']}")
                else:
                    judge_cols = st.columns(4)
                    judge_cols[0].metric(
                        "Overall score",
                        f"{judge.get('overall_score', '—')} / 5",
                    )
                    judge_cols[1].metric(
                        "Evidence groundedness",
                        f"{judge.get('groundedness_pct', '—')}%",
                    )
                    judge_cols[2].metric(
                        "Relevance",
                        f"{judge.get('relevance_score', '—')} / 5",
                    )
                    judge_cols[3].metric(
                        "Completeness",
                        f"{judge.get('completeness_score', '—')} / 5",
                    )
                    verdict = judge.get("verdict", "partial")
                    if verdict == "pass":
                        st.success("Verdict: Supported by evidence")
                    elif verdict == "fail":
                        st.error("Verdict: Insufficiently supported by evidence")
                    else:
                        st.warning("Verdict: Partially supported by evidence")
                    if judge.get("feedback"):
                        st.write(judge["feedback"])
                    supported = judge.get("supported_claims") or []
                    unsupported = judge.get("unsupported_claims") or []
                    if supported:
                        with st.expander("Supported claims"):
                            for claim in supported:
                                st.write(f"- {claim}")
                    if unsupported:
                        with st.expander("Unsupported claims"):
                            for claim in unsupported:
                                st.write(f"- {claim}")

            st.subheader("Retrieved supporting reviews")
            show_evidence(out.get("شواهد", []))
            with st.expander("Full response data"):
                st.json(out, expanded=False)

            st.divider()
            st.subheader("Human Evaluation")
            st.caption("Rate answer quality from 1 (poor) to 5 (excellent). For Grounded Claim Ratio, enter the number of verifiable claims and how many are supported by the retrieved evidence.")
            with st.form(f"human_eval_{last_qa['query_id']}"):
                answer_quality = st.slider("Answer quality (1–5)", 1, 5, 3)
                total_claims = st.number_input(
                    "Total verifiable claims in the answer",
                    min_value=0, max_value=1000, value=0, step=1,
                )
                grounded_claims = st.number_input(
                    "Claims supported by the evidence",
                    min_value=0, max_value=1000, value=0, step=1,
                )
                submitted = st.form_submit_button("Submit evaluation")
                if submitted:
                    if grounded_claims > total_claims:
                        st.error("Supported claims cannot exceed the total number of claims.")
                    else:
                        evaluation.save_human_evaluation(
                            last_qa["query_id"],
                            answer_quality=answer_quality,
                            total_claims=int(total_claims),
                            grounded_claims=int(grounded_claims),
                        )
                        st.success("Evaluation saved.")

with tab3:
    ids = st.text_input("Product IDs (comma-separated)", key="cmp_ids")
    if st.button("Compare products", disabled=not db_available) and ids:
        conn = get_conn()
        try:
            out = compare(conn, [i.strip() for i in ids.split(",") if i.strip()])
            if use_llm:
                generated = llm_call(get_model_module().generate_comparison, dict(out))
                if generated:
                    out = generated
                    if isinstance(out.get("generation"), str):
                        st.subheader("AI-generated comparison summary")
                        st.write(out["generation"])
            st.subheader("Comparison metrics")
            st.dataframe(display_frame(pd.DataFrame(out["مقایسه معیارها"]).astype(str)), use_container_width=True)
            st.subheader("Recorded pros and cons")
            st.dataframe(display_frame(pd.DataFrame(out["شواهد مزایا و معایب"]).astype(str)), use_container_width=True)
            st.info(out["استنتاج"])
            with st.expander("Full response data"):
                st.json(out, expanded=False)
        except Exception as exc:
            st.error(str(exc))
        finally:
            conn.close()

with tab4:
    cat = st.text_input("Category name", "کیف و کوله")
    minr = st.number_input("Minimum reviews per product", 1, 10000, 20)
    if st.button("Analyze category", disabled=not db_available) and cat:
        conn = get_conn()
        try:
            out = manager(conn, cat, int(minr))
            if use_llm:
                generated = llm_call(get_model_module().generate_manager_report, dict(out))
                if generated:
                    out = generated
                    if isinstance(out.get("generation"), str):
                        st.subheader("AI-generated category report")
                        st.write(out["generation"])
            cov = out["پوشش"]
            cols = st.columns(4)
            cols[0].metric("Products", cov.get("products"))
            cols[1].metric("Reviews", cov.get("reviews"))
            cols[2].metric("Explicit votes", cov.get("votes"))
            cols[3].metric("Recommendation rate (%)", cov.get("positive_vote_rate_pct"))
            st.subheader("Most frequent complaints")
            st.dataframe(display_frame(pd.DataFrame(out["شکایت‌ها در فیلد معایب"])), use_container_width=True)
            st.subheader("Brands")
            bdf = pd.DataFrame(out["برندها"])
            st.dataframe(display_frame(bdf), use_container_width=True)
            if not bdf.empty and "positive_vote_rate_pct" in bdf:
                st.bar_chart(bdf.set_index("brand")["positive_vote_rate_pct"])
            st.subheader("Highly reviewed products with low recommendation rates")
            st.dataframe(display_frame(pd.DataFrame(out["محصولات پرنظر با کمتر از نصف آرای موافق"])), use_container_width=True)
        except Exception as exc:
            st.error(str(exc))
        finally:
            conn.close()


with tab5:
    st.header("Assistant Performance Evaluation")
    st.caption("Evaluate answer quality and system performance using human feedback and operational metrics.")
    summary = evaluation.get_summary()
    metric_cols = st.columns(4)
    metric_cols[0].metric("Total queries", summary["total_queries"])
    metric_cols[1].metric("Failed queries", summary["failed_queries"])
    metric_cols[2].metric(
        "Average human answer quality",
        f'{summary["average_answer_quality"]:.2f} / 5'
        if summary["average_answer_quality"] is not None else "Not recorded",
    )
    metric_cols[3].metric(
        "Grounded Claim Ratio",
        f'{summary["grounded_claim_ratio"] * 100:.1f}%'
        if summary["grounded_claim_ratio"] is not None else "Not recorded",
    )

    judge_summary_cols = st.columns(2)
    judge_summary_cols[0].metric(
        "Average judge score",
        f'{summary["average_judge_score"]:.2f} / 5'
        if summary["average_judge_score"] is not None else "Not recorded",
    )
    judge_summary_cols[1].metric(
        "Average judge groundedness",
        f'{summary["average_judge_groundedness_pct"]:.1f}%'
        if summary["average_judge_groundedness_pct"] is not None else "Not recorded",
    )

    latency_cols = st.columns(2)
    latency_cols[0].metric(
        "Average latency",
        f'{summary["average_latency_ms"]:.0f} ms'
        if summary["average_latency_ms"] is not None else "—",
    )
    latency_cols[1].metric(
        "P95 latency",
        f'{summary["p95_latency_ms"]:.0f} ms'
        if summary["p95_latency_ms"] is not None else "—",
    )

    cost_cols = st.columns(3)
    cost_cols[0].metric(
        "Total input tokens",
        f'{summary["input_tokens"]:,}' if summary["input_tokens"] is not None else "Unknown",
    )
    cost_cols[1].metric(
        "Total output tokens",
        f'{summary["output_tokens"]:,}' if summary["output_tokens"] is not None else "Unknown",
    )
    cost_cols[2].metric(
        "Recorded API cost",
        f'${summary["api_cost_usd"]:.6f}'
        if summary["api_cost_usd"] is not None else "Unknown",
    )
    st.caption(
        "Cloud cost is calculated using the USD-per-million-token rates entered in the sidebar. "
        "Updated rates apply only to future queries. "
        "Ollama API cost is recorded as zero; hardware and electricity costs are not included. "
        "If the provider does not return token usage, token counts and cost remain unknown."
    )

    rows = evaluation.get_evaluations()
    if rows:
        frame = pd.DataFrame(rows)
        st.subheader("Query History")
        display_columns = [
            "created_at", "operation", "query", "provider", "model", "success",
            "latency_ms", "input_tokens", "output_tokens", "api_cost_usd",
            "evidence_count", "answer_quality", "total_claims",
            "grounded_claims", "judge_score", "judge_groundedness_pct",
            "judge_relevance_score", "judge_completeness_score", "judge_verdict",
            "judge_feedback", "failure_reason", "failure_cause", "improvement",
        ]
        st.dataframe(
            frame[[column for column in display_columns if column in frame.columns]],
            use_container_width=True,
            hide_index=True,
        )
        failures = frame[frame["success"] == 0]
        st.subheader("Failed Query Analysis")
        if failures.empty:
            st.success("No failed queries have been recorded.")
        else:
            st.dataframe(
                failures[["created_at", "query", "failure_reason", "evidence_count", "latency_ms"]],
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Review recorded failures, then document the root cause and a corrective action for each query.")
            failure_options = {
                f'#{int(row["id"])} — {str(row["query"])[:80]}': int(row["id"])
                for _, row in failures.iterrows()
            }
            selected_failure_label = st.selectbox(
                "Select a failed query to analyze",
                list(failure_options.keys()),
                key="failure_analysis_query",
            )
            with st.form("failure_analysis_form"):
                failure_cause = st.text_area(
                    "Root cause",
                    placeholder="For example: relevant evidence was not retrieved, or the model service was unavailable.",
                )
                improvement = st.text_area(
                    "Suggested improvement",
                    placeholder="For example: refine the query, retrieve more evidence, or check API settings.",
                )
                save_failure = st.form_submit_button("Save failure analysis")
                if save_failure:
                    evaluation.save_failure_analysis(
                        failure_options[selected_failure_label],
                        cause=failure_cause,
                        improvement=improvement,
                    )
                    st.success("Failure analysis saved.")
                    st.rerun()
    else:
        st.info("No queries have been evaluated yet. Start by using the Product Q&A tab.")

    if st.button("Clear evaluation history", type="secondary"):
        evaluation.clear_evaluations()
        st.success("Evaluation history cleared.")
        st.rerun()


with tab6:
    from src.part3_dashboard import render_part3_dashboard
    render_part3_dashboard(
        api_key=part3_api_key,
        artifacts_dir=part3_artifacts_dir,
    )

with tab7:
    from src.project_overview import render_part1_overview
    render_part1_overview()
