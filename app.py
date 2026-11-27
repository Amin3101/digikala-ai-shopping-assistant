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

st.set_page_config(page_title="دستیار خرید دیجی‌کالا", layout="wide")
st.markdown(
    "<style>html,body,[class*=\'css\']{direction:rtl;text-align:right}</style>",
    unsafe_allow_html=True,
)
st.title("🛒 دستیار هوشمند خرید و تحلیل محصولات")

with st.sidebar:
    st.header("تنظیمات")
    db_path = Path(st.text_input("مسیر دیتابیس", str(config.ASSISTANT_DB)))
    use_llm = st.checkbox("استفاده از LLM", True)
    provider = st.radio(
        "ارائه‌دهنده مدل",
        ["Local (Ollama)", "Cloud (QBC13 API)"],
        disabled=not use_llm,
    )
    if provider == "Cloud (QBC13 API)" and use_llm:
        from src.model_cloud import AVAILABLE_MODELS, DEFAULT_MODEL, configure
        saved_key = ""
        try:
            saved_key = st.secrets.get("QBC13_API_KEY", "")
        except Exception:
            pass
        saved_key = saved_key or os.getenv("QBC13_API_KEY", "")
        api_key = st.text_input(
            "QBC13 API Key", value=saved_key, type="password",
            help="کلید را در کد یا Git قرار ندهید.",
        )
        cloud_model = st.selectbox(
            "مدل ابری", AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(DEFAULT_MODEL),
        )
        configure(api_key, cloud_model)
        st.caption("API: https://193.93.169.12/v1")
        if st.button("تست اتصال مدل ابری"):
            try:
                from src.model_cloud import test_connection
                st.success(test_connection())
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
    else:
        st.caption(f"مدل محلی: {os.getenv('SHOP_MODEL', 'qwen3.5:4b')}")
        st.caption(f"مدل embedding: {os.getenv('SHOP_EMBEDDING_MODEL', 'intfloat/multilingual-e5-small')}")
    st.subheader("هزینه API")
    input_price_per_million = st.number_input(
        "هزینه هر ۱ میلیون توکن ورودی (USD)",
        min_value=0.0, value=0.0, step=0.1,
        help="قیمت مدل/ارائه‌دهنده را وارد کنید؛ مقدار پیش‌فرض صفر به معنی قیمت نامشخص است. نرخ‌ها برای پرسش‌های بعدی اعمال می‌شوند.",
    )
    output_price_per_million = st.number_input(
        "هزینه هر ۱ میلیون توکن خروجی (USD)",
        min_value=0.0, value=0.0, step=0.1,
        help="قیمت مدل/ارائه‌دهنده را وارد کنید؛ مقدار پیش‌فرض صفر به معنی قیمت نامشخص است. نرخ‌ها برای پرسش‌های بعدی اعمال می‌شوند.",
    )
    if st.button("ساخت دیتابیس دمو از demo/"):
        from src.assistant import build
        db_path.parent.mkdir(parents=True, exist_ok=True)
        build(db_path, "demo/products.csv", "demo/comments.csv")
        st.success("ساخته شد")

if not db_path.is_file():
    st.error("دیتابیس پیدا نشد. ابتدا مراحل preprocess و build_index را اجرا کنید.")
    st.stop()

def get_engine(path):
    return ProductSearchEngine(path)

def get_conn():
    return sqlite3.connect(str(db_path))

def show_evidence(items):
    if not items:
        st.info("شاهدی یافت نشد.")
        return
    frame = pd.DataFrame(items).copy()
    frame.insert(0, "شاهد", [f"نظر {i}" for i in range(1, len(frame) + 1)])
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.caption("شناسه نظر، شناسه فنی رکورد در پایگاه داده است؛ شناسه محصول نیست.")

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
        st.warning(f"LLM در دسترس نیست؛ خروجی ساخت‌یافته نمایش داده می‌شود ({type(exc).__name__}: {exc})")
        return None


def get_usage(model_module):
    if model_module is None:
        return None
    try:
        return model_module.get_last_usage()
    except (AttributeError, TypeError):
        return None


def record_qa(query, started_at, model_module, out=None, error=None):
    latency_ms = (time.perf_counter() - started_at) * 1000
    usage = get_usage(model_module)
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
    )
    return query_id


evaluation.init_db()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 جست‌وجو", "💬 پرسش و پاسخ", "⚖️ مقایسه", "📊 مدیر دسته", "📈 ارزیابی سیستم"
])

with tab1:
    q = st.text_input("نیاز خود را بنویسید", "یک کیف برای استفاده روزمره زیر ۲ میلیون که خریدارها راضی باشند")
    relax = st.checkbox("در صورت نبود نتیجه، فیلترها را شل کن", True)
    if st.button("جست‌وجو") and q:
        engine = get_engine(db_path)
        try:
            df = engine.search(q, relax=relax)
            st.caption("فیلترهای استخراج‌شده:")
            st.json(df.attrs.get("filters", {}), expanded=False)
            st.dataframe(df, use_container_width=True)
        finally:
            engine.close()

with tab2:
    pid = st.text_input("شناسه محصول", key="qa_pid")
    question = st.text_input("پرسش", "ایرادهای پرتکرار این محصول چیست؟")
    if st.button("پاسخ", key="run_qa") and pid and question:
        started_at = time.perf_counter()
        st.session_state["last_llm_errors"] = []
        conn = get_conn()
        model_module = None
        try:
            if use_llm:
                model_module = get_model_module()
                try:
                    model_module.reset_usage()
                except AttributeError:
                    pass
            processed = llm_call(model_module.plan, question) or question if use_llm else question
            out = answer(conn, pid, processed)
            if use_llm:
                generated = llm_call(model_module.generate_answer, question, dict(out))
                if generated:
                    out = generated
            query_id = record_qa(question, started_at, model_module, out=out)
            st.session_state["last_qa_result"] = {
                "query_id": query_id,
                "question": question,
                "output": out,
            }
        except Exception as exc:
            query_id = record_qa(
                question, started_at, model_module,
                error=f"{type(exc).__name__}: {exc}",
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
            st.subheader("پاسخ")
            st.write(out.get("پاسخ") or out.get("answer") or "")
            st.subheader("نظرهای پشتیبان پاسخ")
            show_evidence(out.get("شواهد", []))
            with st.expander("خروجی کامل"):
                st.json(out, expanded=False)

            st.divider()
            st.subheader("ارزیابی انسانی این پاسخ")
            st.caption("کیفیت پاسخ را از ۱ (ضعیف) تا ۵ (عالی) امتیاز دهید. برای Grounded Claim Ratio، تعداد ادعاهای قابل‌بررسی و تعداد ادعاهای پشتیبانی‌شده توسط شواهد بازیابی‌شده را وارد کنید.")
            with st.form(f"human_eval_{last_qa['query_id']}"):
                answer_quality = st.slider("کیفیت پاسخ (۱ تا ۵)", 1, 5, 3)
                total_claims = st.number_input(
                    "تعداد کل ادعاهای قابل‌بررسی در پاسخ",
                    min_value=0, max_value=1000, value=0, step=1,
                )
                grounded_claims = st.number_input(
                    "تعداد ادعاهای پشتیبانی‌شده توسط شواهد",
                    min_value=0, max_value=1000, value=0, step=1,
                )
                submitted = st.form_submit_button("ثبت ارزیابی")
                if submitted:
                    if grounded_claims > total_claims:
                        st.error("تعداد ادعاهای مستند نمی‌تواند از تعداد کل ادعاها بیشتر باشد.")
                    else:
                        evaluation.save_human_evaluation(
                            last_qa["query_id"],
                            answer_quality=answer_quality,
                            total_claims=int(total_claims),
                            grounded_claims=int(grounded_claims),
                        )
                        st.success("ارزیابی ذخیره شد.")

with tab3:
    ids = st.text_input("شناسه محصولات (با کاما جدا کنید)", key="cmp_ids")
    if st.button("مقایسه") and ids:
        conn = get_conn()
        try:
            out = compare(conn, [i.strip() for i in ids.split(",") if i.strip()])
            if use_llm:
                generated = llm_call(get_model_module().generate_comparison, dict(out))
                if generated:
                    out = generated
                    if isinstance(out.get("generation"), str):
                        st.subheader("جمع‌بندی هوشمند")
                        st.write(out["generation"])
            st.subheader("معیارها")
            st.dataframe(pd.DataFrame(out["مقایسه معیارها"]).astype(str), use_container_width=True)
            st.subheader("مزایا/معایب ثبت‌شده")
            st.dataframe(pd.DataFrame(out["شواهد مزایا و معایب"]).astype(str), use_container_width=True)
            st.info(out["استنتاج"])
            with st.expander("خروجی کامل"):
                st.json(out, expanded=False)
        except Exception as exc:
            st.error(str(exc))
        finally:
            conn.close()

with tab4:
    cat = st.text_input("نام دسته", "کیف و کوله")
    minr = st.number_input("حداقل تعداد نظر محصول", 1, 10000, 20)
    if st.button("تحلیل") and cat:
        conn = get_conn()
        try:
            out = manager(conn, cat, int(minr))
            if use_llm:
                generated = llm_call(get_model_module().generate_manager_report, dict(out))
                if generated:
                    out = generated
                    if isinstance(out.get("generation"), str):
                        st.subheader("گزارش مدیریتی هوشمند")
                        st.write(out["generation"])
            cov = out["پوشش"]
            cols = st.columns(4)
            cols[0].metric("محصولات", cov.get("products"))
            cols[1].metric("نظرات", cov.get("reviews"))
            cols[2].metric("رأی صریح", cov.get("votes"))
            cols[3].metric("٪ پیشنهاد", cov.get("positive_vote_rate_pct"))
            st.subheader("شکایت‌های پرتکرار")
            st.dataframe(pd.DataFrame(out["شکایت‌ها در فیلد معایب"]), use_container_width=True)
            st.subheader("برندها")
            bdf = pd.DataFrame(out["برندها"])
            st.dataframe(bdf, use_container_width=True)
            if not bdf.empty and "positive_vote_rate_pct" in bdf:
                st.bar_chart(bdf.set_index("brand")["positive_vote_rate_pct"])
            st.subheader("پرنظر با پیشنهاد پایین")
            st.dataframe(pd.DataFrame(out["محصولات پرنظر با کمتر از نصف آرای موافق"]), use_container_width=True)
        except Exception as exc:
            st.error(str(exc))
        finally:
            conn.close()


with tab5:
    st.header("ارزیابی عملکرد دستیار")
    st.caption("این بخش کیفیت پاسخ و عملکرد سیستم را با ارزیابی انسانی و معیارهای عملیاتی بررسی می‌کند.")
    summary = evaluation.get_summary()
    metric_cols = st.columns(4)
    metric_cols[0].metric("تعداد پرسش‌ها", summary["total_queries"])
    metric_cols[1].metric("پرسش‌های ناموفق", summary["failed_queries"])
    metric_cols[2].metric(
        "میانگین کیفیت انسانی",
        f'{summary["average_answer_quality"]:.2f} / 5'
        if summary["average_answer_quality"] is not None else "ثبت نشده",
    )
    metric_cols[3].metric(
        "Grounded Claim Ratio",
        f'{summary["grounded_claim_ratio"] * 100:.1f}%'
        if summary["grounded_claim_ratio"] is not None else "ثبت نشده",
    )

    latency_cols = st.columns(2)
    latency_cols[0].metric(
        "میانگین زمان پاسخ",
        f'{summary["average_latency_ms"]:.0f} ms'
        if summary["average_latency_ms"] is not None else "—",
    )
    latency_cols[1].metric(
        "P95 زمان پاسخ",
        f'{summary["p95_latency_ms"]:.0f} ms'
        if summary["p95_latency_ms"] is not None else "—",
    )

    cost_cols = st.columns(3)
    cost_cols[0].metric(
        "مجموع توکن ورودی",
        f'{summary["input_tokens"]:,}' if summary["input_tokens"] is not None else "نامشخص",
    )
    cost_cols[1].metric(
        "مجموع توکن خروجی",
        f'{summary["output_tokens"]:,}' if summary["output_tokens"] is not None else "نامشخص",
    )
    cost_cols[2].metric(
        "هزینه ثبت‌شده API",
        f'${summary["api_cost_usd"]:.6f}'
        if summary["api_cost_usd"] is not None else "نامشخص",
    )
    st.caption(
        "هزینه Cloud بر اساس نرخ‌های USD به‌ازای یک میلیون توکن که در سایدبار وارد می‌کنید محاسبه می‌شود. "
        "نرخ‌هایی که در سایدبار وارد می‌کنید فقط برای پرسش‌های بعدی اعمال می‌شوند. "
        "برای مدل محلی Ollama هزینه API برابر صفر در نظر گرفته می‌شود؛ هزینه سخت‌افزار/برق محاسبه نشده است. "
        "اگر ارائه‌دهنده تعداد توکن را برنگرداند، مقدار توکن و هزینه نامشخص می‌ماند."
    )

    rows = evaluation.get_evaluations()
    if rows:
        frame = pd.DataFrame(rows)
        st.subheader("تاریخچه پرسش‌ها")
        display_columns = [
            "created_at", "operation", "query", "provider", "model", "success",
            "latency_ms", "input_tokens", "output_tokens", "api_cost_usd",
            "evidence_count", "answer_quality", "total_claims",
            "grounded_claims", "failure_reason", "failure_cause", "improvement",
        ]
        st.dataframe(
            frame[[column for column in display_columns if column in frame.columns]],
            use_container_width=True,
            hide_index=True,
        )
        failures = frame[frame["success"] == 0]
        st.subheader("تحلیل پرسش‌های ناموفق")
        if failures.empty:
            st.success("در حال حاضر پرسش ناموفقی ثبت نشده است.")
        else:
            st.dataframe(
                failures[["created_at", "query", "failure_reason", "evidence_count", "latency_ms"]],
                use_container_width=True,
                hide_index=True,
            )
            st.caption("علت‌های ثبت‌شده را بررسی کنید؛ سپس علت ریشه‌ای و اقدام اصلاحی را برای هر پرسش ثبت کنید.")
            failure_options = {
                f'#{int(row["id"])} — {str(row["query"])[:80]}': int(row["id"])
                for _, row in failures.iterrows()
            }
            selected_failure_label = st.selectbox(
                "پرسش ناموفق برای تحلیل",
                list(failure_options.keys()),
                key="failure_analysis_query",
            )
            with st.form("failure_analysis_form"):
                failure_cause = st.text_area(
                    "علت ریشه‌ای شکست",
                    placeholder="مثلاً شواهد مرتبط بازیابی نشد یا سرویس مدل در دسترس نبود.",
                )
                improvement = st.text_area(
                    "اقدام پیشنهادی برای بهبود",
                    placeholder="مثلاً اصلاح query، افزایش شواهد بازیابی یا بررسی تنظیمات API.",
                )
                save_failure = st.form_submit_button("ذخیره تحلیل شکست")
                if save_failure:
                    evaluation.save_failure_analysis(
                        failure_options[selected_failure_label],
                        cause=failure_cause,
                        improvement=improvement,
                    )
                    st.success("تحلیل شکست ذخیره شد.")
                    st.rerun()
    else:
        st.info("هنوز پرسشی برای ارزیابی ثبت نشده است. ابتدا از تب پرسش و پاسخ استفاده کنید.")

    if st.button("پاک کردن تاریخچه ارزیابی", type="secondary"):
        evaluation.clear_evaluations()
        st.success("تاریخچه ارزیابی پاک شد.")
        st.rerun()
