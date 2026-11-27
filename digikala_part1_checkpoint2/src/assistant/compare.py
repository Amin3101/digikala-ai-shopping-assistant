"""Evidence-backed comparison of canonical products."""
import json

from .data_layer import get_product, product_stats
from .qa import qa_product
from .verifier import verify_answer, verify_evidence, verify_stats


def _aspects(con, product_id):
    rows = con.execute(
        "SELECT aspect,polarity,COUNT(*) n FROM comment_aspects ca "
        "JOIN comments c ON c.rowid=ca.comment_rowid "
        "WHERE c.product_id=? GROUP BY aspect,polarity ORDER BY n DESC",
        (product_id,),
    ).fetchall()
    positive = [dict(r) for r in rows if r["polarity"] == "positive"][:5]
    negative = [dict(r) for r in rows if r["polarity"] == "negative"][:5]
    return positive, negative


def _fallback_comparison(items):
    lines = []
    for item in items:
        stats = item.get("stats") or {}
        lines.append(
            f"{item['product']['title_fa'] if item.get('product') else item['product_id']}: "
            f"{stats.get('n_comments', 0)} کامنت، "
            f"نرخ پیشنهاد {round((stats.get('rec_rate') or 0) * 100, 1)}٪، "
            f"قیمت {item['product'].get('Price') if item.get('product') else 'نامشخص'}"
        )
        for evidence in item.get("weaknesses", [])[:2]:
            lines.append(f"- ضعف: {evidence['text']} [{evidence['comment_rowid']}]")
        for evidence in item.get("strengths", [])[:2]:
            lines.append(f"- قوت: {evidence['text']} [{evidence['comment_rowid']}]")
    return "\n".join(lines)


def _llm_comparison(llm, items):
    if llm is None or not llm.available():
        return None, None
    payload = []
    allowed = []
    for item in items:
        stats = item.get("stats") or {}
        product = item.get("product") or {}
        payload.append({
            "product_id": item["product_id"],
            "title": product.get("title_fa"),
            "price": product.get("Price"),
            "n_comments": stats.get("n_comments"),
            "n_rec": stats.get("n_rec"),
            "n_notrec": stats.get("n_notrec"),
            "rec_rate": stats.get("rec_rate"),
            "wilson_lo": stats.get("wilson_lo"),
            "strengths": item.get("strengths", [])[:3],
            "weaknesses": item.get("weaknesses", [])[:3],
        })
        allowed.extend(e["comment_rowid"] for e in item.get("strengths", []) + item.get("weaknesses", []))
    messages = [
        {
            "role": "system",
            "content": (
                "محصولات را فقط بر اساس داده‌های ارائه‌شده مقایسه کن. "
                "هیچ مشخصه یا عددی نساز. برای هر شاهد از [comment_rowid] استفاده کن. "
                "معیار انتخاب برنده را صریح بگو. خروجی JSON با کلید answer باشد."
            ),
        },
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    raw = llm.complete(messages, max_tokens=450, temperature=0.0, json_mode=True)
    if raw is None:
        return None, "LLM unavailable or budget exhausted"
    try:
        parsed = llm.parse_json(raw) if hasattr(llm, "parse_json") else json.loads(raw)
    except Exception:
        parsed = None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), str):
        return None, "invalid LLM JSON"
    answer = parsed["answer"].strip()
    if not verify_answer(answer, allowed, require_citation=True):
        return None, "LLM citations failed verification"
    return answer, None


def compare(con, ids, llm=None, use_llm=False):
    items = []
    all_rowids = []
    for product_id in dict.fromkeys(str(value) for value in ids):
        product = get_product(con, product_id)
        stats = product_stats(con, product_id)
        positive_aspects, negative_aspects = _aspects(con, product_id)
        positive_qa = qa_product(con, product_id, "این محصول چه مزیت هایی دارد؟", use_llm=False)
        negative_qa = qa_product(con, product_id, "این محصول چه ایراد هایی دارد؟", use_llm=False)
        strengths = positive_qa["evidence"]
        weaknesses = negative_qa["evidence"]
        all_rowids.extend(item["comment_rowid"] for item in strengths + weaknesses)
        items.append({
            "product_id": product_id,
            "product": product,
            "stats": stats,
            "strength_aspects": positive_aspects,
            "weakness_aspects": negative_aspects,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "sample_comments": strengths + weaknesses,
            "verification": {
                "stats": verify_stats(stats, con=con, product_id=product_id),
                "evidence": verify_evidence(con, product_id, [e["comment_rowid"] for e in strengths + weaknesses])
                if strengths or weaknesses else False,
            },
        })
    valid = [item for item in items if item["stats"] and (item["stats"].get("n_comments") or 0) >= 5]
    best = max(valid, key=lambda item: item["stats"].get("wilson_lo") or 0) if valid else None
    answer = _fallback_comparison(items)
    llm_error = None
    llm_used = False
    if len(items) >= 2 and use_llm:
        generated, llm_error = _llm_comparison(llm, items)
        if generated:
            answer = generated
            llm_used = True
    return {
        "items": items,
        "verdict_by_wilson_lo": best["product_id"] if best else None,
        "verdict_criterion": "highest Wilson lower bound of recommendation rate",
        "answer": answer,
        "llm_used": llm_used,
        "llm_error": llm_error,
        "verification": {
            "answer": verify_answer(answer, all_rowids) if all_rowids else False,
            "all_stats": all(item["verification"]["stats"] for item in items),
        },
        "note": "numbers are from SQL; narrative uses only retrieved evidence",
    }
