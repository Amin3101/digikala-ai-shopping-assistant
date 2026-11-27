"""Canonical category and brand analytics with cached, inspectable evidence."""
from .data_layer import brand_breakdown, category_analytics, ensure_analytics_cache
from .search import normalize

CATEGORY_ALIASES = {
    "beauty": ["لوازم آرایش", "آرایشی", "آرایش", "زیبایی", "بهداشت"],
    "clothe": ["پوشاک", "لباس", "کفش", "کیف", "اکسسوری"],
    "book & stationary & art": ["کتاب", "لوازم تحریر", "هنر", "دفتر"],
    "toys and kids": ["اسباب بازی", "بازی کودک", "کودک"],
    "travel": ["سفر", "چمدان", "کیف سفر"],
}


def resolve_category(con, query):
    normalized_query = normalize(query)
    categories = [
        r[0] for r in con.execute(
            "SELECT DISTINCT sub_category FROM product_stats WHERE sub_category IS NOT NULL"
        ).fetchall()
    ]
    matches = []
    for category in categories:
        normalized_category = normalize(category)
        if normalized_category and normalized_category in normalized_query:
            matches.append(category)
            continue
        if any(normalize(alias) in normalized_query for alias in CATEGORY_ALIASES.get(category, [])):
            matches.append(category)
    matches = list(dict.fromkeys(matches))
    return matches[0] if len(matches) == 1 else None


def category_report(con, sub_category):
    exists = con.execute(
        "SELECT 1 FROM product_stats WHERE sub_category=? LIMIT 1", (sub_category,)
    ).fetchone()
    if not exists:
        return {"sub_category": sub_category, "abstain": True, "reason": "category not found"}
    ensure_analytics_cache(con)
    complaints = con.execute(
        "SELECT aspect,n FROM category_aspects "
        "WHERE sub_category=? AND polarity='negative' ORDER BY n DESC LIMIT 10",
        (sub_category,),
    ).fetchall()
    praises = con.execute(
        "SELECT aspect,n FROM category_aspects "
        "WHERE sub_category=? AND polarity='positive' ORDER BY n DESC LIMIT 10",
        (sub_category,),
    ).fetchall()
    evidence = con.execute(
        "SELECT comment_rowid,id,product_id,aspect,polarity,body,"
        "recommendation_status,likes FROM category_aspect_evidence "
        "WHERE sub_category=? ORDER BY polarity,aspect,likes DESC LIMIT 10",
        (sub_category,),
    ).fetchall()
    breakdown = brand_breakdown(con, sub_category)
    return {
        "sub_category": sub_category,
        "n_products": sum(r["n_products"] for r in breakdown),
        "n_comments": sum(r["n_comments"] for r in breakdown),
        "top_categories": category_analytics(con, sub_category),
        "brands": breakdown,
        "top_complaints": [dict(r) for r in complaints],
        "top_praises": [dict(r) for r in praises],
        "evidence": [
            {
                "comment_rowid": r["comment_rowid"],
                "id": r["id"],
                "product_id": r["product_id"],
                "aspect": r["aspect"],
                "polarity": r["polarity"],
                "text": (r["body"] or "")[:300],
                "status": r["recommendation_status"],
                "likes": r["likes"],
            }
            for r in evidence
        ],
    }
