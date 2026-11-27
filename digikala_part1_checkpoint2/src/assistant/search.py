"""Normalized hybrid search over canonical product statistics and FTS5."""
import math
import re

from .data_layer import ensure_fts_products, product_stats, wilson
from .text import normalize_persian, to_english_digits

STOPWORDS = {
    "یه", "یک", "برای", "که", "و", "یا", "با", "از", "به", "در", "را", "می",
    "خوام", "خیلی", "همه", "چند", "وسیله", "ایراد", "ایرادها", "ایرادهایی",
    "مشکل", "مشکلات", "راضی", "خوب", "بد", "چرا", "چه", "مردم", "سؤال", "سوال",
    "مقایسه", "پرتکرارترین", "پرتکرار", "شکایت", "دسته", "برند", "مدیر", "تحلیل",
    "ارزان", "گرون", "قیمتی", "دارد", "دارند", "است", "هست", "میباشد", "میشود",
    "شود", "کردن", "این", "آن", "محصول", "مدل", "نباش", "نباشد", "نبود", "نه",
    "لطفا", "نمایش", "پیدا", "کن", "بگو", "مزیت", "مزیتا", "مزایا", "قوت",
    "قوتها", "ضعف", "ضعیف", "هایی", "های", "چطور", "چگونه",
}

PRICE_WORDS = {"ارزان", "گرون", "قیمتی"}


def normalize(query):
    text = normalize_persian(query)
    text = to_english_digits(text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def parse_query(query):
    normalized = normalize(query)
    tokens = normalized.split()
    max_pct = None
    if "گرون" in tokens and any(t in tokens for t in ("نباش", "نباشد", "نبود", "نه")):
        max_pct = 0.7
    if "ارزان" in tokens:
        max_pct = 0.3
    min_rec = 0.6 if any(t in tokens for t in ("راضی", "خوب")) else None
    terms = [t for t in tokens if t not in STOPWORDS and t not in PRICE_WORDS]
    return {
        "terms": terms,
        "max_price_pct": max_pct,
        "min_rec": min_rec,
        "normalized": normalized,
    }


def _fts_query(terms, operator="AND"):
    quoted = []
    for term in terms:
        escaped = term.replace('"', '""')
        quoted.append(f'"{escaped}"')
    return f" {operator} ".join(quoted)


def _fetch_products(con, product_ids):
    rows = []
    ids = list(dict.fromkeys(product_ids))
    for start in range(0, len(ids), 200):
        chunk = ids[start:start + 200]
        placeholders = ",".join("?" for _ in chunk)
        rows.extend(
            dict(r) for r in con.execute(
                f"SELECT * FROM product_stats WHERE product_id IN ({placeholders})", chunk
            ).fetchall()
        )
    return rows


def search(con, query, limit=10):
    ensure_fts_products(con)
    parsed = parse_query(query)
    terms = parsed["terms"]
    candidate_ids = []
    fts_raw = {}
    fts_error = None

    if terms:
        try:
            match = _fts_query(terms)
            rows = con.execute(
                "SELECT product_id, bm25(fts_products) AS score FROM fts_products "
                "WHERE fts_products MATCH ? ORDER BY score LIMIT ?",
                (match, max(100, limit * 20)),
            ).fetchall()
            if not rows and len(terms) > 1:
                rows = con.execute(
                    "SELECT product_id, bm25(fts_products) AS score FROM fts_products "
                    "WHERE fts_products MATCH ? ORDER BY score LIMIT ?",
                    (_fts_query(terms, "OR"), max(100, limit * 20)),
                ).fetchall()
            for row in rows:
                candidate_ids.append(row["product_id"])
                fts_raw[row["product_id"]] = -float(row["score"])
        except Exception as exc:
            fts_error = f"{type(exc).__name__}: {exc}"
    parsed["fts_error"] = fts_error

    from .data_layer import search_products_sql
    if terms and fts_raw:
        structured = []
    else:
        structured = search_products_sql(
            con,
            terms,
            max_price_pct=parsed["max_price_pct"],
            min_rec=parsed["min_rec"],
            limit=max(100, limit * 20),
        )
    candidate_ids.extend(r["product_id"] for r in structured)
    products = _fetch_products(con, candidate_ids)

    if fts_raw:
        values = list(fts_raw.values())
        low, high = min(values), max(values)
        span = high - low
        fts_norm = {
            pid: ((value - low) / span if span else 1.0)
            for pid, value in fts_raw.items()
        }
    else:
        fts_norm = {}

    max_comments = max((p.get("n_comments") or 0 for p in products), default=1) or 1
    ranked = []
    for item in products:
        n = item.get("n_comments") or 0
        rec = item.get("n_rec") or 0
        if parsed["max_price_pct"] is not None:
            pct = item.get("price_pct")
            if pct is not None and pct > parsed["max_price_pct"]:
                continue
        if parsed["min_rec"] is not None:
            if n < 5 or rec / n < parsed["min_rec"]:
                continue
        lo, _ = wilson(rec, n)
        title = normalize(item.get("title_fa") or "")
        overlap = sum(1 for term in terms if term in title) / len(terms) if terms else 0.0
        log_score = math.log1p(n) / math.log1p(max_comments)
        fts_score = fts_norm.get(item["product_id"], 0.0)
        if terms:
            score = 0.62 * fts_score + 0.20 * lo + 0.10 * log_score + 0.08 * overlap
        else:
            price_score = 1.0 - (item.get("price_pct") or 0.0)
            score = 0.50 * lo + 0.35 * log_score + 0.15 * price_score
        item["_fts_score"] = fts_score
        item["_fts"] = 1 if item["product_id"] in fts_norm else 0
        item["_score"] = score
        item["wilson_lo"] = lo
        ranked.append(item)

    ranked.sort(
        key=lambda r: (r["_score"], r.get("n_comments") or 0, str(r["product_id"])),
        reverse=True,
    )
    return ranked[:limit], parsed


def resolve_product(con, query, limit=5):
    parsed = parse_query(query)
    if not parsed["terms"]:
        return None
    results, _ = search(con, query, limit=limit)
    return results[0] if results else None


def resolve_products(con, query, max_products=4):
    text = normalize(query)
    text = re.sub(r"^(?:مقایسه|compare)\s+", "", text, flags=re.IGNORECASE)
    mentions = re.split(r"\s+(?:و|با|vs)\s+", text, flags=re.IGNORECASE)
    resolved = []
    context_terms = []
    for index, mention in enumerate(mentions[:max_products]):
        terms = parse_query(mention)["terms"]
        if index > 0:
            terms = list(dict.fromkeys(context_terms + terms))
        if not terms:
            continue
        results, _ = search(con, " ".join(terms), limit=8)
        seen = {r["product_id"] for r in resolved}
        for result in results:
            if result["product_id"] not in seen:
                resolved.append(result)
                break
        if index == 0:
            context_terms = [
                term for term in parse_query(mention)["terms"]
                if not any(character.isdigit() for character in term)
            ]
    return resolved
