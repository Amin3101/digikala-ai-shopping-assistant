
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd              

from src import config              
from src.product_search import ProductSearchEngine              

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def info(name, detail):
    print(f"[INFO] {name}: {detail}")


                                                                         
def data_checks(products, comments):
    print("\n=== 1. DATA CHECKS ===")
    sample = products.sample(min(200_000, len(products)), random_state=0)
    raw_latin = sample["title_fa"].astype(str).str.count(r"[A-Za-z]")
    new_latin = sample["title_fa_clean"].astype(str).str.count(r"[A-Za-z]")
                                                                                              
                                                          
    raw_latin = sample["title_fa"].astype(str).str.normalize("NFKC").str.count(r"[A-Za-z]")
    lost = new_latin < raw_latin
    check("titles keep Latin letters (regex bug fixed)", not bool(lost.any()),
          f"({int(lost.sum())} titles lost letters)")
    for _, row in sample[lost].head(3).iterrows():
        print(f"   raw  : {row['title_fa']!r}\n   clean: {row['title_fa_clean']!r}")
    check("product ids unique", products["id"].is_unique)
    check("no negative prices", bool((products["Price"] >= 0).all()))
    info("Price == 0 share (unavailable?)", f"{(products['Price'] == 0).mean():.1%}")
    info("Rate range / Rate_cnt==0 share",
         f"{products['Rate'].min()}..{products['Rate'].max()} / {(products['Rate_cnt'] == 0).mean():.1%}")

                                                                                            
    top = products["Category1"].value_counts().head(6).index
    med = products[products["Price"] > 0].groupby("Category1")["Price"].median().loc[top]
    info("median price in biggest categories (is this Toman or Rial?)", med.round().to_dict())

    check("no orphan comments", bool(comments["product_id"].isin(products["id"]).all()))
    check("rate_clean within 1..5", bool(comments["rate_clean"].dropna().between(1, 5).all()))
    info("rate==0 share", f"{(comments['rate'] == 0).mean():.1%}")
    print("  rate==0 vs recommendation_status (does 0 mean 'no rating'?):")
    zero = comments["rate"] == 0
    print(pd.crosstab(zero.rename("rate==0"),
                      comments["recommendation_status"].fillna("missing"), normalize="index").round(3)
          .to_string().replace("\n", "\n    "))
    info("date parse failures", f"{comments['created_at'].isna().mean():.3%}")
    info("date range", f"{comments['created_at'].min().date()} .. {comments['created_at'].max().date()}")
    info("substantive reviews (>=20 chars)", f"{comments['is_substantive'].mean():.1%}")


def index_checks(products, engine):
    print("\n=== 2. INDEX CHECKS ===")
    n_db = engine.conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    n_fts = engine.conn.execute("SELECT COUNT(*) FROM product_fts").fetchone()[0]
    check("index has every product", n_db == products["id"].nunique(), f"(db={n_db:,})")
    check("fts rows == product rows", n_db == n_fts)
    meta = dict(engine.conn.execute("SELECT key, value FROM meta").fetchall())
    info("bayesian global_mean / m", f"{meta['global_mean']:.1f} / {meta['bayesian_m']:g}")
    info("brands / categories known", f"{len(engine.brands):,} / {len(engine.categories):,}")


                                                                          
                                                                                   
F = config.QUERY_TO_DATA_PRICE_FACTOR                                      


def _price_le(v):
    return lambda r, f: bool((r["Price"] <= v * F).all()) if len(r) else None


def _price_ge(v):
    return lambda r, f: bool((r["Price"] >= v * F).all()) if len(r) else None


def _top_contain(word, k=3):
    """The top-k results must mention `word` in title or category (catches 'results are about
    something else', e.g. books for a bag query)."""
    def rule(r, f):
        if not len(r):
            return None
        text = (r["title_fa_clean"] + " " + r["Category1"].fillna("") + " " + r["Category2"].fillna("")).head(k)
        return bool(text.str.contains(word).all())
    return rule


def _all(*rules):
    def rule(r, f):
        verdicts = [x(r, f) for x in rules]
        return None if any(v is None for v in verdicts) else all(verdicts)
    return rule


def _sorted_asc(r, f):
    return r["Price"].is_monotonic_increasing if len(r) > 1 else None


QUERIES = [
                   
    ("یک کیف برای استفاده‌ی روزمره می‌خوام که خیلی گرون نباشه و خریدارها هم ازش راضی باشن", _top_contain("کیف")),
    ("چند وسیله‌ی کاربردی برای سفر معرفی کن که نظر کاربران درباره‌شون خوب باشه", None),
                    
    ("کوله پشتی زیر ۱ میلیون", _all(_price_le(1_000_000), _top_contain("کوله"))),
    ("کیف زیر ۵۰۰ هزار", _all(_price_le(500_000), _top_contain("کیف"))),
    ("ساعت مردانه بالای ۵ میلیون", _price_ge(5_000_000)),
    ("کرم مرطوب کننده بین ۱۰۰ تا ۳۰۰ هزار",
     lambda r, f: bool(r["Price"].between(100_000 * F, 300_000 * F).all()) if len(r) else None),
                  
    ("ارزان ترین چمدان", _all(_sorted_asc, _top_contain("چمدان"))),
    ("پرفروش ترین عروسک", _all(lambda r, f: r["Rate_cnt"].is_monotonic_decreasing if len(r) > 1 else None,
                              _top_contain("عروسک"))),
    ("بهترین کتاب شعر", None),
                                                  
    ("Nike", None),
    ("adidas کفش", _top_contain("کفش")),
    ("ارزان ترین کیف", _top_contain("کیف")),
                
    ("تی شرت مردانه", None),
    ("عروسک", None),
                                  
    ("اسدفغعهخ", lambda r, f: r.empty),
]


def query_checks(engine):
    print("\n=== 3. QUERY CHECKS (read the titles: are they what you'd expect?) ===")
    times = []
    for q, rule in QUERIES:
        t0 = time.perf_counter()
        res = engine.search(q, limit=5)
        times.append(time.perf_counter() - t0)
        f = res.attrs["filters"]
        print(f"\nQ: {q}")
        print(f"   parsed: cat={f['category']} brand={f['brand']} price(data unit)=({f['min_price']}, {f['max_price']}) "
              f"rating>={f['min_rating']} sort={f['sort_by']} text='{f['search_text']}' "
              f"relaxed={res.attrs['relaxed']}")
        if res.empty:
            print("   (no results)")
        else:
            print(res[["id", "title_fa_clean", "Price_toman", "Rate", "Rate_cnt"]].to_string(index=False)
                  .replace("\n", "\n   "))
        if rule is not None:
            verdict = rule(res, f)
            if verdict is None:
                print("[WARN] no results to check for this query - is that expected?")
            else:
                check(f"auto-rule: {q}", verdict)
        if not res.empty:
            check("no unpriced product returned", bool((res["Price"] > 0).all()))
    print(f"\nlatency: median {statistics.median(times)*1000:.0f} ms, max {max(times)*1000:.0f} ms")
    check("median latency < 500 ms", statistics.median(times) < 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", default=config.PRODUCTS_CLEAN)
    ap.add_argument("--comments", default=config.COMMENTS_CLEAN)
    ap.add_argument("--db", default=config.SEARCH_DB)
    a = ap.parse_args()

    products = pd.read_parquet(a.products)
    comments = pd.read_parquet(a.comments, columns=[
        "product_id", "rate", "rate_clean", "recommendation_status", "created_at", "is_substantive"])
    engine = ProductSearchEngine(a.db)
    try:
        data_checks(products, comments)
        index_checks(products, engine)
        query_checks(engine)
    finally:
        engine.close()

    print("\n=== SUMMARY ===")
    print("ALL HARD CHECKS PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
