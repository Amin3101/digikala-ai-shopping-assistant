import pandas as pd

from src import config


def calculate_bayesian_scores(products, rating_col="Rate", count_col="Rate_cnt", m="auto", scale=config.RATING_SCALE):
 
    result = products.copy()
    ratings = pd.to_numeric(result[rating_col], errors="coerce")
    counts = pd.to_numeric(result[count_col], errors="coerce").fillna(0).clip(lower=0)

    rated = ratings.notna() & (counts > 0)
    global_mean = float(ratings[rated].mean()) if rated.any() else 0.0

    if m == "auto":
        m = float(counts[counts > 0].median()) if (counts > 0).any() else 1.0
    m = max(float(m), 1e-9)

    result["bayesian_score"] = (
        counts / (counts + m) * ratings.fillna(global_mean)
        + m / (counts + m) * global_mean
    ).fillna(global_mean)

    return result, global_mean, m


def add_hybrid_score(results, relevance_weight=0.7, quality_weight=0.3,
                     scale=config.RATING_SCALE):
    """hybrid = min-max of BM25 over the candidates + Bayesian rating"""
    result = results.copy()
    if result.empty:
        return result

                                                 
    bm25 = result["bm25_score"]
    best, worst = bm25.min(), bm25.max()
    if worst > best:
        result["relevance_score"] = (worst - bm25) / (worst - best)
    else:
        result["relevance_score"] = 1.0                                                     

    result["quality_score"] = (result["bayesian_score"] / scale).clip(0, 1)
    result["hybrid_score"] = (
        relevance_weight * result["relevance_score"] + quality_weight * result["quality_score"]
    )
    return result
