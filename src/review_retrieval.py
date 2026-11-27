from src.text_processing import STOPWORDS, normalize_text


def make_review_fts_query(text):
    tokens = normalize_text(text).split()
    tokens = [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    tokens = list(dict.fromkeys(tokens))
    if not tokens:
        return None
    return " OR ".join('"' + token.replace('"', '""') + '"*' for token in tokens)


def retrieve_reviews(db, product_id, query, limit=8):
 
    if limit < 1:
        raise ValueError("limit must be positive")
    fts_query = make_review_fts_query(query)
    if not fts_query:
        return []
    cur = db.execute(
        """SELECT r.id AS review_id, r.quote, r.status,
                  bm25(review_fts) AS relevance_score
           FROM review_fts
           JOIN review r ON r.id = review_fts.review_id
           WHERE review_fts MATCH ? AND r.pid = ? AND r.quote <> ''
           ORDER BY relevance_score ASC, r.id
           LIMIT ?""",
        (fts_query, str(product_id), int(limit)),
    )
    columns = [d[0] for d in cur.description]
    return [dict(zip(columns, row)) for row in cur.fetchall()]


def retrieve_reviews_by_ids(db, review_ids):
    ids = [str(x) for x in review_ids]
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    cur = db.execute(
        f"SELECT id AS review_id, pid AS product_id, quote, status FROM review WHERE id IN ({placeholders})",
        ids,
    )
    found = {row[0]: {"review_id": row[0], "product_id": row[1], "quote": row[2], "status": row[3]}
             for row in cur.fetchall()}
    return [found[i] for i in ids if i in found]
