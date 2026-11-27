"""External checks for evidence ownership, statistics, and citations."""
import re

from .text import to_english_digits


def verify_evidence(con, product_id, evidence_ids, category=None):
    if not evidence_ids:
        return False
    for evidence_id in evidence_ids:
        try:
            rowid = int(evidence_id)
        except (TypeError, ValueError):
            return False
        row = con.execute(
            "SELECT c.product_id, ps.sub_category FROM comments c "
            "JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid "
            "LEFT JOIN product_stats ps ON ps.product_id=c.product_id "
            "WHERE c.rowid=?",
            (rowid,),
        ).fetchone()
        if row is None:
            return False
        if product_id is not None and str(row[0]) != str(product_id):
            return False
        if category is not None and row[1] != category:
            return False
    return True


def verify_stats(stats, comments=None, con=None, product_id=None):
    if not stats:
        return False
    n = stats.get("n_comments")
    rec = stats.get("n_rec")
    not_rec = stats.get("n_notrec")
    if not all(isinstance(value, int) and value >= 0 for value in (n, rec, not_rec)):
        return False
    if rec > n or not_rec > n or rec + not_rec > n:
        return False
    if comments is not None:
        if any(str(c.get("product_id")) != str(product_id) for c in comments):
            return False
    if con is not None and product_id is not None:
        row = con.execute(
            "SELECT COUNT(*), "
            "SUM(CASE WHEN c.recommendation_status='recommended' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN c.recommendation_status='not_recommended' THEN 1 ELSE 0 END) "
            "FROM comments c JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid "
            "WHERE c.product_id=?",
            (product_id,),
        ).fetchone()
        actual = (row[0] or 0, row[1] or 0, row[2] or 0)
        if actual != (n, rec, not_rec):
            return False
    return True


def verify_answer(answer, allowed_rowids, require_citation=True):
    if not isinstance(answer, str) or not answer.strip():
        return False
    cited = {int(value) for value in re.findall(r"\[(\d+)\]", to_english_digits(answer))}
    if require_citation and not cited:
        return False
    return cited.issubset({int(value) for value in allowed_rowids})
