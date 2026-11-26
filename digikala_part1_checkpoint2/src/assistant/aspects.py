"""Aspect layer: lexicon-based aspect assignment, streaming over comments."""
import re, json, os, ast
from collections import Counter, defaultdict
from .data_layer import ensure_canonical_comments, ensure_indexes
from .text import normalize_persian

ASPECT_LEXICON = {
    "کیفیت": ["کیفیت","کیفی","مرغوب","درجه"],
    "سایز/اندازه": ["سایز","اندازه","سایزبندی","کوچک","بزرگ"],
    "ارسال/حمل": ["ارسال","پست","حمل","تحویل","سرعت"],
    "بسته‌بندی": ["بسته","بسته‌بندی","پک","جعبه"],
    "قیمت": ["قیمت","ارزش","گران","ارزان","هزینه"],
    "رنگ": ["رنگ","پریدگی","کمرنگ"],
    "جنس/مواد": ["جنس","مواد","پارچه","چرم","پلاستیک","فلز"],
    "طراحی": ["طراحی","مدل","فرم","ظاهر","شکل"],
    "دوام": ["دوام","ماندگار","پایدار","مقاوم"],
    "کاربرد": ["کاربرد","استفاده","عملکرد","کارایی"],
}

def normalize_fa(s):
    return normalize_persian(s)

def match_aspect(phrase):
    for asp, kws in ASPECT_LEXICON.items():
        for kw in kws:
            if kw in phrase:
                return asp
    return None

def _parse_list(raw):
    if not raw or raw == "nan":
        return []
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, list):
            return [x for x in val if isinstance(x, str)]
        if isinstance(val, dict):
            return [x for x in val.values() if isinstance(x, str)]
    except Exception:
        pass
    return [raw] if isinstance(raw, str) else []

def build_aspect_dictionary(con, out_path="work/aspect_dict.json"):
    ensure_canonical_comments(con)
    counts = {a: {"positive":0,"negative":0,"examples":[]} for a in ASPECT_LEXICON}
    cur = con.execute(
        "SELECT c.advantages, c.disadvantages FROM comments c "
        "JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid"
    )
    for adv_raw, dis_raw in cur:  # streaming
        for ph in _parse_list(adv_raw):
            phn = normalize_fa(ph)
            a = match_aspect(phn)
            if a:
                counts[a]["positive"] += 1
                if len(counts[a]["examples"]) < 8:
                    counts[a]["examples"].append(phn)
        for ph in _parse_list(dis_raw):
            phn = normalize_fa(ph)
            a = match_aspect(phn)
            if a:
                counts[a]["negative"] += 1
                if len(counts[a]["examples"]) < 8:
                    counts[a]["examples"].append(phn)
    items = []
    for a, v in counts.items():
        pol = "positive" if v["positive"] >= v["negative"] else "negative"
        items.append({"cluster": a, "name": a, "polarity": pol,
                      "positive": v["positive"], "negative": v["negative"],
                      "size": v["positive"]+v["negative"], "examples": v["examples"]})
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"items": items}, f, ensure_ascii=False, indent=2)
    return items

def assign_aspects(con, aspect_dict_path="work/aspect_dict.json"):
    ensure_canonical_comments(con)
    con.execute("DROP TABLE IF EXISTS comment_aspects")
    con.execute("""CREATE TABLE comment_aspects (
        comment_rowid INTEGER, aspect TEXT, polarity TEXT, phrase TEXT)""")
    batch = []
    cur = con.execute(
        "SELECT c.rowid, c.advantages, c.disadvantages FROM comments c "
        "JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid"
    )
    for rid, adv_raw, dis_raw in cur:  # streaming
        for raw, pol in ((adv_raw, "positive"), (dis_raw, "negative")):
            for ph in _parse_list(raw):
                phn = normalize_fa(ph)
                a = match_aspect(phn)
                if a:
                    batch.append((rid, a, pol, phn))
                    if len(batch) >= 5000:
                        con.executemany("INSERT INTO comment_aspects VALUES (?,?,?,?)", batch)
                        batch.clear()
    if batch:
        con.executemany("INSERT INTO comment_aspects VALUES (?,?,?,?)", batch)
        batch.clear()
    con.commit()
    ensure_indexes(con)
    con.execute("CREATE TABLE IF NOT EXISTS assistant_meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute(
        "INSERT INTO assistant_meta(key,value) VALUES ('aspects_version','2') "
        "ON CONFLICT(key) DO UPDATE SET value='2'"
    )
    con.commit()
    return con.execute("SELECT COUNT(*) FROM comment_aspects").fetchone()[0]
