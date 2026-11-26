"""Digikala project - Section 1 (data introduction) pipeline.

Design: stdlib-first (strict csv parser + sqlite3 as an out-of-core store of RAW TEXT).
Nothing here trains models or calls external APIs. Raw values are never modified;
every defect is counted/flagged, and decisions live in the decision log.
"""
import argparse, array, ast, collections, csv, datetime, hashlib, json, math, os, re, shutil, sqlite3, struct, sys, time

try:
    import resource
except ImportError:  # pragma: no cover (Windows)
    resource = None

try:
    csv.field_size_limit(2**31 - 1)
except OverflowError:  # pragma: no cover (Windows)
    csv.field_size_limit(2**30)

PRODUCT_COLS = ["id", "title_fa", "Rate", "Rate_cnt", "Category1", "Category2", "Brand", "Price",
                "Seller", "Is_Fake", "min_price_last_month", "sub_category"]
COMMENT_COLS = ["id", "title", "body", "created_at", "rate", "recommendation_status", "is_buyer",
                "product_id", "advantages", "disadvantages", "likes", "dislikes", "seller_title",
                "seller_code", "true_to_size_rate"]
TEXT_COLS = ["title", "body", "advantages", "disadvantages"]
OFFICIAL_LABELS = ("recommended", "not_recommended", "no_idea")
SENTINELS = {"none", "null", "n/a", "na", "nil", "-", "--", "undefined", "nan"}
PIPELINE_VERSION = "1.1.0"
DIGEST_VERSION = 2   # bump if row_digest serialization changes -> only hashes are invalid, raw TEXT stays
RULES_VERSION = "1"  # bump if profiling rules change -> only profile checkpoints are invalid
# Reference values recorded by the previous session (control values, NOT results of this code).
REF_SHA256 = {"products": "0f646e1b0ba5a07510a168d98ae397ae25a947b1423ccdaefc029170b7831acd",
              "comments": "c7a8aa3020334fde8ec24944576a03fe5785e6fe12cd01042f5836632ddf8297"}


def peak_rss_mb():
    if resource is None:  # pragma: no cover
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024, 1)


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- missing-value taxonomy
def missing_kind(v):
    """Raw taxonomy (kept separate from the 'treat as missing' rule): empty | whitespace | nan |
    nan_variant (' nan ', 'NaN') | sentinel ('none', '-', ...) | None (real value)."""
    if v == "":
        return "empty"
    if v == "nan":
        return "nan"
    st = v.strip()
    if not st:
        return "whitespace"
    low = st.lower()
    if low == "nan":
        return "nan_variant"
    if low in SENTINELS:
        return "sentinel"
    return None


def blank_text(v):
    """Rule used for TEXT fields: empty, whitespace-only and any nan spelling are 'no text'.
    Other sentinels ('none', '-') are counted by missing_kind but NOT treated as blank here."""
    return missing_kind(v) in ("empty", "whitespace", "nan", "nan_variant")


class ColAcc:
    """Streaming per-column structural accumulator (raw strings, nothing converted)."""
    __slots__ = ("n", "empty", "ws", "nan", "nanv", "sent", "pad", "nl", "lmin", "lmax", "lsum")

    def __init__(self):
        self.n = self.empty = self.ws = self.nan = self.nanv = self.sent = self.pad = self.nl = 0
        self.lmin, self.lmax, self.lsum = 10**9, 0, 0

    def add(self, v):
        self.n += 1
        L = len(v)
        k = missing_kind(v)
        if k == "empty":
            self.empty += 1
        elif k == "whitespace":
            self.ws += 1
        elif k == "nan":
            self.nan += 1
        elif k == "nan_variant":
            self.nanv += 1
        elif k == "sentinel":
            self.sent += 1
        if L:
            if v.strip() != v:
                self.pad += 1
            if "\n" in v or "\r" in v:
                self.nl += 1
        if L < self.lmin:
            self.lmin = L
        if L > self.lmax:
            self.lmax = L
        self.lsum += L

    def asdict(self):
        return {"n": self.n, "empty_string": self.empty, "whitespace_only": self.ws,
                "literal_nan": self.nan, "nan_variant": self.nanv, "other_sentinel": self.sent,
                "padded_with_whitespace": self.pad, "with_newline": self.nl,
                "len_min": self.lmin if self.n else 0, "len_max": self.lmax,
                "len_mean": round(self.lsum / self.n, 2) if self.n else 0}


# ----------------------------------------------------------------------------- hashing
def _ser(row):
    """Unambiguous serialization: field count, then (8-byte length + utf-8 bytes) per field.
    Unlike joining with a separator, ['a\\x1fb','c'] and ['a','b\\x1fc'] can never collide."""
    parts = [struct.pack("<I", len(row))]
    for v in row:
        b = v.encode("utf-8", "surrogatepass")
        parts.append(struct.pack("<Q", len(b)))
        parts.append(b)
    return b"".join(parts)


def row_digest(row, size=16):
    """Candidate-equality key. Exact equality is verified separately on the real columns (SQL)."""
    return hashlib.blake2b(_ser(row), digest_size=size).digest()


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- SQLite store (crash-safe)
META_DDL = ("CREATE TABLE IF NOT EXISTS ingest_meta (tbl TEXT PRIMARY KEY, status TEXT, input_name TEXT, "
            "input_bytes INTEGER, input_sha256 TEXT, limit_rows INTEGER, digest_version INTEGER, rules_version TEXT, "
            "pipeline_version TEXT, rows_loaded INTEGER, rows_parse_error INTEGER, finished_utc TEXT, stats_json TEXT)")


def open_csv(path):
    with open(path, "rb") as fb:
        bom = fb.read(3) == b"\xef\xbb\xbf"
    return open(path, encoding="utf-8-sig", newline=""), bom


def connect(db_path, fast_unsafe=False):
    """Default: WAL + synchronous=NORMAL (survives process kill; commit per batch).
    fast_unsafe=True: journal/sync OFF - faster, but a crash can corrupt the DB (then rebuild)."""
    con = sqlite3.connect(db_path)
    pragmas = (["journal_mode=OFF", "synchronous=OFF"] if fast_unsafe
               else ["journal_mode=WAL", "synchronous=NORMAL", "wal_autocheckpoint=20000"])
    for p in pragmas + ["temp_store=FILE", "cache_size=-200000"]:
        con.execute(f"PRAGMA {p}")
    con.execute(META_DDL)
    return con


def table_exists(con, name):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def estimate_need_gb(csv_bytes):
    """Rough peak disk need: raw TEXT copy (~1.3x CSV) + hashes/indexes + WAL/temp slack."""
    return round(2.5 * csv_bytes / 2**30 + 1.0, 2)


def check_disk(directory, need_gb):
    free = shutil.disk_usage(directory).free / 2**30
    if free < need_gb:
        raise RuntimeError(f"not enough free disk in {directory}: {free:.1f} GiB free, ~{need_gb} GiB needed "
                           f"(override with --min-free-gb)")
    return round(free, 1)


def _meta_set(con, table, **kw):
    cur = con.execute("SELECT * FROM ingest_meta WHERE tbl=?", (table,)).fetchone()
    cols = [r[1] for r in con.execute("PRAGMA table_info(ingest_meta)")]
    d = dict(zip(cols, cur)) if cur else {c: None for c in cols}
    d["tbl"] = table
    d.update(kw)
    con.execute(f"INSERT OR REPLACE INTO ingest_meta VALUES ({','.join('?' * len(cols))})", [d[c] for c in cols])


def store_status(con, table, path=None, limit=None, sha256=None):
    """-> (status, stats|None). status: missing | incomplete | needs_rehash | stale:<why> | valid.
    Only 'valid' may be reused as a cache."""
    row = con.execute("SELECT status,input_bytes,input_sha256,limit_rows,digest_version,stats_json "
                      "FROM ingest_meta WHERE tbl=?", (table,)).fetchone()
    if row is None:
        return "missing", None
    status, nbytes, sha, lim, dv, sj = row
    if status != "complete" or not table_exists(con, table):
        return "incomplete", None
    stats = json.loads(sj) if sj else None
    if dv != DIGEST_VERSION:
        return "needs_rehash", stats
    if path is not None and os.path.exists(path):
        if nbytes != os.path.getsize(path):
            return "stale:input_size_changed", stats
        if (lim or 0) != (limit or 0):
            return "stale:limit_changed", stats
        if sha256 and sha and sha != sha256:
            return "stale:input_sha256_changed", stats
    return "valid", stats


def ingest_csv(path, table, cols, con, limit=None, batch=50000, text_cols=None, log=print, sha256=None):
    """Strict streaming load into SQLite as raw TEXT. The new table is built as <table>__new and swapped in
    only after success, so an interrupted run never destroys an existing valid table.
    Rows with a wrong field count go to parse_errors; csv.Error / UnicodeDecodeError abort loudly."""
    t0 = time.time()
    new = f"{table}__new"
    f, bom = open_csv(path)
    try:
        reader = csv.reader(f, strict=True)
        header = next(reader)
        if header != cols:
            raise ValueError(f"unexpected header in {path}: {header}")
        ncol = len(cols)
        tidx = [cols.index(c) for c in (text_cols or [])]
        accs = [ColAcc() for _ in cols]
        con.execute(f"DROP TABLE IF EXISTS {new}")
        con.execute(f"CREATE TABLE {new} (row_no INTEGER, " + ", ".join(f'"{c}" TEXT' for c in cols)
                    + ", row_hash BLOB" + (", txt_hash BLOB" if tidx else "") + ")")
        con.execute("CREATE TABLE IF NOT EXISTS parse_errors (tbl TEXT, row_no INTEGER, line_no INTEGER, n_fields INTEGER, head TEXT)")
        _meta_set(con, table, status="running", input_name=os.path.basename(path), input_bytes=os.path.getsize(path),
                  input_sha256=sha256, limit_rows=limit or 0, digest_version=DIGEST_VERSION, rules_version=RULES_VERSION,
                  pipeline_version=PIPELINE_VERSION, finished_utc=None, stats_json=None)
        con.commit()
        ph = ",".join("?" * (ncol + 2 + (1 if tidx else 0)))
        ins = f"INSERT INTO {new} VALUES ({ph})"
        buf, errs, rows_ok, bad, multiline, row_no = [], [], 0, 0, 0, 0
        for row in reader:
            row_no += 1
            if limit and row_no > limit:
                row_no -= 1
                break
            if len(row) != ncol:
                bad += 1
                if len(errs) < 100000:
                    errs.append((table, row_no, reader.line_num, len(row), " | ".join(row)[:200]))
                continue
            has_nl = False
            for i in range(ncol):
                v = row[i]
                accs[i].add(v)
                if not has_nl and ("\n" in v or "\r" in v):
                    has_nl = True
            multiline += has_nl
            rec = [row_no, *row, row_digest(row)]
            if tidx:
                rec.append(row_digest([row[i] for i in tidx]))
            buf.append(rec)
            rows_ok += 1
            if len(buf) >= batch:
                con.executemany(ins, buf)
                con.commit()
                buf.clear()
                if rows_ok % (batch * 10) == 0:
                    log(f"  {table}: {rows_ok:,} rows  {time.time()-t0:.0f}s  rss={peak_rss_mb()}MB")
        if buf:
            con.executemany(ins, buf)
        stats = {"file": os.path.basename(path), "file_bytes": os.path.getsize(path), "bom_utf8": bom,
                 "header_ok": True, "rows_data": row_no, "rows_loaded": rows_ok, "rows_parse_error": bad,
                 "rows_with_newline_in_field": multiline, "limit": limit,
                 "seconds": round(time.time() - t0, 1), "peak_rss_mb": peak_rss_mb(),
                 "columns": {c: accs[i].asdict() for i, c in enumerate(cols)}}
        con.commit()
        con.execute("BEGIN")
        con.execute(f"DROP TABLE IF EXISTS {table}")
        con.execute(f"ALTER TABLE {new} RENAME TO {table}")
        con.execute("DELETE FROM parse_errors WHERE tbl=?", (table,))
        if errs:
            con.executemany("INSERT INTO parse_errors VALUES (?,?,?,?,?)", errs)
        _meta_set(con, table, status="complete", rows_loaded=rows_ok, rows_parse_error=bad,
                  finished_utc=now_utc(), stats_json=json.dumps(stats, ensure_ascii=False))
        con.commit()
        return stats
    finally:
        f.close()


def rehash(con, table, text_cols=None, batch=100000, log=print):
    """Recompute row_hash/txt_hash from the stored RAW columns (no CSV needed) after DIGEST_VERSION changed."""
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    data_cols = [c for c in cols if c not in ("row_no", "row_hash", "txt_hash")]
    tcols = list(text_cols or [])
    sel = ",".join(f'"{c}"' for c in data_cols)
    last, n = 0, 0
    while True:
        rows = con.execute(f"SELECT rowid,{sel} FROM {table} WHERE rowid>? ORDER BY rowid LIMIT ?", (last, batch)).fetchall()
        if not rows:
            break
        ups = []
        for r in rows:
            vals = list(r[1:])
            d = dict(zip(data_cols, vals))
            if tcols:
                ups.append((row_digest(vals), row_digest([d[c] for c in tcols]), r[0]))
            else:
                ups.append((row_digest(vals), r[0]))
        sql = (f"UPDATE {table} SET row_hash=?, txt_hash=? WHERE rowid=?" if tcols else f"UPDATE {table} SET row_hash=? WHERE rowid=?")
        con.executemany(sql, ups)
        con.commit()
        last, n = rows[-1][0], n + len(rows)
    _meta_set(con, table, digest_version=DIGEST_VERSION)
    con.commit()
    log(f"  rehash {table}: {n:,} rows")
    return n


def create_indexes(con, log=print):
    t0 = time.time()
    for tbl, name, ddl in [("products", "ix_p_id", "products(id)"), ("comments", "ix_c_id", "comments(id)"),
                           ("comments", "ix_c_pid", "comments(product_id)"), ("comments", "ix_c_txt", "comments(txt_hash)")]:
        if table_exists(con, tbl):
            con.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {ddl}")
            log(f"  index {name} {time.time()-t0:.0f}s")
    con.commit()


# ----------------------------------------------------------------------------- Jalali calendar
FA_MONTHS = {"فروردین": 1, "اردیبهشت": 2, "خرداد": 3, "تیر": 4, "مرداد": 5, "شهریور": 6,
             "مهر": 7, "آبان": 8, "آذر": 9, "دی": 10, "بهمن": 11, "اسفند": 12}
_DIGIT_MAP = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}
_DIGIT_MAP.update({ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")})
DATE_RE = re.compile(r"^\s*(\d{1,2})\s+(\S+)\s+(\d{4})\s*$")


def jalali_leap(y):
    """33-year arithmetic rule; valid for the observed 1395-1402 range (and well beyond)."""
    return (y % 33) in (1, 5, 9, 13, 17, 22, 26, 30)


def jalali_month_len(y, m):
    return 31 if m <= 6 else (30 if m <= 11 else (30 if jalali_leap(y) else 29))


def jalali_to_gregorian(jy, jm, jd):
    jy += 1595
    days = -355668 + (365 * jy) + ((jy // 33) * 8) + (((jy % 33) + 3) // 4) + jd
    days += (jm - 1) * 31 if jm < 7 else ((jm - 7) * 30) + 186
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = (gy % 4 == 0 and gy % 100 != 0) or gy % 400 == 0
    sal = [0, 31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    gm = 0
    while gm < 13 and gd > sal[gm]:
        gd -= sal[gm]
        gm += 1
    return gy, gm, gd


def parse_jalali(s):
    """Return (status, (jy,jm,jd)|None). status: ok | blank | nan | bad_format | bad_month | bad_day."""
    if s == "":
        return "blank", None
    if s == "nan":
        return "nan", None
    m = DATE_RE.match(s.translate(_DIGIT_MAP))
    if not m:
        return "bad_format", None
    d, mn, y = int(m.group(1)), m.group(2).replace("ي", "ی").replace("ك", "ک"), int(m.group(3))
    mo = FA_MONTHS.get(mn)
    if mo is None:
        return "bad_month", None
    if d < 1 or d > jalali_month_len(y, mo):
        return "bad_day", (y, mo, d)
    return "ok", (y, mo, d)


def date_shape(s):
    t = re.sub(r"\d", "9", s.translate(_DIGIT_MAP))
    return re.sub(r"[^\W\d_]+", lambda m: "M" if m.group(0) in FA_MONTHS else "X", t)


# ----------------------------------------------------------------------------- numeric / text profiling
NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
QS = [0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1]


class NumAcc:
    """Numeric profile of a RAW string column. Non-finite values (e.g. '1e999') are counted as invalid."""

    def __init__(self, keep=True):
        self.ok = self.nan = self.blank = self.bad = self.nonfinite = self.zero = self.neg = self.nonint = 0
        self.bad_examples, self.keep = [], keep
        self.arr = array.array("d")
        self.mn, self.mx = float("inf"), float("-inf")

    def add(self, s):
        if s == "":
            self.blank += 1
        elif s == "nan":
            self.nan += 1
        elif not NUM_RE.match(s):
            self.bad += 1
            if len(self.bad_examples) < 10:
                self.bad_examples.append(s[:40])
        else:
            v = float(s)
            if not math.isfinite(v):
                self.nonfinite += 1
                if len(self.bad_examples) < 10:
                    self.bad_examples.append(s[:40])
                return
            self.ok += 1
            if v == 0:
                self.zero += 1
            elif v < 0:
                self.neg += 1
            if not v.is_integer():
                self.nonint += 1
            if v < self.mn:
                self.mn = v
            if v > self.mx:
                self.mx = v
            if self.keep:
                self.arr.append(v)

    def summary(self, log_hist=None):
        import numpy as np
        d = {"valid_numeric": self.ok, "literal_nan": self.nan, "empty_string": self.blank,
             "non_numeric": self.bad, "non_finite": self.nonfinite, "invalid_examples": self.bad_examples,
             "zeros": self.zero, "negatives": self.neg, "non_integer": self.nonint,
             "min": self.mn if self.ok else None, "max": self.mx if self.ok else None}
        if self.keep and self.ok:
            a = np.frombuffer(self.arr, dtype=np.float64)
            q = np.quantile(a, QS)
            d["quantiles"] = {str(k): float(v) for k, v in zip(QS, q)}
            d["mean"], d["std"] = float(a.mean()), float(a.std())
            sd = a.std()
            d["skewness"] = float((((a - a.mean()) / sd) ** 3).mean()) if sd > 0 else 0.0
            pos = a[a > 0]
            d["positive_count"] = int(pos.size)
            if log_hist and pos.size:
                h, edges = np.histogram(np.log10(pos), bins=log_hist["bins"], range=log_hist["range"])
                d["log10_hist"] = {"counts": h.tolist(), "edges": [round(float(e), 3) for e in edges]}
        return d


class CappedCounter:
    """Counter with a cap on tracked keys. Rows whose key is new after the cap are counted in `other`
    (NOT as a key), so 'distinct' is exact only when `exact` is True; top-k is then over tracked keys only."""
    __slots__ = ("c", "cap", "other")

    def __init__(self, cap=200000):
        self.c, self.cap, self.other = collections.Counter(), cap, 0

    def add(self, k):
        if k in self.c or len(self.c) < self.cap:
            self.c[k] += 1
        else:
            self.other += 1

    @property
    def exact(self):
        return self.other == 0

    def summary(self, top=25, full_below=3000):
        d = {"distinct_exact": len(self.c) if self.exact else None, "distinct_tracked": len(self.c),
             "complete": self.exact, "overflow_rows_untracked": self.other,
             "total": sum(self.c.values()) + self.other, "top": self.c.most_common(top)}
        if not self.exact:
            d["top_note"] = "cap reached: top/distinct cover tracked keys only (first-seen bias)"
        if self.exact and len(self.c) <= full_below:
            d["full"] = dict(self.c)
        return d


RX = {
    "arabic_yeh_or_alef_maksura": re.compile("[\u064a\u0649]"), "arabic_kaf": re.compile("\u0643"),
    "zwnj": re.compile("\u200c"), "tatweel": re.compile("\u0640"), "diacritics": re.compile("[\u064b-\u0652\u0670]"),
    "fa_digits": re.compile("[\u06f0-\u06f9]"), "ar_digits": re.compile("[\u0660-\u0669]"),
    "url": re.compile(r"https?://|www\."), "html": re.compile(r"<[a-zA-Z/][^>]*>|&[a-z]{2,6};"),
    "emoji": re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]"), "repeat4": re.compile(r"(.)\1{3,}"),
    "other_zero_width": re.compile("[\u200b\u200d\u200e\u200f\ufeff]"),
    "control_chars": re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]"),
}
RX_FA = re.compile("[\u0600-\u06ff]")
RX_LATIN = re.compile("[A-Za-z]")
HIST_LEN = {"bins": 40, "range": (0, 4)}


def text_flags(s, counters):
    for k, rx in RX.items():
        if rx.search(s):
            counters[k] += 1
    fa, la = bool(RX_FA.search(s)), bool(RX_LATIN.search(s))
    counters["script:" + ("fa_only" if fa and not la else "latin_only" if la and not fa else "mixed" if fa and la else "neither")] += 1


def list_shape(v):
    if v == "":
        return "empty_string"
    if v == "nan":
        return "literal_nan"
    if not v.strip():
        return "whitespace"
    st = v.strip()
    h = st[:2]
    if st.startswith("{"):
        return "dict_literal"
    if h.startswith("[{"):
        return "list_of_dicts"
    if h in ("['", "[\""):
        return "list_literal_" + ("single_quote" if h[1] == "'" else "double_quote")
    if h.startswith("[]"):
        return "empty_list"
    if h.startswith("["):
        return "list_other"
    return "plain_text"


def parse_list_field(v, max_len=20000):
    """json -> ast.literal_eval fallback (never eval). Returns (status, value|None).
    status: ok_list | ok_dict | not_container:<type> | too_long | parse_error:<Exc>. Raw is never altered."""
    if len(v) > max_len:
        return "too_long", None
    try:
        val = json.loads(v)
    except Exception:
        try:
            val = ast.literal_eval(v)
        except Exception as e:  # ValueError, SyntaxError, MemoryError, RecursionError
            return "parse_error:" + type(e).__name__, None
    if isinstance(val, list):
        return "ok_list", val
    if isinstance(val, dict):
        return "ok_dict", val
    return "not_container:" + type(val).__name__, None


def item_kind(lst):
    if not lst:
        return "empty"
    kinds = {type(x).__name__ for x in lst}
    return next(iter(kinds)) if len(kinds) == 1 else "mixed"


# ----------------------------------------------------------------------------- profile passes
def profile_products(con, log=print, limit=None):
    t0 = time.time()
    cols = ["row_no"] + PRODUCT_COLS
    q = f"SELECT {','.join(chr(34)+c+chr(34) for c in cols)} FROM products" + (f" LIMIT {limit}" if limit else "")
    na = {c: NumAcc() for c in ("Rate", "Rate_cnt", "Price", "min_price_last_month")}
    cnt = {c: CappedCounter() for c in ("Category1", "Category2", "Brand", "Seller", "Is_Fake", "sub_category")}
    id_bad = title_blank = 0
    rate_vs_cnt, tf, price_min_rel = collections.Counter(), collections.Counter(), collections.Counter()
    for r in con.execute(q):
        _, pid, title, rate, rcnt, c1, c2, brand, price, seller, fake, minp, sub = r
        if not pid.isascii() or not pid.isdigit():
            id_bad += 1
        na["Rate"].add(rate); na["Rate_cnt"].add(rcnt); na["Price"].add(price); na["min_price_last_month"].add(minp)
        for k, v in (("Category1", c1), ("Category2", c2), ("Brand", brand), ("Seller", seller), ("Is_Fake", fake), ("sub_category", sub)):
            cnt[k].add(v)
        if rate == "0" and rcnt == "0":
            rate_vs_cnt["rate0_cnt0"] += 1
        elif rate == "0":
            rate_vs_cnt["rate0_cnt_positive" if NUM_RE.match(rcnt) and float(rcnt) > 0 else "rate0_cnt_other"] += 1
        elif rate in ("", "nan"):
            rate_vs_cnt["rate_missing"] += 1
        else:
            rate_vs_cnt["rate_nonzero_cnt0" if rcnt == "0" else "rate_nonzero_cnt_other"] += 1
        if blank_text(title):
            title_blank += 1
        else:
            text_flags(title, tf)
        if NUM_RE.match(price) and NUM_RE.match(minp):
            p, m = float(price), float(minp)
            if math.isfinite(p) and math.isfinite(m):
                price_min_rel["price0" if p == 0 else "min0" if m == 0 else "min<price" if m < p else "min==price" if m == p else "min>price"] += 1
    out = {"id_invalid_non_digit": id_bad, "title_blank_or_nan": title_blank, "title_text_flags": dict(tf),
           "rate_vs_rate_cnt": dict(rate_vs_cnt), "price_vs_min_price": dict(price_min_rel),
           "numeric": {"Rate": na["Rate"].summary(), "Rate_cnt": na["Rate_cnt"].summary({"bins": 30, "range": (0, 6)}),
                       "Price": na["Price"].summary({"bins": 40, "range": (0, 10)}),
                       "min_price_last_month": na["min_price_last_month"].summary({"bins": 40, "range": (0, 10)})},
           "value_counts": {k: v.summary(25) for k, v in cnt.items()},
           "seconds": round(time.time() - t0, 1)}
    out["_full_counters"] = {k: {"complete": cnt[k].exact, "counts": dict(cnt[k].c)} for k in ("Category1", "Category2", "Brand", "sub_category")}
    return out


CMT_COUNTERS = {"status": 1000, "is_buyer": 1000, "rate": 5000, "true_to_size_rate": 5000, "seller_title": 200000,
                "seller_code": 200000, "status_x_rate": 5000, "status_x_buyer": 1000, "date_status": 100,
                "date_shape": 500, "year": 200, "year_month": 2000, "adv_shape": 100, "dis_shape": 100,
                "adv_parse": 300, "dis_parse": 300, "adv_item_kind": 100, "dis_item_kind": 100,
                "adv_items": 100, "dis_items": 100, "dict_keys": 500}


def profile_comments(con, log=print, limit=None, list_sample_every=20):
    """Rules (reported verbatim in the output): list/dict SHAPE is counted on all rows; parsing is done on ALL
    dict-shaped rows and on list-shaped rows with row_no % list_sample_every == 0 (a sample, flagged as such).
    Only dates with status 'ok' enter the range / Gregorian conversion; 'bad_day' is only counted."""
    t0 = time.time()
    q = ("SELECT row_no,id,title,body,created_at,rate,recommendation_status,is_buyer,product_id,advantages,disadvantages,"
         "likes,dislikes,seller_title,seller_code,true_to_size_rate FROM comments" + (f" LIMIT {limit}" if limit else ""))
    na = {c: NumAcc() for c in ("rate", "likes", "dislikes")}   # true_to_size_rate is categorical -> CappedCounter
    C = {k: CappedCounter(cap) for k, cap in CMT_COUNTERS.items()}
    tf_title, tf_body = collections.Counter(), collections.Counter()
    len_arr = {k: array.array("I") for k in ("title", "body", "adv", "dis")}
    blank = collections.Counter()
    id_bad = pid_bad = pid_lead0 = n_out = 0
    outliers, dict_examples, parse_fail_examples, bad_day_examples = [], [], [], []
    prev, descents, dkmin, dkmax, first_dates = None, 0, None, None, []
    for r in con.execute(q):
        (rn, cid, title, body, cat, rate, st, buyer, pid, adv, dis, likes, dislikes, stitle, scode, tts) = r
        if not (cid.isascii() and cid.isdigit()):
            id_bad += 1
        if not (pid.isascii() and pid.isdigit()):
            pid_bad += 1
        elif len(pid) > 1 and pid[0] == "0":
            pid_lead0 += 1
        for k, a in (("rate", rate), ("likes", likes), ("dislikes", dislikes)):
            na[k].add(a)
        if NUM_RE.match(rate):
            fv = float(rate)
            if math.isfinite(fv) and (fv > 5 or fv < 0):
                n_out += 1
                if len(outliers) < 1000:
                    outliers.append({"row_no": rn, "id": cid, "product_id": pid, "rate": rate, "status": st})
        C["status"].add(st); C["is_buyer"].add(buyer); C["rate"].add(rate); C["true_to_size_rate"].add(tts)
        C["seller_title"].add(stitle); C["seller_code"].add(scode)
        C["status_x_rate"].add(f"{st}|{rate}"); C["status_x_buyer"].add(f"{st}|{buyer}")
        ds, d = parse_jalali(cat)
        C["date_status"].add(ds); C["date_shape"].add(date_shape(cat))
        if ds == "ok":
            key = d[0] * 10000 + d[1] * 100 + d[2]
            if prev is not None and key < prev:
                descents += 1
            prev = key
            dkmin = key if dkmin is None or key < dkmin else dkmin
            dkmax = key if dkmax is None or key > dkmax else dkmax
            C["year"].add(d[0]); C["year_month"].add(f"{d[0]}-{d[1]:02d}")
            if len(first_dates) < 5:
                first_dates.append([cat, list(jalali_to_gregorian(*d))])
        elif ds == "bad_day" and len(bad_day_examples) < 10:
            bad_day_examples.append(cat[:40])
        for nm, v in (("title", title), ("body", body), ("adv", adv), ("dis", dis)):
            if blank_text(v):
                blank[nm] += 1
        if not blank_text(title):
            text_flags(title, tf_title)
        if not blank_text(body):
            text_flags(body, tf_body)
        len_arr["title"].append(0 if blank_text(title) else len(title)); len_arr["body"].append(0 if blank_text(body) else len(body))
        len_arr["adv"].append(len(adv)); len_arr["dis"].append(len(dis))
        for nm, v in (("adv", adv), ("dis", dis)):
            sh = list_shape(v)
            C[nm + "_shape"].add(sh)
            dict_shaped = sh in ("dict_literal", "list_of_dicts")
            if dict_shaped or (sh.startswith("list_") and rn % list_sample_every == 0):
                status, val = parse_list_field(v)
                C[nm + "_parse"].add(("dict_shaped:" if dict_shaped else "list_sample:") + status)
                if status == "ok_list":
                    C[nm + "_item_kind"].add(item_kind(val)); C[nm + "_items"].add(min(len(val), 10))
                    if dict_shaped and val and isinstance(val[0], dict):
                        for kk in val[0]:
                            C["dict_keys"].add(f"{nm}:list_of_dicts:{kk}")
                elif status == "ok_dict":
                    for kk in val:
                        C["dict_keys"].add(f"{nm}:dict:{kk}")
                elif len(parse_fail_examples) < 8:
                    parse_fail_examples.append({"field": nm, "row_no": rn, "status": status, "raw_head": v[:120]})
                if dict_shaped and len(dict_examples) < 12:
                    dict_examples.append({"field": nm, "row_no": rn, "shape": sh, "parse_status": status, "raw_head": v[:160]})
        if rn % 1000000 == 0:
            log(f"  profile comments {rn:,} {time.time()-t0:.0f}s rss={peak_rss_mb()}MB")
    import numpy as np
    lens = {}
    for k, a in len_arr.items():
        arr = np.frombuffer(a, dtype=np.uint32)
        nz = arr[arr > 0]
        entry = {"n": int(arr.size), "zero_or_blank": int((arr == 0).sum()), "quantiles_nonzero": {}, "log10_hist": {}}
        if nz.size:
            entry["quantiles_nonzero"] = {str(q): float(v) for q, v in zip(QS, np.quantile(nz, QS))}
            h, edges = np.histogram(np.log10(nz), bins=40, range=(0, 4.5))
            entry["log10_hist"] = {"counts": h.tolist(), "edges": [round(float(e), 3) for e in edges]}
        lens[k] = entry
    return {"id_invalid_non_digit": id_bad, "product_id_invalid_non_digit": pid_bad, "product_id_leading_zero": pid_lead0,
            "numeric": {k: v.summary({"bins": 30, "range": (0, 5)} if k in ("likes", "dislikes") else None) for k, v in na.items()},
            "rate_out_of_0_5_range": outliers[:30], "rate_out_of_0_5_range_count": n_out,
            "counters": {k: v.summary(60) for k, v in C.items()},
            "dates": {"min_key": dkmin, "max_key": dkmax, "descents_in_file_order": descents, "first_parsed": first_dates,
                      "bad_day_examples": bad_day_examples,
                      "range_rule": "only status 'ok' dates enter min/max, year counters and Gregorian conversion",
                      "calendar": "Jalali (33-year arithmetic rule); month names mapped explicitly"},
            "blank_or_nan_text": dict(blank), "blank_text_rule": "empty, whitespace-only, 'nan' in any case/padding",
            "text_flags_title": dict(tf_title), "text_flags_body": dict(tf_body), "lengths": lens,
            "dict_or_listofdict_examples_first12": dict_examples, "list_parse_failure_examples": parse_fail_examples,
            "list_parse_rule": (f"shape counted on ALL rows; parse tested on ALL dict-shaped rows and on list-shaped rows with "
                                f"row_no % {list_sample_every} == 0 (sample); *_parse keys are prefixed dict_shaped:/list_sample:"),
            "seconds": round(time.time() - t0, 1)}

# ----------------------------------------------------------------------------- relational checks (SQL, out-of-core)
def _one(con, sql, *a):
    return con.execute(sql, a).fetchone()[0]


def dup_report(con, table, cols):
    """Duplicate-id analysis. Hash equality is only a CANDIDATE; exactness is verified on the real columns:
    a group is 'exact-identical' only if row_hash is equal AND every column has exactly one distinct value."""
    data = [c for c in cols if c != "id"]
    n = _one(con, f"SELECT COUNT(*) FROM {table}")
    g = con.execute("SELECT COUNT(*), COALESCE(SUM(c-1),0), COALESCE(SUM(d=1),0), COALESCE(SUM(d>1),0), COALESCE(MAX(c),0) "
                    f"FROM (SELECT id, COUNT(*) c, COUNT(DISTINCT row_hash) d FROM {table} GROUP BY id HAVING c>1)").fetchone()
    differs = " OR ".join(f'COUNT(DISTINCT "{c}")>1' for c in data)
    hash_equal_payload_differs = _one(con, f"SELECT COUNT(*) FROM (SELECT id FROM {table} GROUP BY id "
                                           f"HAVING COUNT(*)>1 AND COUNT(DISTINCT row_hash)=1 AND ({differs}))")
    rep = {"rows": n, "distinct_id": _one(con, f"SELECT COUNT(DISTINCT id) FROM {table}"),
           "duplicate_id_groups": g[0], "extra_occurrences_after_first": g[1],
           "groups_exact_identical_verified": g[2] - hash_equal_payload_differs,
           "groups_hash_equal_but_payload_differs": hash_equal_payload_differs,
           "groups_with_conflicting_content": g[3], "max_group_size": g[4]}
    if g[3]:
        expr = ",".join(f'SUM(x."{c}" > 1)' for c in data)
        sql = (f"SELECT {expr} FROM (SELECT " + ",".join(f'COUNT(DISTINCT "{c}") AS "{c}"' for c in data)
               + f" FROM {table} WHERE id IN (SELECT id FROM {table} GROUP BY id HAVING COUNT(DISTINCT row_hash)>1) GROUP BY id) x")
        rep["conflicting_groups_differing_columns"] = {c: int(v or 0) for c, v in zip(data, con.execute(sql).fetchone())}
    return rep


def relational_checks(con, log=print):
    t0 = time.time()
    hp, hc = table_exists(con, "products"), table_exists(con, "comments")
    out = {"have_products": hp, "have_comments": hc}
    if hp:
        out["products"] = dup_report(con, "products", PRODUCT_COLS)
    if hc:
        out["comments"] = dup_report(con, "comments", COMMENT_COLS)
        out["comments"]["product_id_distinct"] = _one(con, "SELECT COUNT(DISTINCT product_id) FROM comments")
    log(f"  dup reports {time.time()-t0:.0f}s")
    if hp and hc:
        out["orphans"] = {
            "comments_total": out["comments"]["rows"],
            "orphan_comment_rows": _one(con, "SELECT COUNT(*) FROM comments c WHERE NOT EXISTS (SELECT 1 FROM products p WHERE p.id=c.product_id)"),
            "orphan_distinct_product_ids": _one(con, "SELECT COUNT(DISTINCT product_id) FROM comments c WHERE NOT EXISTS (SELECT 1 FROM products p WHERE p.id=c.product_id)"),
            "distinct_products_with_comments": _one(con, "SELECT COUNT(*) FROM (SELECT DISTINCT id FROM products p WHERE EXISTS (SELECT 1 FROM comments c WHERE c.product_id=p.id))")}
        out["orphans"]["distinct_products_without_comments"] = out["products"]["distinct_id"] - out["orphans"]["distinct_products_with_comments"]
        log(f"  orphans {time.time()-t0:.0f}s")
        out["join_inflation_if_raw_products_used"] = _one(
            con, "SELECT COALESCE(SUM(cc.n*(pp.c-1)),0) FROM (SELECT id, COUNT(*) c FROM products GROUP BY id HAVING c>1) pp "
                 "JOIN (SELECT product_id, COUNT(*) n FROM comments GROUP BY product_id) cc ON cc.product_id=pp.id")
        out["comments_referencing_duplicated_product_ids"] = _one(
            con, "SELECT COALESCE(SUM(cc.n),0) FROM (SELECT id FROM products GROUP BY id HAVING COUNT(*)>1) pp "
                 "JOIN (SELECT product_id, COUNT(*) n FROM comments GROUP BY product_id) cc ON cc.product_id=pp.id")
    else:
        out["orphans"] = None
        out["orphans_note"] = "needs BOTH tables in the store; not computed"
    if hc:
        import numpy as np
        a = np.array(sorted(r[0] for r in con.execute("SELECT COUNT(*) FROM comments GROUP BY product_id")), dtype=np.int64)[::-1]
        tot = int(a.sum())
        out["comments_per_product"] = {
            "products_with_comments": int(a.size), "quantiles": {str(q): float(v) for q, v in zip(QS, np.quantile(a, QS))},
            "mean": float(a.mean()), "max": int(a[0]),
            "share_in_top_1pct_products": float(a[: max(1, a.size // 100)].sum() / tot),
            "share_in_top_10pct_products": float(a[: max(1, a.size // 10)].sum() / tot),
            "products_with_1_comment": int((a == 1).sum()), "products_with_ge_10": int((a >= 10).sum()),
            "products_with_ge_100": int((a >= 100).sum())}
        no_text = "title IN ('nan','') AND body IN ('nan','') AND advantages IN ('nan','') AND disadvantages IN ('nan','')"
        off = ",".join(f"'{x}'" for x in OFFICIAL_LABELS)
        td = {"rows_with_no_text_at_all_strict_nan": _one(con, f"SELECT COUNT(*) FROM comments WHERE {no_text}")}
        g = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(c),0), COALESCE(SUM(lab>1),0), COALESCE(SUM(offl>1),0), COALESCE(SUM(c-1),0), COALESCE(MAX(c),0), "
            "COALESCE(SUM(collide),0) FROM (SELECT COUNT(*) c, COUNT(DISTINCT recommendation_status) lab, "
            f"COUNT(DISTINCT CASE WHEN recommendation_status IN ({off}) THEN recommendation_status END) offl, "
            "(COUNT(DISTINCT title)>1 OR COUNT(DISTINCT body)>1 OR COUNT(DISTINCT advantages)>1 OR COUNT(DISTINCT disadvantages)>1) collide "
            f"FROM comments WHERE NOT ({no_text}) GROUP BY txt_hash HAVING c>1)").fetchone()
        td.update({"duplicate_text_groups": g[0], "rows_in_duplicate_groups": g[1],
                   "groups_with_differing_raw_status": g[2], "groups_with_conflicting_official_labels": g[3],
                   "extra_rows_beyond_first": g[4], "max_group_size": g[5],
                   "groups_hash_equal_but_text_differs": g[6],
                   "note": "candidate = equal 128-bit hash of the 4 raw text fields; verified against real columns "
                           "(groups_hash_equal_but_text_differs must be 0 to call them exact); near-duplicates not measured"})
        out["text_duplicates_raw"] = td
    out["seconds"] = round(time.time() - t0, 1)
    return out

# ----------------------------------------------------------------------------- synthetic fixture (tests / smoke)
def make_fixture(outdir):
    """Small synthetic CSVs covering the known defects. Returns (products_csv, comments_csv)."""
    os.makedirs(outdir, exist_ok=True)
    P = [
        ["1", "گوشی موبایل مدل A52", "85", "120", "موبایل", "گوشی", "سامسونگ", "150000000", "دیجی‌کالا", "False", "0", "x"],
        ["2", "کتاب", "90", "10", "کتاب", "ادبیات", "نشر", "50000", "فروشنده", "False", "0", "y"],
        ["2", "کتاب", "90", "10", "کتاب", "ادبیات", "نشر", "50000", "فروشنده", "False", "0", "y"],
        ["3", "هدفون", "70", "5", "صوتی", "هدفون", "برند", "900000", "فروشنده", "False", "0", "z"],
        ["3", "هدفون", "70", "5", "صوتی", "هدفون", "برند", "999999", "فروشنده", "False", "0", "z"],
        ["4", "مدل ۱۲۳", "nan", "0", "a", "b", "c", "1e999", "s", "True", "nan", "q"],
        [" 5", " nan ", "0", "0", "a", "b", "c", "0", "s", "False", "0", "q"],
        ["6", "عنوان\nدو خطی", "50", "2", "a", "b", "c", "100", "s", "False", "100", "q"],
    ]
    base = ["10", "عنوان", "متن خوب", "۱۲ مهر ۱۴۰۰", "5", "recommended", "buyer", "1", "['خوب', 'ارزان']", "nan", "2", "0", "s", "c1", "nan"]
    def C(**kw):
        r = dict(zip(COMMENT_COLS, base)); r.update(kw); return [r[c] for c in COMMENT_COLS]
    Cm = [C(id="10"), C(id="11", rate="4.5", recommendation_status="not_recommended", product_id="1", body="بد", advantages="[{'a': 1}]"),
          C(id="12", rate="2500", recommendation_status="no_idea", product_id="2", advantages="123", true_to_size_rate="2"),
          C(id="13", created_at="31 اسفند 1400", product_id="3", advantages="{'x': 1}", disadvantages="['unclosed"),
          C(id="14", created_at="32 فروردین 1400", product_id="99", recommendation_status="nan"),
          C(id="15", product_id="1", body="متن\nچندخطی", created_at="nan", rate="nan"),
          C(id="10"),  # exact duplicate comment id (identical row)
          C(id="16", product_id="2", title="عنوان", body="متن خوب"),  # same text, different id
          C(id="17", product_id="2", title="عنوان", body="متن خوب", recommendation_status="not_recommended")]
    pp, cp = os.path.join(outdir, "products.csv"), os.path.join(outdir, "comments.csv")
    for p, cols, rows in ((pp, PRODUCT_COLS, P), (cp, COMMENT_COLS, Cm)):
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)
    return pp, cp

# ----------------------------------------------------------------------------- CLI
def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def cmd_verify(args, log=print):
    res = {}
    for name, p in (("comments", args.comments_csv), ("products", args.products_csv)):
        if not p:
            res[name] = "skipped: no path"
            continue
        sha = sha256_file(p)
        res[name] = {"file": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha,
                     "matches_reference": sha == REF_SHA256[name]}
        log(f"{name}: sha256={sha} matches_reference={sha == REF_SHA256[name]}")
    return res


def cmd_run(args, log=print):
    mode = args.mode
    limit = args.limit if args.limit is not None else (20000 if mode == "smoke" else None)
    work = os.path.abspath(args.workdir)
    os.makedirs(os.path.join(work, "tmp"), exist_ok=True)
    os.environ["SQLITE_TMPDIR"] = os.path.join(work, "tmp")
    db = os.path.join(work, "smoke.sqlite" if mode == "smoke" else "digikala.sqlite")
    ck = lambda name: os.path.join(work, f"checkpoints_{mode}", name)
    stages = [s.strip() for s in args.stages.split(",")]
    inputs = {"comments": (args.comments_csv, COMMENT_COLS, TEXT_COLS), "products": (args.products_csv, PRODUCT_COLS, None)}
    con = connect(db, args.fast_unsafe)
    manifest = {"pipeline_version": PIPELINE_VERSION, "digest_version": DIGEST_VERSION, "rules_version": RULES_VERSION,
                "mode": mode, "limit": limit, "started_utc": now_utc(), "stages": {}}
    if "ingest" in stages:
        for tbl, (p, cols, txt) in inputs.items():
            if not p:
                manifest["stages"][f"ingest_{tbl}"] = "skipped: no input path"
                continue
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            sha = sha256_file(p) if args.verify_sha else None
            st, stats = store_status(con, tbl, p, limit, sha)
            if st == "needs_rehash":
                log(f"{tbl}: digest version changed -> rehash from stored raw TEXT (no CSV re-read)")
                rehash(con, tbl, txt, log=log)
                st = "valid"
            if st == "valid" and not args.force:
                log(f"{tbl}: reuse valid store ({stats['rows_loaded']:,} rows)")
                manifest["stages"][f"ingest_{tbl}"] = "reused"
            else:
                need = args.min_free_gb or estimate_need_gb(os.path.getsize(p))
                log(f"{tbl}: ingest (store status={st}); free disk {check_disk(work, need)} GiB >= ~{need}")
                stats = ingest_csv(p, tbl, cols, con, limit=limit, text_cols=txt, log=log, sha256=sha)
                manifest["stages"][f"ingest_{tbl}"] = "ingested"
            _write_json(ck(f"ingest_{tbl}.json"), stats)
        create_indexes(con, log)
    for tbl, fn in (("comments", profile_comments), ("products", profile_products)):
        if "profile" not in stages or not table_exists(con, tbl):
            continue
        meta = con.execute("SELECT input_bytes, limit_rows, digest_version FROM ingest_meta WHERE tbl=? AND status='complete'", (tbl,)).fetchone()
        key = {"input_bytes": meta[0], "limit": meta[1], "digest_version": meta[2], "rules_version": RULES_VERSION}
        old = _read_json(ck(f"profile_{tbl}.json"))
        if old and old.get("_key") == key and not args.force:
            manifest["stages"][f"profile_{tbl}"] = "reused"
            continue
        log(f"profile {tbl}")
        res = fn(con, log=log, limit=limit)
        full = res.pop("_full_counters", None)
        if full is not None:
            _write_json(ck(f"profile_{tbl}_counters.json"), full)
        res["_key"] = key
        _write_json(ck(f"profile_{tbl}.json"), res)
        manifest["stages"][f"profile_{tbl}"] = "computed"
    if "relations" in stages:
        create_indexes(con, log)
        log("relational checks")
        res = relational_checks(con, log=log)
        _write_json(ck("relations.json"), res)
        manifest["stages"]["relations"] = "computed"
    manifest["finished_utc"] = now_utc()
    manifest["peak_rss_mb"] = peak_rss_mb()
    _write_json(ck("run_manifest.json"), manifest)
    con.close()
    return manifest


def build_parser():
    env = os.environ.get
    ap = argparse.ArgumentParser(prog="data_pipeline", description="Digikala section-1 data pipeline (no models).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--comments-csv", default=env("DIGIKALA_COMMENTS_CSV"))
        p.add_argument("--products-csv", default=env("DIGIKALA_PRODUCTS_CSV"))
    v = sub.add_parser("verify", help="SHA-256 of the input CSVs vs. the reference values")
    common(v)
    r = sub.add_parser("run", help="ingest/profile/relations with checkpoints")
    common(r)
    r.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    r.add_argument("--limit", type=int, default=None, help="rows per table (smoke default 20000, full: all)")
    r.add_argument("--stages", default="ingest,profile,relations")
    r.add_argument("--workdir", default=env("DIGIKALA_WORKDIR", "./work"))
    r.add_argument("--min-free-gb", type=float, default=None)
    r.add_argument("--verify-sha", action="store_true", help="hash inputs and store/compare in the cache key")
    r.add_argument("--fast-unsafe", action="store_true", help="journal/sync OFF: faster, crash can corrupt the DB")
    r.add_argument("--force", action="store_true", help="ignore caches")
    f = sub.add_parser("make-fixture", help="write the tiny synthetic CSVs")
    f.add_argument("--out", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "make-fixture":
        print(*make_fixture(args.out))
    else:
        if not (args.comments_csv or args.products_csv):
            print("error: give --comments-csv and/or --products-csv (or DIGIKALA_*_CSV env vars)", file=sys.stderr)
            return 2
        m = cmd_run(args)
        print(json.dumps(m["stages"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
