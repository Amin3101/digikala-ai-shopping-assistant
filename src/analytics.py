import ast
import csv
import sqlite3
from pathlib import Path

import pandas as pd

from src.review_retrieval import retrieve_reviews
from src.text_processing import clean_text, normalize_text

TOPICS = {
    'بسته بندی': ('بسته بندی', 'بسته بند'),
    'قیمت': ('قیمت', 'گرون', 'گران', 'ارزان'),
    'کیفیت': ('کیفیت', 'جنس'),
    'دوام': ('دوام', 'شکست', 'خراب', 'ماندگاری'),
    'اندازه': ('اندازه', 'سایز'),
    'رنگ': ('رنگ',),
    'ارسال': ('ارسال', 'تحویل'),
}


                                                                              
                                                     
_REVIEW_VECTOR_INDEX = None
_REVIEW_VECTOR_INDEX_ATTEMPTED = False


def _load_review_vector_index():
    global _REVIEW_VECTOR_INDEX, _REVIEW_VECTOR_INDEX_ATTEMPTED
    if _REVIEW_VECTOR_INDEX_ATTEMPTED:
        return _REVIEW_VECTOR_INDEX
    _REVIEW_VECTOR_INDEX_ATTEMPTED = True
    try:
        from src.vector_index import ReviewVectorIndex
        index = ReviewVectorIndex()
        index.load()
        _REVIEW_VECTOR_INDEX = index
    except (ImportError, FileNotFoundError, OSError, RuntimeError, ValueError):
        _REVIEW_VECTOR_INDEX = None
    return _REVIEW_VECTOR_INDEX


def _hybrid_evidence(db, product_id, question, limit, vector_index=None):
    if vector_index is None:
        vector_index = _load_review_vector_index()
    if vector_index is None:
        return None
    from src.hybrid_retrieval import retrieve_hybrid_reviews
    return retrieve_hybrid_reviews(
        db=db, product_id=product_id, query=question,
        vector_index=vector_index, limit=limit,
    )


def _parse_item_list(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple)):
        parsed = list(value)
    else:
        try:
            parsed_value = ast.literal_eval(str(value))
            parsed = list(parsed_value) if isinstance(parsed_value, (list, tuple)) else [parsed_value]
        except (ValueError, SyntaxError):
            parsed = [value]
    ignored = {'ندارد', 'ندارم', 'نداره', 'هیچ', 'هیچی', '-', '.'}
    cleaned = [clean_text(x) for x in parsed]
    return [x for x in cleaned if x and x not in ignored]


def topics(text):
    text = normalize_text(text)
    return [topic for topic, terms in TOPICS.items() if any(normalize_text(t) in text for t in terms)]


def _row_value(row, *names, default=''):
    for name in names:
        if name not in row:
            continue
        value = row[name]
        if value is None:
            continue
        if not isinstance(value, (list, tuple, dict)):
            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass
        return value
    return default


def _review_rows(source, batch_size=50_000):
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == '.parquet':
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=batch_size):
                yield from batch.to_pylist()
        else:
            with path.open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                required = {'id', 'product_id', 'recommendation_status', 'title', 'body', 'advantages', 'disadvantages'}
                missing = required - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(f'Missing review columns: {missing}')
                yield from reader
    elif isinstance(source, pd.DataFrame):
        yield from source.to_dict(orient='records')
    else:
        raise TypeError('comments must be a CSV path, Parquet path, or pandas DataFrame')


def _insert_review(db, row):
    rid = _row_value(row, 'id')
    pid = _row_value(row, 'product_id')
    if rid == '' or pid == '':
        return False
    rid, pid = str(rid), str(pid)
    title = _row_value(row, 'title_clean', 'title')
    body = _row_value(row, 'body_clean', 'body')
    quote = ' | '.join(str(x).strip() for x in (title, body) if str(x or '').strip())
    status = str(_row_value(row, 'recommendation_status', default='') or '').strip()

    advantages = _row_value(row, 'advantages_list', 'advantages', default=[])
    disadvantages = _row_value(row, 'disadvantages_list', 'disadvantages', default=[])
    if isinstance(advantages, str):
        advantages = _parse_item_list(advantages)
    if isinstance(disadvantages, str):
        disadvantages = _parse_item_list(disadvantages)
    if not isinstance(advantages, (list, tuple)):
        advantages = []
    if not isinstance(disadvantages, (list, tuple)):
        disadvantages = []

    pros = [normalize_text(x) for x in advantages if str(x).strip()]
    cons = [normalize_text(x) for x in disadvantages if str(x).strip()]
    searchable = ' '.join(x for x in [normalize_text(quote), *pros, *cons] if x)

    cur = db.execute(
        """INSERT OR IGNORE INTO review(id,pid,status,quote,searchable)
           SELECT ?,?,?,?,? WHERE EXISTS (SELECT 1 FROM products WHERE id=?)""",
        (rid, pid, status, quote, searchable, pid),
    )
    if cur.rowcount == 0:
        return False

    for sign, phrases in (('advantages', advantages), ('disadvantages', disadvantages)):
        for raw_phrase in phrases:
            phrase = str(raw_phrase).strip()
            if not phrase:
                continue
            matched_topics = topics(phrase)
            for topic in matched_topics or [normalize_text(phrase)]:
                db.execute(
                    'INSERT OR IGNORE INTO aspect(pid,rid,sign,topic,phrase) VALUES (?,?,?,?,?)',
                    (pid, rid, sign, topic, phrase),
                )
    return True


def import_reviews(db, source):
    
    with db:
        db.execute('DROP TABLE IF EXISTS review_fts')
        db.execute('DROP TABLE IF EXISTS aspect')
        db.execute('DROP TABLE IF EXISTS review')
        db.execute('CREATE TABLE review(id TEXT PRIMARY KEY, pid TEXT NOT NULL, status TEXT, quote TEXT, searchable TEXT)')
        db.execute('''CREATE TABLE aspect(
            pid TEXT NOT NULL, rid TEXT NOT NULL, sign TEXT NOT NULL, topic TEXT NOT NULL,
            phrase TEXT NOT NULL, PRIMARY KEY(rid,sign,topic)
        ) WITHOUT ROWID''')
        db.execute('''CREATE VIRTUAL TABLE review_fts USING fts5(
            review_id UNINDEXED, product_id UNINDEXED, searchable, tokenize='unicode61'
        )''')
        count = 0
        for row in _review_rows(source):
            count += int(_insert_review(db, row))
        db.execute('CREATE INDEX idx_review_product_status ON review(pid,status)')
        db.execute('CREATE INDEX idx_aspect_product_sign_topic ON aspect(pid,sign,topic)')
        db.execute('INSERT INTO review_fts(review_id,product_id,searchable) SELECT id,pid,searchable FROM review')
        db.execute("INSERT INTO review_fts(review_fts) VALUES('optimize')")
    print(f'Indexed {count:,} reviews with review_fts')
    return count


def records(db, sql, args):
    cur = db.execute(sql, args)
    return [dict(zip([d[0] for d in cur.description], r)) for r in cur]


def groups(db, scope, args, sign, selected=()):
    if selected:
        scope += ' AND a.topic IN (' + ','.join('?' for _ in selected) + ')'
        args = [*args, *selected]
    ranks = records(db, f'''SELECT a.topic, count(*) AS mentions, min(a.rid) AS review_id
        FROM aspect a JOIN products p ON a.pid=p.id WHERE {scope} AND a.sign=?
        GROUP BY a.topic ORDER BY mentions DESC,a.topic LIMIT 5''', [*args, sign])
    for r in ranks:
        r['quote'] = db.execute(
            'SELECT phrase FROM aspect WHERE rid=? AND sign=? AND topic=? ORDER BY phrase LIMIT 1',
            (r['review_id'], sign, r['topic'])
        ).fetchone()[0]
    return ranks


STATS = "count(r.id) AS reviews, count(CASE WHEN status='recommended' THEN 1 END) AS yes, count(CASE WHEN status IN ('recommended','not_recommended') THEN 1 END) AS votes"


def profile(db, pid):
    facts = records(db, 'SELECT id,title_display,brand,price,rating,rating_count FROM products WHERE id=?', [str(pid)])
    if not facts:
        raise ValueError(f'شناسه محصول پیدا نشد: {pid}')
    s = records(db, f'SELECT {STATS} FROM review r WHERE pid=?', [str(pid)])[0]
    votes = records(db, "SELECT min(id) AS id,status FROM review WHERE pid=? AND status IN ('recommended','not_recommended') GROUP BY status ORDER BY status", [str(pid)])
    vote_rate = (100.0 * s['yes'] / s['votes']) if s['votes'] else None
    return {
        'اطلاعات کاتالوگ': facts[0],
        'مقیاس امتیاز کاتالوگ': 'از ۱۰۰',
        'آمار نظرها': {
            **s,
            'رأی منفی': s['votes'] - s['yes'],
            'درصد رأی پیشنهاد خرید': round(vote_rate, 2) if vote_rate is not None else None,
        },
        'نمونه رأی‌ها': votes,
        'مزایای ثبت‌شده': groups(db, 'p.id=?', [str(pid)], 'advantages'),
        'معایب ثبت‌شده': groups(db, 'p.id=?', [str(pid)], 'disadvantages'),
    }


def answer(db, pid, question, review_limit=8, vector_index=None):
 
    db.row_factory = sqlite3.Row
    p = profile(db, pid)
    q = normalize_text(question)
    ts = topics(q)

    if any(t in q for t in ('ارزش خرید', 'می ارزه', 'بخرم', 'پیشنهاد خرید')):
        stats = p['آمار نظرها']
        votes = int(stats['votes'] or 0)
        positive_votes = int(stats['yes'] or 0)
        negative_votes = votes - positive_votes
        positive_rate = (
            round(100.0 * positive_votes / votes, 2)
            if votes else None
        )

                                                                           
                                                                               
        value_query = 'قیمت ارزش خرید گرون گران ارزان به صرفه تعداد بسته'
        value_evidence = _hybrid_evidence(
            db, pid, value_query, review_limit, vector_index=vector_index
        )
        retrieval_method = 'hybrid_rag'
        if value_evidence is None:
            value_evidence = retrieve_reviews(
                db, pid, value_query, limit=review_limit
            )
            retrieval_method = 'lexical_fallback'

        vote_summary = (
            f'{positive_votes} از {votes} رأی صریح، پیشنهاد خرید بوده است '
            f'({positive_rate:.2f}٪).'
            if votes else
            'برای این محصول رأی صریح پیشنهاد یا عدم پیشنهاد ثبت نشده است.'
        )

        return {
            'پاسخ': (
                vote_summary
                + ' این آمار فقط رأی‌های صریح را نشان می‌دهد و به‌تنهایی '
                'برای قضاوت درباره ارزش خرید کافی نیست.'
            ),
            'آمار رأی پیشنهاد خرید': {
                'positive_votes': positive_votes,
                'negative_votes': negative_votes,
                'total_explicit_votes': votes,
                'positive_vote_rate_pct': positive_rate,
                'total_review_records': int(stats['reviews'] or 0),
            },
            'شواهد': value_evidence or [],
            'روش بازیابی': retrieval_method if value_evidence else 'no_evidence',
        }

    hybrid_results = _hybrid_evidence(
        db, pid, question, review_limit, vector_index=vector_index
    )
    if hybrid_results:
        return {
            'پاسخ': 'بر اساس نظرهای مرتبط کاربران، شواهد زیر برای این پرسش بازیابی شد.',
            'شواهد': hybrid_results,
            'روش بازیابی': 'hybrid_rag',
            'جزئیات بازیابی': {
                'lexical': sum(r.get('lexical_rank') is not None for r in hybrid_results),
                'semantic': sum(r.get('semantic_rank') is not None for r in hybrid_results),
                'aspect': sum(r.get('aspect_rank') is not None for r in hybrid_results),
                'intent': hybrid_results[0].get('retrieval_intent'),
                'topics': hybrid_results[0].get('query_topics', []),
            },
        }

                                                               
    neg = any(t in q for t in ('ضعف', 'ایراد', 'منفی', 'مشکل', 'ناراضی', 'شکایت', 'عیب', 'معایب'))
    pos = any(t in q for t in ('قوت', 'مزیت', 'راضی', 'مثبت', 'رضایت', 'مزایا'))
    if neg or pos:
        sign = 'disadvantages' if neg else 'advantages'
        rs = (groups(db, 'p.id=?', [str(pid)], sign, ts) if ts
              else p['معایب ثبت‌شده' if neg else 'مزایای ثبت‌شده'])
        if rs:
            top = rs[0]
            return {
                'پاسخ': f"در فیلد {'معایب' if neg else 'مزایا'}، «{top['topic']}» در {top['mentions']} نظر ثبت شده است.",
                'شواهد': rs,
                'روش بازیابی': 'aspect_fallback',
            }

    search_query = ' '.join([*ts, q]) if ts else q
    rs = retrieve_reviews(db, pid, search_query, limit=review_limit)
    return {
        'پاسخ': 'نمونه نظرهای مرتبط؛ وضعیت پیشنهاد خرید، احساس مثبت/منفی درباره این ویژگی را به‌تنهایی مشخص نمی‌کند.' if rs
                else 'شواهد کافی برای این پرسش پیدا نشد.',
        'شواهد': rs,
        'روش بازیابی': 'lexical_fallback' if rs else 'no_evidence',
    }


def compare(db, ids):
    unique_ids = list(dict.fromkeys(map(str, ids)))
    if len(unique_ids) < 2:
        raise ValueError('حداقل دو محصول متفاوت انتخاب کنید.')

    products = [profile(db, pid) for pid in unique_ids]
    catalog = [p['اطلاعات کاتالوگ'] for p in products]

    def available(key, predicate=lambda value: value is not None):
        return [(item, item.get(key)) for item in catalog
                if predicate(item.get(key))]

    def best_value(key, label, reverse=False, predicate=lambda value: value is not None):
        values = available(key, predicate)
        if not values:
            return None
                                                             
        target = (max if reverse else min)(value for _, value in values)
        winners = [item for item, value in values if value == target]
        return {
            'معیار': label,
            'محصولات برتر': [item['id'] for item in winners],
            'مقدار': target,
        }

    metrics = [
        best_value('price', 'کمترین قیمت', predicate=lambda v: isinstance(v, (int, float)) and v > 0),
        best_value('rating', 'بالاترین امتیاز کاتالوگ', reverse=True,
                   predicate=lambda v: isinstance(v, (int, float)) and v > 0),
        best_value('rating_count', 'بیشترین تعداد رأی امتیاز کاتالوگ', reverse=True,
                   predicate=lambda v: isinstance(v, (int, float)) and v >= 0),
    ]

    vote_rates = []
    for product in products:
        stats = product['آمار نظرها']
        if stats['votes'] >= 5:
            vote_rates.append({
                'product_id': product['اطلاعات کاتالوگ']['id'],
                'yes': stats['yes'],
                'votes': stats['votes'],
                'rate': stats['yes'] / stats['votes'],
            })
    if vote_rates:
        top_rate = max(row['rate'] for row in vote_rates)
        metrics.append({
            'معیار': 'بالاترین نسبت پیشنهاد خرید (حداقل ۵ رأی)',
            'محصولات برتر': [row['product_id'] for row in vote_rates if row['rate'] == top_rate],
            'مقدار': top_rate,
            'پوشش': {row['product_id']: {'yes': row['yes'], 'votes': row['votes']} for row in vote_rates},
        })

    evidence = []
    for product in products:
        pid = product['اطلاعات کاتالوگ']['id']
        evidence.append({
            'product_id': pid,
            'مزایای پرتکرار ثبت‌شده': product['مزایای ثبت‌شده'],
            'معایب پرتکرار ثبت‌شده': product['معایب ثبت‌شده'],
        })

    return {
        'محصولات': products,
        'مقایسه معیارها': [metric for metric in metrics if metric is not None],
        'شواهد مزایا و معایب': evidence,
        'استنتاج': (
            'این مقایسه چند معیار مستقل را نشان می‌دهد. برتری در قیمت، امتیاز یا رأی پیشنهاد خرید '
            'به‌تنهایی به معنی بهترین انتخاب کلی نیست؛ بنابراین انتخاب قطعی وجود ندارد و تعداد رأی‌ها و شواهد مزایا و معایب را نیز بررسی کنید.'
        ),
    }


def manager(db, category, min_reviews=20):
    if min_reviews < 1:
        raise ValueError('حداقل تعداد نظر باید مثبت باشد.')
    scope = '(p.category1=? OR p.category2=?)'; args = [normalize_text(category)] * 2
    base = f' FROM products p LEFT JOIN review r ON p.id=r.pid WHERE {scope} '
    coverage = records(
        db,
        'SELECT count(DISTINCT p.id) AS products,' + STATS + base,
        args,
    )[0]
    coverage['negative_votes'] = coverage['votes'] - coverage['yes']
    coverage['positive_vote_rate_pct'] = (
        round(100.0 * coverage['yes'] / coverage['votes'], 2)
        if coverage['votes'] else None
    )

    brands = records(
        db,
        'SELECT p.brand,count(DISTINCT p.id) AS products,' + STATS + base
        + ' GROUP BY p.brand ORDER BY reviews DESC,p.brand LIMIT 10',
        args,
    )
    for row in brands:
        row['negative_votes'] = row['votes'] - row['yes']
        row['positive_vote_rate_pct'] = (
            round(100.0 * row['yes'] / row['votes'], 2) if row['votes'] else None
        )

    dissatisfied = records(
        db,
        'SELECT p.id,p.title_display,' + STATS + base
        + ' GROUP BY p.id HAVING reviews>=? AND votes>=5 AND 2*yes<votes '
          'ORDER BY 1.0*yes/votes,reviews DESC,p.id LIMIT 10',
        [*args, min_reviews],
    )
                                                                           
    unique_dissatisfied = {}
    for row in dissatisfied:
        row['negative_votes'] = row['votes'] - row['yes']
        row['positive_vote_rate_pct'] = round(100.0 * row['yes'] / row['votes'], 2)
        unique_dissatisfied.setdefault(str(row['id']), row)

    return {
        'دسته': category,
        'پوشش': coverage,
        'شکایت‌ها در فیلد معایب': groups(db, scope, args, 'disadvantages'),
        'برندها': brands,
        'محصولات پرنظر با کمتر از نصف آرای موافق': list(unique_dissatisfied.values()),
        'توضیح معیارها': {
            'reviews': 'تعداد رکوردهای نظر؛ نه تعداد افراد یکتا',
            'yes': 'تعداد رأی‌های صریح پیشنهاد خرید',
            'votes': 'مجموع رأی‌های صریح پیشنهاد و عدم پیشنهاد',
            'positive_vote_rate_pct': 'درصد رأی‌های پیشنهاد خرید از مجموع رأی‌های صریح',
            'شکایت‌ها': 'تعداد دفعات ثبت موضوع در فیلد معایب؛ نه تعداد افراد یکتا',
            'حداقل نظر محصول': min_reviews,
        },
    }
