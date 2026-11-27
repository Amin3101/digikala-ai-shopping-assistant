

from src.review_retrieval import retrieve_reviews
from src.text_processing import normalize_text


                                                                       
                    
                                                                       

def _normalized(text):
    return normalize_text(str(text or "")).strip()


                                                                       
              
                                                                       

NEGATIVE_INTENT_TERMS = (
    "ایراد",
    "ایرادها",
    "مشکل",
    "مشکلات",
    "معایب",
    "عیب",
    "ضعف",
    "ناراضی",
    "بدی",
    "نقطه ضعف",
    "نقاط ضعف",
    "شکایت",
    "خرابی",
    "نامناسب",
    "بدترین",
    "منفی",
    "نکات منفی",
    "نقاط منفی",
)

POSITIVE_INTENT_TERMS = (
    "مزایا",
    "نکات مثبت",
    "نقاط قوت",
    "محاسن",
    "نقاط مثبت",
    "ویژگی مثبت",
    "ویژگی های مثبت",
    "خوبی های",
)


def detect_retrieval_intent(query):
    """Return negative, positive, or neutral."""

    text = _normalized(query)

    if any(_normalized(term) in text for term in NEGATIVE_INTENT_TERMS):
        return "negative"

    if any(_normalized(term) in text for term in POSITIVE_INTENT_TERMS):
        return "positive"

    return "neutral"


                                                                       
                 
                                                                       

TOPIC_ALIASES = {
    "quality": (
        "کیفیت",
        "با کیفیت",
        "باکیفیت",
        "بی کیفیت",
        "بی‌کیفیت",
        "نامرغوب",
        "مرغوب",
        "جنس",
    ),

    "oiliness": (
        "چرب",
        "چربی",
        "پوست چرب",
        "چرب شدن",
        "چرب میکنه",
        "چرب میکند",
        "چرب میشه",
        "چرب میشود",
        "براق",
        "برق افتادن",
        "shine",
        "oily",
    ),

    "acne": (
        "جوش",
        "جوش زدن",
        "جوش زدم",
        "آکنه",
        "آکنه زدن",
        "جوش صورت",
        "acne",
    ),

    "white_cast": (
        "رد سفیدی",
        "سفیدک",
        "سفید کننده",
        "سفید میکند",
        "سفید میکنه",
        "سفیدی روی پوست",
        "اثر سفیدی",
        "white cast",
    ),

    "protection": (
        "محافظت",
        "محافظت uv",
        "محافظت در برابر آفتاب",
        "اثرگذاری",
        "اثربخشی",
        "spf",
        "uva",
        "uvb",
        "محافظت کامل",
        "محافظت مناسب",
        "قدرت محافظت",
        "میزان محافظت",
    ),

    "absorption": (
        "جذب",
        "جذب سریع",
        "دیر جذب",
        "جذب شدن",
        "به سرعت جذب",
        "زود جذب",
    ),

    "texture": (
        "بافت",
        "غلظت",
        "رقیق",
        "آبکی",
        "روان",
        "سنگین",
        "سبک",
    ),

    "price": (
        "قیمت",
        "گران",
        "گرونه",
        "ارزان",
        "ارزونه",
        "قیمت بالا",
        "ارزش خرید",
        "صرفه اقتصادی",
    ),

    "volume": (
        "حجم",
        "حجم کم",
        "کوچک",
        "سایز",
        "اندازه",
        "زود تمام",
    ),

    "irritation": (
        "سوزش",
        "میسوزونه",
        "میسوزاند",
        "تحریک",
        "حساسیت",
        "قرمزی",
        "خارش",
        "التهاب",
    ),

    "smell": (
        "بو",
        "رایحه",
        "بوی بد",
        "بوی تند",
        "عطر",
    ),

    "washing": (
        "شستن",
        "شستشو",
        "پاک کردن",
        "پاک شدن",
        "سخت پاک",
        "راحت پاک",
    ),
}


def detect_query_topics(query):
    """Detect product aspects explicitly mentioned in the query."""

    text = _normalized(query)
    detected = set()

    for topic, aliases in TOPIC_ALIASES.items():
        for alias in aliases:
            if _normalized(alias) in text:
                detected.add(topic)
                break

    return detected


def detect_topics(query):
    """Backward-compatible alias."""

    return detect_query_topics(query)


def _topic_matches(text, topics):
    """Check whether text mentions at least one requested topic."""

    normalized = _normalized(text)

    for topic in topics:
        aliases = TOPIC_ALIASES.get(topic, ())

        if any(
            _normalized(alias) in normalized
            for alias in aliases
        ):
            return True

    return False


                                                                       
                       
                                                                       

NEGATIVE_CUES = (
    "چرب هست",
    "چربه",
    "چرب شد",
    "جوش زد",
    "جوش زدم",
    "جوش میزند",
    "جوش میزنه",
    "جوش میشه",
    "سوزش",
    "میسوزونه",
    "سفید میشه",
    "سفید کننده",
    "پشیمان",
    "پشیمونی",
    "توصیه نمیکنم",
    "توصیه نمی کنم",
    "پیشنهاد نمیکنم",
    "پیشنهاد نمی کنم",
    "راضی نیستم",
    "ضعیف",
    "گران",
    "قیمت بالا",
    "حجم کم",
    "مناسب نیست",
    "خوب نیست",
    "مشکل دارد",
    "مشکل داره",
    "اذیت",
    "اصلا راضی",
    "اصلا خوب",
)

POSITIVE_CUES = (
    "چرب نیست",
    "چربی نداره",
    "جوش نمیزنه",
    "جوش نمی زند",
    "جوش نزدم",
    "باعث جوش نمیشه",
    "رد سفیدی نداره",
    "سفید نمیکنه",
    "سفید نمی کند",
    "سبک",
    "جذب سریع",
    "زود جذب",
    "راضی هستم",
    "عالی",
    "خیلی خوب",
    "خوب است",
    "خوبه",
    "پیشنهاد میکنم",
    "توصیه میکنم",
)


def detect_text_polarity(text):
    """
    Estimate general review polarity using phrase matching.

    This is a retrieval heuristic, not a trained sentiment classifier.
    """

    normalized = _normalized(text)

    negative_count = sum(
        1
        for cue in NEGATIVE_CUES
        if _normalized(cue) in normalized
    )

    positive_count = sum(
        1
        for cue in POSITIVE_CUES
        if _normalized(cue) in normalized
    )

    if negative_count and positive_count:
        return "mixed"

    if negative_count:
        return "negative"

    if positive_count:
        return "positive"

    return "neutral"


                                                                       
                         
                                                                       

TOPIC_POLARITY_CUES = {
    "quality": {
        "negative": (
            "کیفیت نامناسب",
            "کیفیت پایین",
            "کیفیت ضعیف",
            "نامناسب است",
            "نامرغوب است",
            "بی کیفیت",
            "بی‌کیفیت",
            "نامرغوب",
            "جنس بد",
            "جنس نامرغوب",
        ),
        "positive": (
            "با کیفیت",
            "باکیفیت",
            "کیفیت عالی",
            "کیفیت خوب",
            "جنس خوب",
            "جنس مرغوب",
        ),
    },

    "oiliness": {
        "negative": (
            "خیلی چرب",
            "چرب هست",
            "چربه",
            "چرب میشه",
            "چرب میشود",
            "چربی زیادی",
            "احساس چربی",
            "پوستم چرب شد",
            "انقدر چرب",
            "دوبار شوینده",
            "چربی که داره",
            "پاک نمیشه",
            "صورت چرب",
        ),

        "positive": (
            "چرب نیست",
            "اصلا چرب نیست",
            "چربی نداره",
            "چرب نمیکنه",
            "چرب نمی کند",
            "احساس چربی نمیده",
            "بدون چربی",
            "زیاد احساس چربی نمیده",
            "چربی احساس نمیشه",
        ),
    },

    "acne": {
        "negative": (
            "باعث جوش میشه",
            "باعث جوش میشود",
            "جوش زدم",
            "جوش زد",
            "جوش زیرپوستی میشه",
            "جوش زیر پوستی میزند",
            "جوش میزنم",
            "جوش میشد",
            "باعث جوش شد",
            "جوش آوردم",
        ),

        "positive": (
            "باعث جوش نمیشه",
            "باعث جوش نمی شود",
            "جوش نزدم",
            "جوش نمیزنه",
            "جوش نمی زند",
            "بدون جوش",
            "جوش زیر پوستی نزدم",
            "جلوگیری از جوش",
        ),
    },

    "white_cast": {
        "negative": (
            "رد سفیدی میندازه",
            "رد سفیدی می اندازد",
            "سفید میشه",
            "سفید میشود",
            "پوست سفید میشه",
            "سفید کننده",
            "صورتم سفید میشه",
            "صورتتون سفید میشه",
            "سفیدی به جا میذاره",
            "سفیدی به جا می گذارد",
        ),

        "positive": (
            "رد سفیدی نداره",
            "رد سفیدی نمیندازه",
            "سفید نمیکنه",
            "سفید نمی کند",
            "بدون رد سفیدی",
            "بی رنگ",
            "هیچ سفیدی نمیندازه",
        ),
    },

    "protection": {
        "negative": (
            "محافظتش عالی نیست",
            "محافظت خوبی نداره",
            "محافظت نمیکنه",
            "محافظت نمی کند",
            "محافظت ضعیف",
            "اثرگذاری کم",
            "ضد آفتاب خوبی نیست",
            "در برابر آفتاب جواب نداد",
        ),

        "positive": (
            "محافظت خوبی داره",
            "محافظت مناسبی داره",
            "محافظتش خوبه",
            "محافظت عالی",
            "در برابر آفتاب محافظت",
            "اثرگذاری خوب",
            "جلوگیری از آفتاب سوختگی",
        ),
    },

    "absorption": {
        "negative": (
            "دیر جذب",
            "جذب نمیشه",
            "جذب نمی شود",
            "به سختی جذب",
            "سخت جذب",
        ),

        "positive": (
            "سریع جذب",
            "زود جذب",
            "به سرعت جذب",
            "راحت جذب",
            "جذب خوبی",
        ),
    },

    "texture": {
        "negative": (
            "بافت سنگین",
            "خیلی غلیظ",
            "بیش از حد رقیق",
            "بافت بد",
            "بافت نامناسب",
        ),

        "positive": (
            "بافت سبک",
            "سبک و روان",
            "بافت خوبی",
            "بافت مناسبی",
            "حالت فلوئیدی",
        ),
    },
}


def detect_topic_polarity(text, topic):
    """Detect positive or negative evidence for one product topic."""

    normalized = _normalized(text)
    cues = TOPIC_POLARITY_CUES.get(topic)

    if not cues:
        return "neutral"

    negative = any(
        _normalized(cue) in normalized
        for cue in cues["negative"]
    )

    positive = any(
        _normalized(cue) in normalized
        for cue in cues["positive"]
    )

    if negative and positive:
        return "mixed"

    if negative:
        return "negative"

    if positive:
        return "positive"

    return "neutral"


def calculate_topic_polarity_bonus(quote, topics):
    """Reward explicit positive or negative evidence about query topics."""

    if not topics:
        return 0.0

    bonus = 0.0

    for topic in topics:
        polarity = detect_topic_polarity(quote, topic)

        if polarity in ("negative", "positive"):
            bonus += 0.006

        elif polarity == "mixed":
            bonus += 0.004

    return min(bonus, 0.012)


def calculate_topic_bonus(quote, topics):
    """Reward reviews that directly discuss requested topics."""

    if not topics:
        return 0.0

    matched = sum(
        1
        for topic in topics
        if _topic_matches(quote, {topic})
    )

    return min(0.012, 0.008 * matched)


def calculate_polarity_bonus(quote, intent):
    """Adjust ranking according to explicit query intent."""

    polarity = detect_text_polarity(quote)

    if intent == "negative":

        if polarity == "negative":
            return 0.008

        if polarity == "mixed":
            return 0.004

        if polarity == "positive":
            return -0.006

    elif intent == "positive":

        if polarity == "positive":
            return 0.004

        if polarity == "mixed":
            return 0.002

        if polarity == "negative":
            return -0.003

    return 0.0


                                                                       
                  
                                                                       

NON_INFORMATIVE_ASPECTS = (
    "ندیدم",
    "ندارد",
    "هیچ",
    "ندارد.",
)


def retrieve_aspect_reviews(
    db,
    product_id,
    sign="disadvantages",
    limit=50,
):
    """Retrieve reviews associated with extracted product aspects."""

    placeholders = ",".join(
        "?" for _ in NON_INFORMATIVE_ASPECTS
    )

    sql = f"""
        SELECT
            r.id AS review_id,
            r.quote,
            r.status,
            GROUP_CONCAT(DISTINCT a.topic) AS aspect_topics,
            GROUP_CONCAT(DISTINCT a.phrase) AS aspect_phrases,
            COUNT(a.rid) AS aspect_count
        FROM aspect AS a
        JOIN review AS r
          ON r.id = a.rid
         AND r.pid = a.pid
        WHERE a.pid = ?
          AND a.sign = ?
          AND r.quote <> ''
          AND TRIM(a.phrase) NOT IN ({placeholders})
        GROUP BY r.id, r.quote, r.status
        ORDER BY aspect_count DESC, r.id
        LIMIT ?
    """

    params = (
        str(product_id),
        sign,
        *NON_INFORMATIVE_ASPECTS,
        int(limit),
    )

    rows = db.execute(sql, params).fetchall()

    return [dict(row) for row in rows]


                                                                       
                               
                                                                       

def _unpack_semantic_results(search_result):
    """
    Convert vector_index.search output into:

        [(review_id, similarity), ...]

    Supports:
      - (ids, scores)
      - list of (id, score) pairs
      - list of dictionaries
    """

    if search_result is None:
        return []

                           
    if isinstance(search_result, tuple) and len(search_result) == 2:

        ids, scores = search_result

        try:
            ids = ids.tolist()
        except AttributeError:
            pass

        try:
            scores = scores.tolist()
        except AttributeError:
            pass

        if len(ids) > 0 and isinstance(ids[0], (list, tuple)):
            ids = ids[0]

        if len(scores) > 0 and isinstance(scores[0], (list, tuple)):
            scores = scores[0]

        results = []

        for review_id, score in zip(ids, scores):

            if review_id is None:
                continue

            if int(review_id) < 0:
                continue

            results.append(
                (str(review_id), float(score))
            )

        return results

                                           
    results = []

    for item in search_result:

        if isinstance(item, dict):

            review_id = item.get(
                "review_id",
                item.get("id"),
            )

            score = item.get(
                "similarity",
                item.get("score", 0.0),
            )

        else:

            try:
                review_id, score = item[0], item[1]

            except (TypeError, IndexError):
                continue

        if review_id is None:
            continue

        results.append(
            (str(review_id), float(score))
        )

    return results


                                                                       
                  
                                                                       

def retrieve_hybrid_reviews(
    db,
    product_id,
    query,
    vector_index,
    limit=8,
    semantic_candidates=1000,
    rrf_k=60,
):
    """
    Retrieve and rank reviews using:

      1. FTS5 lexical retrieval
      2. FAISS semantic retrieval
      3. Aspect-based retrieval
      4. Reciprocal Rank Fusion
      5. Topic relevance and polarity bonuses
    """

    if limit < 1:
        raise ValueError("limit must be positive")

    if semantic_candidates < 1:
        raise ValueError("semantic_candidates must be positive")

    product_id = str(product_id)

    intent = detect_retrieval_intent(query)
    topics = detect_query_topics(query)

                                                               
                          
                                                               

    lexical_results = retrieve_reviews(
        db,
        product_id,
        query,
        limit=max(limit * 3, limit),
    )

                                                                         
                                                                              
    if topics:
        topic_lexical = [
            row for row in lexical_results
            if _topic_matches(row.get("quote", ""), topics)
        ]
        if topic_lexical:
            lexical_results = topic_lexical

                                                               
                           
                                                               

    semantic_raw = vector_index.search(
        query,
        top_k=semantic_candidates,
        product_id=product_id,
        db=db,
    )

    semantic_results = _unpack_semantic_results(
        semantic_raw
    )

    semantic_by_id = {}

    for review_id, similarity in semantic_results:

        if review_id not in semantic_by_id:
            semantic_by_id[review_id] = similarity

    semantic_ids = list(semantic_by_id.keys())

    semantic_review_rows = []

    if semantic_ids:

        placeholders = ",".join(
            "?" for _ in semantic_ids
        )

        sql = f"""
            SELECT
                id AS review_id,
                quote,
                status
            FROM review
            WHERE pid = ?
              AND id IN ({placeholders})
              AND quote <> ''
        """

        rows = db.execute(
            sql,
            (product_id, *semantic_ids),
        ).fetchall()

        semantic_review_rows = [
            dict(row) for row in rows
        ]

    semantic_reviews_by_id = {
        str(row["review_id"]): row
        for row in semantic_review_rows
    }

    semantic_ranked = [
        semantic_reviews_by_id[review_id]
        for review_id in semantic_ids
        if review_id in semantic_reviews_by_id
    ]

                                                               
                         
                                                               

    if intent == "negative":

        aspect_signs = ["disadvantages"]

    elif intent == "positive":

        aspect_signs = ["advantages"]

    elif topics:

                                                              
        aspect_signs = [
            "advantages",
            "disadvantages",
        ]

    else:

        aspect_signs = []

    aspect_results = []

    for sign in aspect_signs:

        sign_results = retrieve_aspect_reviews(
            db,
            product_id,
            sign=sign,
            limit=max(500, limit * 30),
        )

                                                    
        if topics:

            sign_results = [
                item
                for item in sign_results
                if (
                    _topic_matches(
                        item.get("quote", ""),
                        topics,
                    )
                    or _topic_matches(
                        item.get("aspect_topics") or "",
                        topics,
                    )
                    or _topic_matches(
                        item.get("aspect_phrases") or "",
                        topics,
                    )
                )
            ]

        for item in sign_results:
            item["aspect_sign"] = sign

        aspect_results.extend(sign_results)

                                                                 
    if topics:

        aspect_results.sort(
            key=lambda item: (
                _topic_matches(
                    item.get("quote", ""),
                    topics,
                ),
                _topic_matches(
                    item.get("aspect_topics") or "",
                    topics,
                ),
                _topic_matches(
                    item.get("aspect_phrases") or "",
                    topics,
                ),
                item.get("aspect_count", 0),
            ),
            reverse=True,
        )

                                                           
    unique_aspects = {}

    for item in aspect_results:

        review_id = str(item["review_id"])

        if review_id not in unique_aspects:

            unique_aspects[review_id] = item

        else:

            existing = unique_aspects[review_id]

            existing["aspect_topics"] = ",".join(
                filter(
                    None,
                    [
                        existing.get("aspect_topics"),
                        item.get("aspect_topics"),
                    ],
                )
            )

            existing["aspect_phrases"] = ",".join(
                filter(
                    None,
                    [
                        existing.get("aspect_phrases"),
                        item.get("aspect_phrases"),
                    ],
                )
            )

            existing["aspect_count"] = max(
                existing.get("aspect_count", 0),
                item.get("aspect_count", 0),
            )

    aspect_results = list(unique_aspects.values())

                                                                       
                                                                      
                                                                        
                                                                            
                            
    if aspect_results and intent in ("positive", "negative"):
        aspect_ids = {str(item["review_id"]) for item in aspect_results}
        aligned_lexical = []
        for row in lexical_results:
            rid = str(row["review_id"])
            polarity = detect_text_polarity(row.get("quote", ""))
            if rid in aspect_ids or (
                intent == "positive" and polarity in ("positive", "mixed")
            ) or (
                intent == "negative" and polarity in ("negative", "mixed")
            ):
                aligned_lexical.append(row)
        lexical_results = aligned_lexical

                                                               
                         
                                                               

    candidates = {}

    def add_candidate(row):

        review_id = str(row["review_id"])

        if review_id not in candidates:

            candidates[review_id] = {
                "review_id": review_id,
                "quote": row.get("quote", ""),
                "status": row.get("status"),

                "lexical_rank": None,
                "semantic_rank": None,
                "aspect_rank": None,

                "similarity": None,

                "aspect_topics": None,
                "aspect_phrases": None,
                "aspect_count": 0,
            }

        else:

            current = candidates[review_id]

            if not current["quote"] and row.get("quote"):
                current["quote"] = row["quote"]

            if not current["status"] and row.get("status"):
                current["status"] = row["status"]

    for row in lexical_results:
        add_candidate(row)

    for row in semantic_ranked:
        add_candidate(row)

    for row in aspect_results:
        add_candidate(row)

                                                               
                               
                                                               

    for rank, row in enumerate(
        lexical_results,
        start=1,
    ):

        review_id = str(row["review_id"])

        if review_id in candidates:
            candidates[review_id]["lexical_rank"] = rank

    for rank, row in enumerate(
        semantic_ranked,
        start=1,
    ):

        review_id = str(row["review_id"])

        if review_id in candidates:

            candidates[review_id]["semantic_rank"] = rank

            candidates[review_id]["similarity"] = (
                semantic_by_id.get(review_id)
            )

    for rank, row in enumerate(
        aspect_results,
        start=1,
    ):

        review_id = str(row["review_id"])

        if review_id in candidates:

            candidates[review_id]["aspect_rank"] = rank

            candidates[review_id]["aspect_topics"] = (
                row.get("aspect_topics")
            )

            candidates[review_id]["aspect_phrases"] = (
                row.get("aspect_phrases")
            )

            candidates[review_id]["aspect_count"] = (
                row.get("aspect_count", 0)
            )

                                                               
                                            
                                                               

    results = []

    for item in candidates.values():

        lexical_rank = item["lexical_rank"]
        semantic_rank = item["semantic_rank"]
        aspect_rank = item["aspect_rank"]

                     
        lexical_score = (
            1.0 / (rrf_k + lexical_rank)
            if lexical_rank is not None
            else 0.0
        )

                      
        semantic_score = (
            1.0 / (rrf_k + semantic_rank)
            if semantic_rank is not None
            else 0.0
        )

                    
        aspect_rrf_score = (
            1.0 / (rrf_k + aspect_rank)
            if aspect_rank is not None
            else 0.0
        )

                                                           
                                    
                                                           

        sentiment_bonus = 0.0

        if (
            intent == "negative"
            and item["status"] == "not_recommended"
        ):

            sentiment_bonus = 0.002

        elif (
            intent == "positive"
            and item["status"] == "recommended"
        ):

            sentiment_bonus = 0.001

                                                           
                               
                                                           

        topic_bonus = calculate_topic_bonus(
            item["quote"],
            topics,
        )

                                                           
                                       
                                                           

        aspect_bonus = calculate_topic_polarity_bonus(
            item["quote"],
            topics,
        )

                                                           
                               
                                                           

        polarity = detect_text_polarity(
            item["quote"]
        )

        polarity_bonus = calculate_polarity_bonus(
            item["quote"],
            intent,
        )

                                                           
                     
                                                           

        score = (
            lexical_score
            + semantic_score
            + aspect_rrf_score
            + sentiment_bonus
            + topic_bonus
            + aspect_bonus
            + polarity_bonus
        )

                                                           
                     
                                                           

        item["lexical_score"] = lexical_score
        item["semantic_score"] = semantic_score
        item["aspect_rrf_score"] = aspect_rrf_score

        item["rrf_score"] = score

        item["topic_bonus"] = topic_bonus
        item["aspect_bonus"] = aspect_bonus

        item["sentiment_bonus"] = sentiment_bonus
        item["polarity_bonus"] = polarity_bonus

        item["text_polarity"] = polarity

        item["retrieval_intent"] = intent
        item["query_topics"] = sorted(topics)

        results.append(item)

                                                               
                      
                                                               

    results.sort(
        key=lambda item: (
            item["rrf_score"],
            item["similarity"]
            if item["similarity"] is not None
            else -1,
        ),
        reverse=True,
    )

    return results[:limit]


                                                                       
                           
                                                                       

def get_product_review_statistics(db, product_id):
    """Return review counts and percentages for a product."""

    rows = db.execute(
        """
        SELECT
            COALESCE(
                NULLIF(TRIM(status), ''),
                'empty'
            ) AS status,
            COUNT(*) AS count
        FROM review
        WHERE pid = ?
        GROUP BY COALESCE(
            NULLIF(TRIM(status), ''),
            'empty'
        )
        """,
        (str(product_id),),
    ).fetchall()

    counts = {
        "recommended": 0,
        "not_recommended": 0,
        "no_idea": 0,
        "empty": 0,
    }

    for row in rows:

        status = row["status"]

        counts[status] = (
            counts.get(status, 0) + row["count"]
        )

    total = sum(counts.values())

    percentages = {
        status: (
            count / total * 100
            if total
            else 0.0
        )
        for status, count in counts.items()
    }

    return {
        "product_id": str(product_id),

        "total_reviews": total,
        "total": total,

        "counts": counts,
        "percentages": percentages,

        "recommended": counts["recommended"],
        "not_recommended": counts["not_recommended"],
        "no_idea": counts["no_idea"],
        "empty": counts["empty"],
    }
