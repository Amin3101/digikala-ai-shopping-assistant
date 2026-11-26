# گزارش ارزیابی بخش ۲

## دامنه‌ی داده

پایگاه کامل با همه‌ی رکوردهای خام ingest و سپس canonical شده است:

| مورد | تعداد |
|---|---:|
| محصولات خام | 1,283,496 |
| محصولات canonical | 948,352 |
| کامنت‌های خام | 6,156,289 |
| کامنت‌های canonical | 6,153,060 |
| aspectهای canonical | 751,216 |
| ردیف‌های FTS محصول | 948,352 |
| ردیف‌های FTS کامنت | 6,153,060 |

`PRAGMA quick_check` نتیجه‌ی `ok` دارد. محصول تکراری با `MIN(rowid)` و کامنت تکراری با `MIN(rowid)` بر اساس `id` انتخاب شده‌اند؛ همه‌ی آمار و شواهد از همین نمای canonical استفاده می‌کنند.

## دستیار خرید

- ۶۰ کیس functional: ۲۰ search، ۲۰ QA، ۱۰ compare، ۱۰ analytics.
- split قطعی ۸۰/۲۰ با stratification بر اساس intent و seed=42: ۴۸ dev و ۱۲ test.
- هیچ `gold_product_id` یا `gold_category` به‌عنوان ورودی سیستم استفاده نمی‌شود؛ محصول و دسته فقط از خود پرسش resolve می‌شوند.
- مقایسه با تابع واقعی `compare()` و تحلیل دسته با تابع واقعی `category_report()` اجرا می‌شود.
- ارزیابی بدون LLM انجام شده تا هزینه‌ی API صفر بماند.

| معیار | نتیجه |
|---|---:|
| Intent Macro-F1 | 1.000 |
| Search Recall@5 | 1.000 |
| Search MRR | 1.000 |
| QA product resolution exact | 1.000 |
| Slot exact match | 1.000 |
| Grounded-answer positive F1 | 1.000 |
| QA abstain rate | 0.000 |

این اعداد روی ۱۲ کیس test هستند. کیس‌ها از عنوان محصولات ساخته شده‌اند و برای آزمون functional مسیرها مناسب‌اند، اما بنچمارک مستقل انسانی یا سنجه‌ی generalizability نیستند. F1 برابر ۱ را نباید به‌عنوان دقت تولیدی در همه‌ی پرسش‌های طبیعی تفسیر کرد.

## baseline توصیه‌کننده

baseline متنی و leakage-resistant:

- ۱۹۹٬۹۹۷ کامنت canonical با نمونه‌گیری deterministic ماژولار روی `rowid`.
- ویژگی: متن کامنت + title + advantages + disadvantages؛ بدون قیمت، امتیاز، برند، تعداد کامنت یا aggregates محصول.
- TF-IDF کاراکتری `char_wb(3,5)` با ۹۵٬۵۴۶ ویژگی و `LinearSVC` با `class_weight=balanced`.
- split ۸۰/۲۰ با `GroupShuffleSplit` بر اساس `product_id`؛ هیچ محصولی در train و test هر دو حاضر نیست.
- ۱۶۱٬۱۶۲ کامنت train و ۳۸٬۸۳۵ کامنت test.

| کلاس | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| recommended | 0.9346 | 0.9141 | 0.9242 | 31,464 |
| not_recommended | 0.5992 | 0.6628 | 0.6294 | 3,158 |
| no_idea | 0.4056 | 0.4401 | 0.4221 | 4,213 |
| **Macro-F1** |  |  | **0.6586** |  |

لیبل‌ها همان `recommendation_status` دیتاست هستند و annotation انسانی مستقل نیستند. این مدل baseline است، نه مدل production یا احتمال calibrated.

## تست، داشبورد و API

- ۷۰ تست unit/integration با `unittest` پاس شدند.
- مسیرهای tested شامل canonicalization، FTS، جست‌وجو، QA، compare، analytics، verifier، CLI، cache، reservation/release بودجه، fallback در برابر citation نامعتبر، جداسازی عنوان محصول از عبارت جست‌وجوی شواهد، regression های polarity و HTTP/امنیت داشبورد است.
- dashbورد فارسی RTL روی پایگاه کامل در مرورگر بررسی شد: نمای کلی، جست‌وجو، QA، مقایسه و analytics؛ همچنین جست‌وجوی ناموجود، self-abstention در پرسش بی‌ربط و رد مقایسهٔ شناسه‌های تکراری. خطای console صفر بود.
- در بازاجرای نهایی، QA برای محصول resolve شده دیگر عنوان محصول را به کامنت‌ها تحمیل نمی‌کند؛ بنابراین کامنت‌های بدون تکرار نام محصول هم می‌توانند شواهد معتبر باشند. grounded-answer positive F1 پس از این اصلاح دوباره ۱٫۰۰۰ شد.
- API واقعی پروژه با مدل `openai/gpt-4o-mini` و TLS معتبر روی macOS تست شد: یک تماس synthetic و یک QA grounded برای محصول `10083379` موفق بودند. در QA واقعی، `llm_used=true` و بررسی evidence، stats و citations همگی `true` هستند.
- ثبت بودجه: ۳ تماس paid، ۱ تماس cached، ۱٬۴۷۶ توکن و هزینه‌ی `$0.0005508`؛ reservation باقی‌مانده صفر است. جزئیات بدون کلید در `reports/live_api_verification.json` و `reports/api_usage.json` است.
- verifier اکنون ارقام فارسی/عربی داخل citation و فهرست JSON جداگانه‌ی `cited_comment_rowids` را نیز می‌پذیرد، اما فقط اگر همه‌ی شناسه‌ها subset شواهد مجاز باشند؛ فهرست نامعتبر همچنان fallback می‌گیرد.
- گزینهٔ رایگان بررسی‌شده OpenRouter با مدل `liquid/lfm-3-1.7b:free` است، اما بدون کلید live test نشد. قیمت و محدودیت این سرویس ممکن است تغییر کند و ارسال داده به آن نیاز به رضایت دارد.
- سقف سخت ۲ دلار، stop threshold ۱٫۸ دلار، ۴۰ call و ۸۰٬۰۰۰ توکن است. مدل بدون tariff قابل اتکا fail-closed است.

## بازتولید

```bash
python3 -m unittest discover -s tests -v
python3 scripts/eval_assistant.py --db work/assistant_full/digikala.sqlite --seed 42
python3 scripts/eval_recommendation.py --db work/assistant_full/digikala.sqlite --sample-size 200000 --seed 42
```

فایل‌های خروجی: `metrics_assistant.json`، `metrics_recommendation.json`، `assistant_predictions.csv`، `recommendation_predictions.csv` و `confusion_matrices.json`.
