# Decision log (بخش اول، تا checkpoint ۲)
| # | تصمیم | دلیل / تست |
|---|---|---|
| 1 | `row_digest` با serialization طول‌دار + `blake2b-128` | `\x1f` در join باعث برخورد می‌شد؛ تست `test_row_digest_has_no_separator_collision`. تساوی دقیق با `COUNT(DISTINCT col)` روی ستون‌های واقعی تأیید می‌شود |
| 2 | `txt_hash` هم ۱۲۸ بیتی و فقط «کاندید»؛ تأیید روی متن واقعی | روی داده واقعی `groups_hash_equal_but_text_differs = 0` |
| 3 | taxonomy گمشده جدا از قاعدهٔ «متن خالی»: `' nan '` و `NaN` = `nan_variant` و متن خالی حساب می‌شود؛ `none`/`-` فقط شمرده می‌شوند | `test_missing_kind_and_blank_text` |
| 4 | `parse_list_field` فقط `list`/`dict` می‌پذیرد؛ `'123'` ← `not_container:int`؛ raw دست‌نخورده | `test_parse_list_field_*` |
| 5 | `1e999` ← non_finite و invalid، بدون توقف | `test_numacc_non_finite_*` |
| 6 | `CappedCounter`: distinct دقیق فقط وقتی `complete`؛ `true_to_size_rate` دسته‌ای است | `test_capped_counter_is_honest` |
| 7 | قاعدهٔ parse: شکل روی همهٔ ردیف‌ها، parse روی همهٔ dict-shaped و نمونهٔ هر ۲۰ ردیف list-shaped؛ در خروجی ثبت شده | `test_profile_comments_rules_and_bad_day` |
| 8 | `bad_day` وارد بازهٔ تاریخ و تبدیل میلادی نمی‌شود | همان تست. تبدیل جلالی با ۴ نقطهٔ مرجع آزموده شد |
| 9 | ingest به `<t>__new` و swap پس از موفقیت؛ `ingest_meta` + WAL | `test_failed_ingest_keeps_existing_valid_table`، و قطع واقعی اجرا |
| 10 | تغییر hash ← `rehash` از raw TEXT بدون CSV | `test_rehash_from_stored_raw_text` |

## مشاهدات داده (comments، اجرای واقعی)
- ۳٬۲۲۶ گروه شناسه تکراری: ۱٬۳۱۸ کاملاً یکسان، ۱٬۹۰۸ با محتوای متعارض.
- ۱۶۹٬۰۴۵ گروه متن تکراری (۱٬۵۸۳٬۱۹۲ ردیف)؛ ۲۳٬۰۸۸ گروه دارای برچسب رسمی متعارض ← حذف کورکورانه تکرار متنی مجاز نیست.
- `advantages`/`disadvantages` دیکشنری‌ها (۲۸۸ و ۱۸۱ ردیف) کلیدهای عددی دارند (مثل `0`،`1`) ← احتمالاً list به‌شکل dict؛ در نرمال‌سازی بررسی شود.
- `rate` = ۲۵۰۰ فقط یک ردیف؛ ۵۲۹٬۰۹۸ مقدار صفر.
