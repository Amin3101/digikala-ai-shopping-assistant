import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from assistant.analytics import category_report, resolve_category
from assistant.compare import compare
from assistant.data_layer import connect
from assistant.qa import qa_product
from assistant.router import route
from assistant.search import resolve_product, resolve_products, search
from assistant.verifier import verify_evidence

INTENTS = ["search", "qa", "compare", "analytics"]


def stratified_split(cases, test_fraction=0.2, seed=42):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["intent"]].append(case)
    rng = random.Random(seed)
    dev, test = [], []
    for intent in INTENTS:
        items = sorted(grouped.get(intent, []), key=lambda case: case["id"])
        if len(items) < 2:
            raise ValueError(f"intent {intent!r} needs at least two cases for a stratified split")
        rng.shuffle(items)
        n_test = max(1, int(round(len(items) * test_fraction)))
        test.extend(items[:n_test])
        dev.extend(items[n_test:])
    return sorted(dev, key=lambda case: case["id"]), sorted(test, key=lambda case: case["id"])


def _mean(values):
    return float(sum(values) / len(values)) if values else 0.0


def _set_f1(predicted, gold):
    predicted, gold = set(predicted), set(gold)
    if not predicted and not gold:
        return 1.0
    if not predicted or not gold:
        return 0.0
    return 2.0 * len(predicted & gold) / (len(predicted) + len(gold))


def _classification_report(gold, predicted):
    labels = INTENTS
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=labels, zero_division=0
    )
    return {
        "labels": labels,
        "precision": [float(value) for value in precision],
        "recall": [float(value) for value in recall],
        "f1": [float(value) for value in f1],
        "support": [int(value) for value in support],
        "macro_f1": float(f1_score(gold, predicted, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(gold, predicted, labels=labels).tolist(),
    }


def _binary_report(gold, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=[0, 1], zero_division=0
    )
    return {
        "labels": ["not_acceptable", "acceptable"],
        "precision": [float(value) for value in precision],
        "recall": [float(value) for value in recall],
        "f1": [float(value) for value in f1],
        "support": [int(value) for value in support],
        "positive_f1": float(f1[1]),
        "confusion_matrix": confusion_matrix(gold, predicted, labels=[0, 1]).tolist(),
    }


def _qa_gold_answerable(con, product_id, evidence_type):
    if not product_id:
        return False
    if evidence_type == "negative":
        field, status = "disadvantages", "not_recommended"
    else:
        field, status = "advantages", "recommended"
    row = con.execute(
        f"SELECT 1 FROM comments c JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid "
        f"WHERE c.product_id=? AND (lower(trim(COALESCE(c.{field},''))) NOT IN ('','nan','none') "
        f"OR c.recommendation_status=?) LIMIT 1",
        (product_id, status),
    ).fetchone()
    return row is not None


def _evaluate_component(con, case):
    intent = case["intent"]
    query = case["query"]
    result = {
        "pred_slots": [],
        "slot_exact": False,
        "slot_f1": 0.0,
        "abstain": False,
        "acceptable": False,
        "gold_answerable": True,
        "detail": {},
    }
    if intent == "search":
        products, parsed = search(con, query, limit=10)
        predicted = [product["product_id"] for product in products[:5]]
        gold = [case["gold_product_id"]]
        rank = predicted.index(gold[0]) + 1 if gold[0] in predicted else 0
        result.update({
            "pred_slots": predicted,
            "slot_exact": bool(predicted and predicted[0] == gold[0]),
            "slot_f1": _set_f1(predicted[:1], gold),
            "detail": {"rank": rank, "fts_error": parsed.get("fts_error")},
        })
        return result
    if intent == "qa":
        product = resolve_product(con, query, limit=5)
        product_id = product["product_id"] if product else None
        gold_id = case["gold_product_id"]
        answerable = _qa_gold_answerable(con, gold_id, case.get("gold_evidence_type"))
        result["gold_answerable"] = answerable
        if product_id is None:
            result["abstain"] = True
            result["pred_slots"] = []
            result["detail"] = {"resolved_product_id": None}
            return result
        qa = qa_product(con, product_id, query)
        rowids = qa.get("evidence_ids", [])
        evidence_valid = verify_evidence(con, product_id, rowids) if rowids else False
        polarity_ok = all(
            item["polarity"] == case.get("gold_evidence_type")
            for item in qa.get("evidence", [])
        )
        correct_product = product_id == gold_id
        acceptable = bool(
            correct_product
            and not qa["abstain"]
            and rowids
            and evidence_valid
            and polarity_ok
            and qa["verification"]["answer"]
        )
        result.update({
            "pred_slots": [product_id],
            "slot_exact": correct_product,
            "slot_f1": _set_f1([product_id], [gold_id]),
            "abstain": qa["abstain"],
            "acceptable": acceptable,
            "detail": {
                "resolved_product_id": product_id,
                "retrieval": qa["retrieval"],
                "evidence_valid": evidence_valid,
                "polarity_ok": polarity_ok,
                "answer_valid": qa["verification"]["answer"],
                "n_evidence": len(rowids),
            },
        })
        return result
    if intent == "compare":
        products = resolve_products(con, query, max_products=2)
        predicted = [product["product_id"] for product in products[:2]]
        gold = case.get("gold_product_ids", [])
        comparison = compare(con, predicted) if len(predicted) >= 2 else None
        exact = set(predicted) == set(gold) and len(predicted) == len(gold)
        grounded = bool(
            comparison
            and comparison["verification"]["all_stats"]
            and comparison["verification"]["answer"]
            and all(item["verification"]["stats"] for item in comparison["items"])
        )
        result.update({
            "pred_slots": predicted,
            "slot_exact": exact,
            "slot_f1": _set_f1(predicted, gold),
            "acceptable": bool(exact and grounded),
            "detail": {
                "grounded": grounded,
                "verdict": comparison["verdict_by_wilson_lo"] if comparison else None,
            },
        })
        return result
    category = resolve_category(con, query)
    gold = case.get("gold_category")
    result["pred_slots"] = [category] if category else []
    if category is None:
        result["abstain"] = True
        return result
    report = category_report(con, category)
    expected = con.execute(
        "SELECT COUNT(*),COALESCE(SUM(n_comments),0) FROM product_stats WHERE sub_category=?",
        (category,),
    ).fetchone()
    stats_valid = (report["n_products"], report["n_comments"]) == (expected[0], expected[1])
    rowids = [item["comment_rowid"] for item in report.get("evidence", [])]
    evidence_valid = verify_evidence(con, None, rowids, category=category) if rowids else False
    exact = category == gold
    result.update({
        "slot_exact": exact,
        "slot_f1": _set_f1([category], [gold]),
        "acceptable": bool(exact and stats_valid and evidence_valid and report.get("top_complaints")),
        "detail": {
            "stats_valid": stats_valid,
            "evidence_valid": evidence_valid,
            "n_products": report["n_products"],
            "n_comments": report["n_comments"],
        },
    })
    return result


def evaluate(con, cases, seed=42):
    dev, test = stratified_split(cases, seed=seed)
    rows = []
    for case in test:
        predicted_intent = route(case["query"])
        component = _evaluate_component(con, case)
        rows.append({
            "case_id": case["id"],
            "gold_intent": case["intent"],
            "pred_intent": predicted_intent,
            "gold_slots": case.get("gold_product_ids") or (
                [case["gold_product_id"]] if case.get("gold_product_id") else (
                    [case["gold_category"]] if case.get("gold_category") else []
                )
            ),
            **component,
        })
    gold_intents = [row["gold_intent"] for row in rows]
    pred_intents = [row["pred_intent"] for row in rows]
    search_rows = [row for row in rows if row["gold_intent"] == "search"]
    qa_rows = [row for row in rows if row["gold_intent"] == "qa"]
    answer_rows = [row for row in rows if row["gold_intent"] in ("qa", "compare", "analytics")]
    answered_qa = [row for row in qa_rows if not row["abstain"]]
    metrics = {
        "evaluation": {
            "seed": seed,
            "test_fraction": 0.2,
            "n_cases": len(cases),
            "n_dev": len(dev),
            "n_test": len(test),
            "llm_used": False,
            "split": "stratified by intent; deterministic shuffle",
            "note": "Gold slots are used only for scoring, never as system inputs.",
        },
        "intent": _classification_report(gold_intents, pred_intents),
        "search": {
            "n": len(search_rows),
            "recall_at_5": _mean([1.0 if row["detail"].get("rank") else 0.0 for row in search_rows]),
            "mrr": _mean([1.0 / row["detail"]["rank"] if row["detail"].get("rank") else 0.0 for row in search_rows]),
            "top1_exact": _mean([float(row["slot_exact"]) for row in search_rows]),
        },
        "qa": {
            "n": len(qa_rows),
            "product_resolution_exact": _mean([float(row["slot_exact"]) for row in qa_rows]),
            "citation_validity_all": _mean([float(row["detail"].get("evidence_valid", False)) for row in qa_rows]),
            "citation_validity_when_answered": _mean([
                float(row["detail"].get("evidence_valid", False)) for row in answered_qa
            ]),
            "abstain_rate": _mean([float(row["abstain"]) for row in qa_rows]),
        },
        "slot": {
            "n": len(rows),
            "exact_match": _mean([float(row["slot_exact"]) for row in rows]),
            "set_f1": _mean([row["slot_f1"] for row in rows]),
        },
        "grounded_answer": _binary_report(
            [int(row["gold_answerable"]) for row in answer_rows],
            [int(row["acceptable"]) for row in answer_rows],
        ),
        "dev_case_ids": [case["id"] for case in dev],
        "test_case_ids": [case["id"] for case in test],
    }
    return metrics, rows


def _write_predictions(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "case_id", "gold_intent", "pred_intent", "gold_slots", "pred_slots",
            "slot_exact", "slot_f1", "abstain", "acceptable", "gold_answerable", "detail",
        ])
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["gold_slots"] = json.dumps(output["gold_slots"], ensure_ascii=False)
            output["pred_slots"] = json.dumps(output["pred_slots"], ensure_ascii=False)
            output["detail"] = json.dumps(output["detail"], ensure_ascii=False)
            writer.writerow(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.environ.get("DIGIKALA_DB", "./work/assistant_full/digikala.sqlite"))
    parser.add_argument("--cases", default="evaluation/section2_cases.jsonl")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with open(args.cases, encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    os.makedirs(args.reports, exist_ok=True)
    con = connect(args.db)
    try:
        metrics, rows = evaluate(con, cases, seed=args.seed)
    finally:
        con.close()
    with open(os.path.join(args.reports, "metrics_assistant.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    _write_predictions(os.path.join(args.reports, "assistant_predictions.csv"), rows)
    print(json.dumps({
        "intent_macro_f1": metrics["intent"]["macro_f1"],
        "search_recall_at_5": metrics["search"]["recall_at_5"],
        "qa_product_resolution_exact": metrics["qa"]["product_resolution_exact"],
        "slot_exact_match": metrics["slot"]["exact_match"],
        "grounded_answer_positive_f1": metrics["grounded_answer"]["positive_f1"],
        "n_test": metrics["evaluation"]["n_test"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
