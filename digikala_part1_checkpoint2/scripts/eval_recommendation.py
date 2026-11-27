import argparse
import csv
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from assistant.data_layer import connect
from assistant.eval import save_json
from assistant.text import normalize_persian

LABELS = ["recommended", "not_recommended", "no_idea"]


def clean_text(value):
    text = str(value or "").strip()
    if text.lower() in ("", "nan", "none"):
        return ""
    return normalize_persian(text)


def load_sample(con, limit):
    rows = con.execute(
        "SELECT c.rowid AS comment_rowid,c.product_id,c.recommendation_status AS y,"
        "c.title,c.body,c.advantages,c.disadvantages "
        "FROM comments c JOIN canonical_comment_ids cc ON cc.comment_rowid=c.rowid "
        "WHERE c.recommendation_status IN ('recommended','not_recommended','no_idea') "
        "AND ((c.rowid*48271)%2147483647)<70000000000 "
        "ORDER BY c.rowid LIMIT ?",
        (limit,),
    ).fetchall()
    texts, labels, groups, rowids = [], [], [], []
    for row in rows:
        parts = [clean_text(row[key]) for key in ("title", "body", "advantages", "disadvantages")]
        text = " ".join(part for part in parts if part)
        if not text:
            continue
        texts.append(text)
        labels.append(row["y"])
        groups.append(str(row["product_id"]))
        rowids.append(row["comment_rowid"])
    return texts, np.array(labels), np.array(groups), rowids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.environ.get("DIGIKALA_DB", "./work/assistant_full/digikala.sqlite"))
    parser.add_argument("--sample-size", type=int, default=200000)
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.reports, exist_ok=True)
    con = connect(args.db)
    try:
        texts, labels, groups, rowids = load_sample(con, args.sample_size)
    finally:
        con.close()
    if len(set(labels)) < 2:
        raise RuntimeError("sample does not contain enough recommendation classes")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_index, test_index = next(splitter.split(texts, labels, groups))
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=120000,
        sublinear_tf=True,
    )
    classifier = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=args.seed)
    x_train = vectorizer.fit_transform([texts[index] for index in train_index])
    x_test = vectorizer.transform([texts[index] for index in test_index])
    classifier.fit(x_train, labels[train_index])
    predicted = classifier.predict(x_test)
    gold = labels[test_index]
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=LABELS, zero_division=0
    )
    matrix = confusion_matrix(gold, predicted, labels=LABELS).tolist()
    metrics = {
        "labels": LABELS,
        "precision": [float(value) for value in precision],
        "recall": [float(value) for value in recall],
        "f1": [float(value) for value in f1],
        "support": [int(value) for value in support],
        "macro_f1": float(f1_score(gold, predicted, labels=LABELS, average="macro", zero_division=0)),
        "confusion_matrix": matrix,
        "n_sample": len(texts),
        "n_train": len(train_index),
        "n_test": len(test_index),
        "n_train_products": len(set(groups[train_index])),
        "n_test_products": len(set(groups[test_index])),
        "seed": args.seed,
        "model": "Persian text TF-IDF char_wb(3,5) + balanced LinearSVC",
        "n_features": int(len(vectorizer.vocabulary_)),
        "sampling": "deterministic modular rowid sample; canonical comments only",
        "split": "80/20 GroupShuffleSplit by product_id; no product appears in both partitions",
        "leakage_controls": [
            "No product aggregates, prices, ratings, or comment counts are features.",
            "All comments from a product stay in the same partition.",
            "Only the target comment text and its stored title/advantages/disadvantages are used.",
        ],
        "limitations": [
            "A 200k deterministic sample is used for tractable local evaluation; the assistant database still processes all canonical comments.",
            "Labels are the dataset recommendation_status, not independent human annotations.",
            "The score is a text baseline, not a calibrated probability or a production-quality estimator.",
        ],
    }
    save_json(os.path.join(args.reports, "metrics_recommendation.json"), metrics)
    matrices = {"recommendation": matrix}
    assistant_path = os.path.join(args.reports, "metrics_assistant.json")
    if os.path.exists(assistant_path):
        with open(assistant_path, encoding="utf-8") as handle:
            assistant_metrics = json.load(handle)
        matrices["assistant_intent"] = assistant_metrics["intent"]["confusion_matrix"]
        matrices["assistant_grounded_answer"] = assistant_metrics["grounded_answer"]["confusion_matrix"]
    save_json(os.path.join(args.reports, "confusion_matrices.json"), matrices)
    with open(os.path.join(args.reports, "recommendation_predictions.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["comment_rowid", "product_id", "y_true", "y_pred"])
        for index, prediction in zip(test_index, predicted):
            writer.writerow([rowids[index], groups[index], labels[index], prediction])
    print(json.dumps({
        "macro_f1": metrics["macro_f1"],
        "n_sample": metrics["n_sample"],
        "n_train": metrics["n_train"],
        "n_test": metrics["n_test"],
        "n_features": metrics["n_features"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
