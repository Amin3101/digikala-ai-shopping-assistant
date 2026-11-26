"""Evaluation helpers: metrics, confusion matrix."""
import json, csv, os
from collections import Counter, defaultdict
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

def cls_metrics(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    macro = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {"labels": labels, "precision": [float(x) for x in p], "recall": [float(x) for x in r],
            "f1": [float(x) for x in f], "support": [int(x) for x in s], "macro_f1": float(macro),
            "confusion_matrix": cm}

def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
