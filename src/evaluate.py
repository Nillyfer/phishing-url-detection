"""Scoring helpers shared by all models."""
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def evaluate(y_true, y_pred) -> dict:
    """Return the main scores. Positive class = 1 = phishing."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
    }


def print_confusion(scores: dict, title: str = "") -> None:
    """Print a small labelled confusion matrix."""
    if title:
        print(title)
    print("                    predicted safe   predicted phishing")
    print(f"actually safe       {scores['TN']:>14,}   {scores['FP']:>18,}")
    print(f"actually phishing   {scores['FN']:>14,}   {scores['TP']:>18,}\n")