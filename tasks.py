"""Evaluation tasks.

MVP ships cell-type annotation. Add batch-integration and OOD-robustness here;
each task takes embeddings + labels and returns a metrics dict.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score


def annotation_task(embedding, y, test_size=0.3, k=15, seed=0):
    """Cell-type annotation: train kNN on part of the embedding, score the rest.

    Returns accuracy, macro-F1, and per-class accuracy with confidence
    (the classifier's mean predicted probability for its chosen class).
    """
    Xtr, Xte, ytr, yte = train_test_split(
        embedding, y, test_size=test_size, random_state=seed, stratify=y
    )
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)

    acc = accuracy_score(yte, pred)
    f1 = f1_score(yte, pred, average="macro")

    per_class = {}
    for cls in np.unique(yte):
        mask = yte == cls
        cls_acc = accuracy_score(yte[mask], pred[mask])
        cls_conf = float(proba[mask].max(axis=1).mean())
        per_class[int(cls)] = {"accuracy": float(cls_acc), "confidence": cls_conf}

    return {
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "mean_confidence": float(proba.max(axis=1).mean()),
        "per_class": per_class,
    }
