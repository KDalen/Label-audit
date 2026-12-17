"""Implement one static audit ranking. Use --include-student to run it.

X_train: 8 by n; y_observed: n. X_validation and y_validation are
the separate allowance of 200 clean labels. p_oof contains predictions
made without fitting each observation's own label. Return a permutation
of 0,...,n-1. The runner reveals clean labels only after selections.
Adaptive querying is optional and requires a documented runner extension.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler


def rank(X_train, y_observed, X_validation, y_validation, p_oof, seed):
    p_err = np.where(y_observed == 1, 1.0 - p_oof, p_oof)

    X_tr = X_train.T
    X_val = X_validation.T
    y_val = y_validation

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    n_val = len(y_val)
    w_val = np.where(
        y_val == 1,
        n_val / (2.0 * np.sum(y_val == 1)),
        n_val / (2.0 * np.sum(y_val == 0)),
    )

    C = 1.0
    base_clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
    base_clf.fit(X_tr_s, y_observed)
    base_val_prob = base_clf.predict_proba(X_val_s)[:, 1]
    base_val_loss = log_loss(y_val, base_val_prob, sample_weight=w_val, labels=[0, 1])

    top_k = 200
    candidates = np.argsort(-p_err, kind="stable")[:top_k]

    scores = np.zeros(len(y_observed), dtype=float)

    for idx in candidates:
        y_flipped = y_observed.copy()
        y_flipped[idx] = 1 - y_flipped[idx]

        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        clf.fit(X_tr_s, y_flipped)
        val_prob = clf.predict_proba(X_val_s)[:, 1]
        val_loss = log_loss(y_val, val_prob, sample_weight=w_val, labels=[0, 1])

        loss_reduction = base_val_loss - val_loss
        scores[idx] = p_err[idx] * max(0.0, loss_reduction)

    return np.argsort(-scores, kind="stable")

