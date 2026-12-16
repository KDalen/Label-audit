"""Implement one static audit ranking. Use --include-student to run it.

X_train: 8 by n; y_observed: n. X_validation and y_validation are
the separate allowance of 200 clean labels. p_oof contains predictions
made without fitting each observation's own label. Return a permutation
of 0,...,n-1. The runner reveals clean labels only after selections.
Adaptive querying is optional and requires a documented runner extension.
"""

import numpy as np

from common import classifier
from project1_label_audit.ensemble import DEFAULT_MODELS, out_of_fold_votes
from project1_label_audit.error_score import estimate_label_error_scores
from project1_label_audit.influence import (
    estimate_balanced_accuracy_gains,
    estimate_label_flip_updates,
)


def rank_with_votes(X_train, y_observed, X_validation, y_validation, p_oof, seed):
    X = X_train.T
    votes = out_of_fold_votes(DEFAULT_MODELS, X[:, :2], y_observed, seed)
    disagreement = (np.stack(list(votes.values())) != y_observed).mean(axis=0)

    model = classifier().fit(X, y_observed)
    parameter_updates = estimate_label_flip_updates(model, X, y_observed)
    gains = estimate_balanced_accuracy_gains(model, parameter_updates, X_validation.T, y_validation)
    weight = 500
    print(disagreement.mean(), gains.mean())
    return np.argsort(-(disagreement * gains), kind="stable")


def rank_with_probability_gap(
    X_train, y_observed, X_validation, y_validation, p_oof, seed, *, use_x3=True
):
    """Rank by the probability gap times the estimated gain of a correction."""
    X = X_train.T
    Xv = X_validation.T
    error_scores = estimate_label_error_scores(X, y_observed, Xv, y_validation, seed, use_x3=use_x3)

    model = classifier().fit(X, y_observed)
    parameter_updates = estimate_label_flip_updates(model, X, y_observed)
    gains = estimate_balanced_accuracy_gains(model, parameter_updates, Xv, y_validation)
    return np.argsort(-(error_scores * gains), kind="stable")


def rank_with_probability_gap_and_uncertainty(
    X_train, y_observed, X_validation, y_validation, p_oof, seed, *, use_x3=True
):
    """Prioritize suspicious labels near the fixed classifier's decision boundary."""
    error_scores = estimate_label_error_scores(
        X_train.T, y_observed, X_validation.T, y_validation, seed, use_x3=use_x3
    )
    uncertainty = 1.0 - 2.0 * np.abs(p_oof - 0.5)
    return np.argsort(-(error_scores * uncertainty), kind="stable")


# Select the ranking used by run.py.
# rank = rank_with_probability_gap
rank = rank_with_probability_gap_and_uncertainty
# rank = rank_with_votes
