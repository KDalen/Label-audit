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
from project1_label_audit.influence import (
    estimate_balanced_accuracy_gains,
    estimate_label_flip_updates,
)


def rank(X_train, y_observed, X_validation, y_validation, p_oof, seed):
    X = X_train.T
    votes = out_of_fold_votes(DEFAULT_MODELS, X[:, :4], y_observed, seed)
    disagreement = (np.stack(list(votes.values())) != y_observed).mean(axis=0)

    model = classifier().fit(X, y_observed)
    parameter_updates = estimate_label_flip_updates(model, X, y_observed)
    gains = estimate_balanced_accuracy_gains(model, parameter_updates, X_validation.T, y_validation)
    return np.argsort(-(disagreement * gains), kind="stable")
