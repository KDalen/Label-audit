"""Estimate label errors from the gap between clean and observed labels."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def estimate_label_error_scores(X_train, y_observed, X_validation, y_validation, seed, *, use_x3):
    """Return one probability-gap score per training row. Examples are rows."""
    # fit a clean logitist regression model on the validation set
    clean_model = LogisticRegression().fit(X_validation[:, :2], y_validation)
    clean_probability = clean_model.predict_proba(X_train[:, :2])[:, 1]

    train_margin = clean_model.decision_function(X_train[:, :2])
    validation_margin = clean_model.decision_function(X_validation[:, :2])
    
    class_0_center = validation_margin[y_validation == 0].mean()
    class_1_center = validation_margin[y_validation == 1].mean()
    
    midpoint = (class_0_center + class_1_center) / 2
    
    scale = validation_margin.std() or 1.0
    distance = (train_margin - midpoint) / scale
    near_boundary = np.exp(-0.5 * distance**2)

    predictors = [distance, near_boundary]
    if use_x3:
        predictors.append(near_boundary * X_train[:, 2])

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    noisy_probability = cross_val_predict(
        LogisticRegression(),
        np.column_stack(predictors),
        y_observed,
        cv=folds,
        method="predict_proba",
    )[:, 1]

    class_1_gap = noisy_probability - clean_probability
    observed_label_gap = np.where(y_observed == 1, class_1_gap, -class_1_gap)
    return np.maximum(observed_label_gap, 0.0)
