"""Approximate correction effects for the fixed class-weighted classifier."""

import numpy as np
from scipy.special import expit


def estimate_label_flip_updates(model, X_train, y_observed):
    """Return one estimated parameter shift per candidate label correction."""
    scaler, logistic = model.named_steps.values()
    design = np.column_stack((scaler.transform(X_train), np.ones(len(y_observed))))
    probabilities = model.predict_proba(X_train)[:, 1]
    class_counts = np.bincount(y_observed, minlength=2)
    class_weights = len(y_observed) / (2 * class_counts)

    # Work with the summed training objective. The intercept has no penalty.
    curvature = class_weights[y_observed] * probabilities * (1 - probabilities)
    hessian = design.T @ (curvature[:, None] * design)
    hessian[:-1, :-1] += np.eye(design.shape[1] - 1) / logistic.C

    residuals = probabilities - y_observed
    gradients = residuals[:, None] * design
    class_gradients = np.stack((gradients[y_observed == 0].sum(axis=0),
                                gradients[y_observed == 1].sum(axis=0)))

    # A flip changes both inverse-frequency weights used by the evaluator.
    flipped_labels = 1 - y_observed
    rows = np.arange(len(y_observed))
    corrected_counts = np.tile(class_counts, (len(rows), 1))
    corrected_counts[rows, y_observed] -= 1
    corrected_counts[rows, flipped_labels] += 1
    corrected_weights = len(rows) / (2 * corrected_counts)
    gradient_changes = (corrected_weights - class_weights) @ class_gradients

    # Replace the candidate's own contribution after reweighting its old class.
    candidate_change = (
        corrected_weights[rows, flipped_labels] * (probabilities - flipped_labels)
        - corrected_weights[rows, y_observed] * residuals
    )
    gradient_changes += candidate_change[:, None] * design
    return -np.linalg.solve(hessian, gradient_changes.T).T


def estimate_balanced_accuracy_gains(model, parameter_updates, X_validation, y_validation):
    """Score approximate corrections by the change in soft balanced accuracy."""
    scaler = model.named_steps["standardscaler"]
    design = np.column_stack((scaler.transform(X_validation), np.ones(len(y_validation))))
    label_signs = 2 * y_validation.astype(float) - 1
    margins = label_signs * model.decision_function(X_validation)
    updated_margins = margins[:, None] + label_signs[:, None] * (design @ parameter_updates.T)

    # Give each validation class equal total weight, and smooth the decision threshold.
    validation_weights = 0.5 / np.bincount(y_validation, minlength=2)[y_validation]
    return validation_weights @ (expit(updated_margins) - expit(margins[:, None]))
