"""Train interchangeable classifiers for the Project 1 audit ranking."""

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DEFAULT_MODELS = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression()),
    "svm": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
}


def fit_ensemble(models, X_fold_train, y_fold_train):
    """Fit fresh models on one fold, with one example per row of X."""
    fitted_models = {}
    for name, estimator in models.items():
        model = clone(estimator)
        model.fit(X_fold_train, y_fold_train)
        fitted_models[name] = model
    return fitted_models


def out_of_fold_votes(models, X, y, seed):
    """Return one held-out prediction per example for each named model."""
    votes = {name: np.empty_like(y) for name in models}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, held_out in folds.split(X, y):
        fitted_models = fit_ensemble(models, X[train], y[train])
        for name, model in fitted_models.items():
            votes[name][held_out] = model.predict(X[held_out])
    return votes
