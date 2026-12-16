"""Implement one static audit ranking. Use --include-student to run it.

X_train: 8 by n; y_observed: n. X_validation and y_validation are
the separate allowance of 200 clean labels. p_oof contains predictions
made without fitting each observation's own label. Return a permutation
of 0,...,n-1. The runner reveals clean labels only after selections.
Adaptive querying is optional and requires a documented runner extension.
"""
def rank(X_train,y_observed,X_validation,y_validation,p_oof,seed):
    raise NotImplementedError('Implement your audit ranking here.')
