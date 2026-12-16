"""Return 16 nonnegative sensor weights, with positive sum.

source_class_errors: 16 by 6, estimated on source validation observations.
history: list of dicts with y (audited labels) and predictions
(16 by number audited, stored BEFORE those labels were revealed).
An empty history means no target labels are available. Classes are 0,...,5.
Only these labels may influence the weights. The runner normalizes weights.
"""
def weights(source_class_errors,history):
    raise NotImplementedError('Implement your reliability and weighting rule here.')
