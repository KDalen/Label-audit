"""Learn the expected net reduction in error from acquiring a gyroscope.

fit: X_acc is 36 by n, standardized using classifier-training people only;
cheap_probabilities is n by 6; gain is +1 for a correction, -1 for a newly
introduced error, and 0 otherwise. subject identifies eight fit people.
score: called with ONE observation, shape (36,1) and probabilities (1,6).
Return one expected benefit. A request occurs when benefit > cost.
Do not modify fitted state while scoring or retain other scored windows.
Your focused ablation may be run as a separate saved version of this module.
"""
def fit(X_acc,cheap_probabilities,gain,subject):
    raise NotImplementedError('Fit your acquisition rule here.')

def score(state,X_acc,cheap_probabilities):
    raise NotImplementedError('Predict one benefit using cheap information only.')
