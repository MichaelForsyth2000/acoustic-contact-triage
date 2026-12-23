"""Say how sure the model really is, and give a short list instead of one guess.

This is conformal prediction. We look at clips the model hasn't trained on, see how
low its probability for the right class can be, and keep every class above that line.
The short list then holds the right class about as often as we ask for.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedGroupKFold


def soften(chance, amount):
    """Spread out the probabilities (amount above 1) or sharpen them (below 1)."""
    logs = np.log(np.clip(chance, 1e-9, 1)) / amount
    powered = np.exp(logs - logs.max(axis=1, keepdims=True))
    return powered / powered.sum(axis=1, keepdims=True)


def fit_softness(chance, truth):
    """The amount that makes the probabilities match how often the model is right."""
    rows = np.arange(len(truth))

    def surprise(log_amount):
        return -np.log(soften(chance, np.exp(log_amount))[rows, truth] + 1e-12).mean()

    return float(np.exp(minimize_scalar(surprise, bounds=(-2, 2), method="bounded").x))


def cutoff(right_chance, miss=0.1):
    """The probability that all but a `miss` share of right answers reach."""
    n = len(right_chance)
    allowed = int(np.floor(miss * (n + 1)))  # how many right answers may fall below the line
    return np.sort(right_chance)[allowed - 1] if allowed > 0 else 0.0


def class_cutoffs(chance, truth, miss=0.1, per_class=True):
    """One cutoff per class, or the same one for all of them."""
    right = chance[np.arange(len(truth)), truth]
    if not per_class:
        return np.full(chance.shape[1], cutoff(right, miss))
    return np.array([cutoff(right[truth == k], miss) for k in range(chance.shape[1])])


def halves(labels, ships, seed=0):
    """Two halves with no ship in both: one sets the cutoffs, the other tests them."""
    split = StratifiedGroupKFold(2, shuffle=True, random_state=seed)
    return next(split.split(np.zeros(len(labels)), labels, ships))
