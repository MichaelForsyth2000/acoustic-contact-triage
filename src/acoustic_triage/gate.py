"""Decide whether a new model may replace the current one.

Both are judged on the same clips, from ships neither of them trained on.
"""
import numpy as np
from sklearn.metrics import recall_score

MOST_LOST = 0.03  # no kind of vessel may get more than 3 points worse


def recalls(belief, truth):
    """Share of each kind it gets right."""
    return recall_score(truth, belief.argmax(1), labels=range(belief.shape[1]), average=None, zero_division=0)


def confidence_error(belief, truth, bins=10):
    """Average gap between how sure the model sounds and how often it's right."""
    sure, right = belief.max(1), belief.argmax(1) == truth
    where = np.minimum((sure * bins).astype(int), bins - 1)
    return sum(abs(sure[where == b].mean() - right[where == b].mean()) * (where == b).mean() for b in np.unique(where))


def gain_range(new, now, truth, ships, repeats=1000, seed=0):
    """The gain in accuracy, and its 95% range if we had met a different set of ships."""
    difference = (new.argmax(1) == truth).astype(float) - (now.argmax(1) == truth)
    _, ship = np.unique(ships, return_inverse=True)
    total, clips = np.bincount(ship, difference), np.bincount(ship)
    # whole ships are redrawn, because clips of one ship aren't independent
    drawn = np.random.default_rng(seed).integers(len(clips), size=(repeats, len(clips)))
    gains = total[drawn].sum(1) / clips[drawn].sum(1)
    return difference.mean(), *np.percentile(gains, [2.5, 97.5])


def compare(new, now, truth, ships, classes):
    """Every rule, and whether the new model passes it."""
    gain, low, high = gain_range(new, now, truth, ships)
    change = recalls(new, truth) - recalls(now, truth)
    worst = change.argmin()
    error_new, error_now = confidence_error(new, truth), confidence_error(now, truth)
    rules = {
        "clearly more accurate": (low > 0, f"gain {gain:+.1%}, range {low:+.1%} to {high:+.1%}"),
        "no kind gets much worse": (change[worst] >= -MOST_LOST, f"worst is {classes[worst]}, {change[worst]:+.1%}"),
        "still honest about confidence": (error_new <= error_now + 0.02, f"error {error_new:.1%}, was {error_now:.1%}"),
    }
    return {name: (bool(passed), why) for name, (passed, why) in rules.items()}
