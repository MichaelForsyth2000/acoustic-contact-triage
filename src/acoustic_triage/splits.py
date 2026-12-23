"""Three ways to split the clips into training and test sets.

The only thing that changes is what is kept together:
- random clip : nothing. 5-second clips from one ship passage land on both sides.
- new passage : all of a ship's clips from one day stay together, but the
                same ship on another day can be on the other side.
- new vessel  : everything from one ship stays together, so every test ship is unseen.
"""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SPLITS = ["random clip", "new passage", "new vessel"]


def split_groups(table, split):
    """A group name per clip. Clips that share a name are never separated."""
    day = table["date"].astype(str)
    vessel = table["vessel"].astype(str)
    if split == "new passage":
        return vessel + "_" + day
    if split == "new vessel":
        # background has no vessel, so keep each day of it together instead
        return vessel.where(table["vessel"] != 0, "background_" + day)
    raise ValueError(f"no groups for split {split!r}")


def make_folds(table, split, n_folds=5, seed=0):
    """Pairs of (train rows, test rows). Every clip is tested exactly once."""
    blank = np.zeros(len(table))
    if split == "random clip":
        folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        return list(folds.split(blank, table["label"]))
    folds = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    return list(folds.split(blank, table["label"], split_groups(table, split)))
