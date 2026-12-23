"""Notice when incoming sound stops looking like the sound the models learned from.

This needs no labels, so it can run at sea where nobody knows the right answers.
"""
import numpy as np


class Watch:
    def __init__(self, usual, periods, batch=200, repeats=20, seed=0):
        """`usual` is one row of features per clip. `periods` says which season each clip is from."""
        random = np.random.default_rng(seed)
        normal = []
        for period in np.unique(periods):  # how different does one ordinary season look from all the others?
            inside = np.flatnonzero(periods == period)
            if len(inside) < batch // 4:
                continue
            self.usual = np.sort(usual[periods != period], axis=0)
            for _ in range(repeats):
                picked = random.choice(inside, min(batch, len(inside)), replace=False)
                normal.append(self.difference(usual[picked]))
        self.alarm = np.quantile(normal, 0.95)
        self.usual = np.sort(usual, axis=0)

    def gaps(self, batch):
        """For each feature, the biggest gap between the two cumulative curves (0 = same, 1 = no overlap)."""
        out = []
        for column, usual in zip(np.sort(batch, axis=0).T, self.usual.T):
            points = np.concatenate([column, usual])
            ours = np.searchsorted(column, points, side="right") / len(column)
            theirs = np.searchsorted(usual, points, side="right") / len(usual)
            out.append(abs(ours - theirs).max())
        return np.array(out)

    def difference(self, batch):
        return self.gaps(batch).mean()
