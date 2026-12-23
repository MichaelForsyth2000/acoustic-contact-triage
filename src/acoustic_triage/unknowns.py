"""Three ways to notice a kind of vessel the model was never taught.

Each one gives a score per clip. A higher score means "I don't recognise this".
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def squeeze(train, size=200):
    """Fit a step that boils many measurements down to at most `size` numbers."""
    size = min(size, *train.shape)
    return make_pipeline(StandardScaler(), PCA(size, random_state=0), StandardScaler()).fit(train)


def classifier(train, labels):
    return LogisticRegression(alpha=100, max_iter=2_000).fit(train, labels)


def unsure(chance):
    """1. The usual model isn't confident in any class."""
    return 1 - chance.max(axis=1)


class Distance:
    """2. The clip sounds far from the centre of every known class."""

    def __init__(self, train, labels):
        names = np.unique(labels)
        self.centres = [train[labels == name].mean(axis=0) for name in names]
        spread = [train[labels == name] - centre for name, centre in zip(names, self.centres)]
        self.shape = LedoitWolf().fit(np.concatenate(spread))

    def score(self, clips):
        return np.min([self.shape.mahalanobis(clips - centre) for centre in self.centres], axis=0)


class Taught:
    """3. The model has an extra class, "other", learned from other kinds of vessel."""

    def __init__(self, train, labels, others):
        names = np.concatenate([labels, np.full(len(others), "other")])
        self.model = classifier(np.concatenate([train, others]), names)
        self.column = list(self.model.classes_).index("other")

    def score(self, clips):
        return self.model.predict_proba(clips)[:, self.column]


def alarm_level(known_scores, false_alarms=0.1):
    """The score that only this share of known vessels go above."""
    return np.quantile(known_scores, 1 - false_alarms)
