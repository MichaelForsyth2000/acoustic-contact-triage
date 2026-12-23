"""Baseline classifiers and how they are scored."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_GROUPS = ("band_", "tone_", "demon_")


def feature_columns(table):
    return [c for c in table.columns if c.startswith(FEATURE_GROUPS)]


def make_model(name, seed=0):
    if name == "logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000))
    if name == "random forest":
        return RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    raise ValueError(f"unknown model {name!r}")


MODELS = ["logistic regression", "random forest"]


def predict_folds(table, folds, model_name):
    """A prediction for every clip, each made by a model that did not train on it."""
    features = table[feature_columns(table)].to_numpy()
    labels = table["label"].to_numpy()
    predicted = np.empty(len(table), dtype=object)
    for train, test in folds:
        model = make_model(model_name).fit(features[train], labels[train])
        predicted[test] = model.predict(features[test])
    return predicted


def fold_scores(table, folds, predicted):
    """Accuracy and macro F1 (every class counts equally) for each fold."""
    labels = table["label"].to_numpy()
    return [
        {
            "fold": k,
            "accuracy": accuracy_score(labels[test], predicted[test].astype(str)),
            "macro_f1": f1_score(labels[test], predicted[test].astype(str), average="macro"),
        }
        for k, (_, test) in enumerate(folds, start=1)
    ]
