"""Does a network trained on everyday sounds help with ships? Same folds as before."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acoustic_triage.baselines import feature_columns, fold_scores
from acoustic_triage.data import COMBINED, EMBEDDINGS, FEATURES
from acoustic_triage.splits import make_folds

table = pd.read_csv(FEATURES, low_memory=False)
sonar = table[feature_columns(table)].to_numpy()
heard = np.log1p(np.load(EMBEDDINGS))  # evens out a few very large values
labels = table["label"].to_numpy()
classes = sorted(set(labels))  # the order scikit-learn uses

cnn = pd.read_csv("data/processed/cnn_probabilities.csv")  # our network, ships it never heard
assert (cnn["path"] == table["path"]).all(), "run scripts/run_cnn.py again"


def simple_model(size):
    """Squeeze the inputs to at most 200 numbers, then draw straight boundaries."""
    return make_pipeline(
        StandardScaler(),
        PCA(min(200, size), random_state=0),
        StandardScaler(),
        LogisticRegression(alpha=100, max_iter=2_000),
    )


rows = []
for split in ["new vessel", "random clip"]:
    folds = make_folds(table, split)
    # each model's belief in every class, for clips it wasn't trained on
    beliefs = {}
    for name, inputs in {"pretrained": heard, "sonar": sonar}.items():
        beliefs[name] = np.zeros((len(table), len(classes)))
        for train, test in folds:
            model = simple_model(inputs.shape[1]).fit(inputs[train], labels[train])
            beliefs[name][test] = model.predict_proba(inputs[test])
    answers = {
        "pretrained": beliefs["pretrained"],
        "pretrained + sonar": beliefs["pretrained"] + beliefs["sonar"],
    }
    if split == "new vessel":
        answers["sonar + CNN"] = beliefs["sonar"] + cnn[classes].to_numpy()
        answers["all three"] = beliefs["pretrained"] + beliefs["sonar"] + cnn[classes].to_numpy()
        combined = pd.DataFrame(answers["all three"] / 3, columns=classes)
        combined.insert(0, "path", table["path"])
        combined.to_csv(COMBINED, index=False)  # for the confidence step
    for name, belief in answers.items():
        predicted = np.array(classes)[belief.argmax(1)].astype(object)
        scores = fold_scores(table, folds, predicted)
        rows += [{"split": split, "model": name, **score} for score in scores]
        print(f"{split:12s} {name:20s} accuracy {np.mean([s['accuracy'] for s in scores]):.1%}", flush=True)

results = pd.DataFrame(rows)
results.to_csv("results/pretrained.csv", index=False)
everything = pd.concat([pd.read_csv(f"results/{f}.csv") for f in ["baselines", "cnn", "pretrained"]])
print()
print(everything.groupby(["split", "model"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3).to_string())
