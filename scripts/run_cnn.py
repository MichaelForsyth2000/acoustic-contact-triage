"""Train the CNN on the same folds as the baselines and compare."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from acoustic_triage.baselines import fold_scores
from acoustic_triage.cnn import SmallCNN, pick_device, predict, train_cnn
from acoustic_triage.data import CLASSES, FEATURES, PICTURES
from acoustic_triage.splits import make_folds

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--splits", nargs="+", default=["new vessel", "random clip"])
parser.add_argument("--folds", type=int, default=5, help="run only the first N folds")
args = parser.parse_args()

table = pd.read_csv(FEATURES, low_memory=False)
pictures = np.load(PICTURES).astype(np.float32)
assert len(pictures) == len(table), "run scripts/build_pictures.py again"
pictures = torch.from_numpy(pictures / 10)[:, None]  # roughly -2 to 2, which networks prefer
weights = sum(p.numel() for p in SmallCNN().parameters())
print(f"{len(table)} clips, {weights:,} weights, training on {pick_device()}")

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
rows = []
for split in args.splits:
    folds = make_folds(table, split)[: args.folds]
    chance = np.full((len(table), len(CLASSES)), np.nan)
    for k, (train, test) in enumerate(folds, start=1):
        start = time.time()
        model, history = train_cnn(pictures, table, train, split)
        chance[test] = predict(model, pictures[test], pick_device())
        accuracy = (np.array(CLASSES)[chance[test].argmax(1)] == table["label"].to_numpy()[test]).mean()
        print(f"{split} fold {k}: {accuracy:.1%} after {len(history)} epochs, {time.time() - start:.0f} s", flush=True)
        if split == "new vessel":
            torch.save(model.state_dict(), f"models/cnn_fold{k}.pt")
    predicted = np.array(CLASSES)[np.nan_to_num(chance).argmax(1)].astype(object)
    rows += [{"split": split, "model": "small CNN", **s} for s in fold_scores(table, folds, predicted)]
    if split == "new vessel":
        # every clip's probabilities, from a model that never heard that ship
        out = pd.DataFrame(chance, columns=CLASSES)
        out.insert(0, "path", table["path"])
        out.to_csv("data/processed/cnn_probabilities.csv", index=False)
        done = ~np.isnan(chance[:, 0])
        matrix = confusion_matrix(table["label"][done], predicted[done].astype(str), labels=CLASSES, normalize="true")
        print("\nConfusion on unseen vessels (rows are the true class):")
        print(pd.DataFrame(matrix, CLASSES, CLASSES).round(2).to_string(), "\n")

results = pd.DataFrame(rows)
if args.folds == 5:  # a partial run is only a trial, so don't save it as a result
    results.to_csv("results/cnn.csv", index=False)
    results = pd.concat([pd.read_csv("results/baselines.csv"), results])
print(results.groupby(["split", "model"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3).to_string())
