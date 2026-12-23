"""The headline: same clips, same models, three ways of splitting them."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from acoustic_triage.baselines import MODELS, fold_scores, predict_folds
from acoustic_triage.data import CLASSES, FEATURES
from acoustic_triage.splits import SPLITS, make_folds

table = pd.read_csv(FEATURES, low_memory=False)
print(f"{len(table)} clips. Guessing the most common class: {table['label'].value_counts(normalize=True).max():.1%}")

rows, predictions = [], {}
for split in SPLITS:
    folds = make_folds(table, split)
    for model in MODELS:
        predicted = predict_folds(table, folds, model)
        predictions[split, model] = predicted
        scores = fold_scores(table, folds, predicted)
        rows += [{"split": split, "model": model, **score} for score in scores]
        accuracy = [s["accuracy"] for s in scores]
        print(f"{split:12s} {model:20s} accuracy {np.mean(accuracy):.1%} (folds {min(accuracy):.1%} to {max(accuracy):.1%})")

results = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
results.to_csv("results/baselines.csv", index=False)
summary = results.groupby(["model", "split"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
print("\n" + summary.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
means = results.pivot_table(index="split", columns="model", values="accuracy").loc[SPLITS]
spread = results.pivot_table(index="split", columns="model", values="accuracy", aggfunc="std").loc[SPLITS]
means.plot.bar(ax=axes[0], yerr=spread, capsize=4, rot=0)
axes[0].axhline(1 / len(CLASSES), color="grey", linestyle="--", label="guessing")
axes[0].set(ylim=(0, 1), xlabel="", ylabel="accuracy", title="Same clips, three ways to split them")
axes[0].legend()

matrix = confusion_matrix(
    table["label"], predictions["new vessel", "random forest"].astype(str), labels=CLASSES, normalize="true"
)
axes[1].imshow(matrix, cmap="Blues", vmin=0, vmax=1)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        colour = "white" if matrix[i, j] > 0.5 else "black"
        axes[1].text(j, i, f"{matrix[i, j]:.0%}", ha="center", va="center", color=colour)
axes[1].set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
axes[1].set_yticks(range(len(CLASSES)), CLASSES)
axes[1].set(xlabel="predicted", ylabel="actual", title="Random forest on unseen vessels")
fig.tight_layout()
fig.savefig("figures/baselines.png", dpi=150)
print("\nConfusion on unseen vessels (rows are the true class):")
print(pd.DataFrame(matrix, CLASSES, CLASSES).round(2).to_string())
print("Saved results/baselines.csv and figures/baselines.png")
