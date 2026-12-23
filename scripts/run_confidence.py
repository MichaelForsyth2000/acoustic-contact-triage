"""How far can we trust the model's confidence, and when should it ask a person?

Each fold's model is checked on ships it never heard. Half of those ships set the
softness and the cutoffs, the other half test them, then the halves swap over.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustic_triage.confidence import class_cutoffs, fit_softness, halves, soften
from acoustic_triage.data import CLASSES, COMBINED, FEATURES
from acoustic_triage.splits import make_folds, split_groups

MISS = 0.1  # the right class may be missing from 1 short list in 10
REPEATS = 20  # different ways to halve the ships
MERCHANT = [CLASSES.index("cargo"), CLASSES.index("tanker")]  # near-identical by ear

table = pd.read_csv(FEATURES, low_memory=False)
combined = pd.read_csv(COMBINED)
assert (combined["path"] == table["path"]).all(), "run scripts/run_pretrained.py again"
chance = combined[CLASSES].to_numpy()
truth = table["label"].map(CLASSES.index).to_numpy()
ships = split_groups(table, "new vessel").to_numpy()
folds = [test for _, test in make_folds(table, "new vessel")]

rows = []
for seed in range(REPEATS):
    honest = np.zeros_like(chance)
    lists = {"one cutoff": np.zeros(chance.shape, bool), "cutoff per class": np.zeros(chance.shape, bool)}
    for test in folds:
        a, b = halves(truth[test], ships[test], seed)
        for setting, checking in [(test[a], test[b]), (test[b], test[a])]:
            amount = fit_softness(chance[setting], truth[setting])
            honest[checking] = soften(chance[checking], amount)
            known = soften(chance[setting], amount)
            for name in lists:
                limits = class_cutoffs(known, truth[setting], MISS, name == "cutoff per class")
                lists[name][checking] = honest[checking] >= limits
    for name, listed in lists.items():
        found = listed[np.arange(len(truth)), truth]
        single = listed.sum(axis=1) == 1
        merchant = listed[:, MERCHANT].all(axis=1) & (listed.sum(axis=1) == 2)
        rows.append({
            "method": name, "repeat": seed, "right class listed": found.mean(),
            **{label: found[truth == k].mean() for k, label in enumerate(CLASSES)},
            "average length": listed.sum(axis=1).mean(),
            "one answer": single.mean(), "right when one answer": found[single].mean(),
            "just cargo or tanker": merchant.mean(), "right when cargo or tanker": found[merchant].mean(),
        })
    if seed == 0:  # keep one short list per clip for the later steps
        listed = lists["cutoff per class"]
        out = pd.DataFrame(honest, columns=CLASSES)
        out.insert(0, "path", table["path"])
        out["shortlist"] = [" ".join(np.array(CLASSES)[row]) for row in listed]
        out.to_csv("data/processed/shortlists.csv", index=False)
        before, after = chance, honest

results = pd.DataFrame(rows)
results.to_csv("results/confidence.csv", index=False)
print(results.drop(columns="repeat").groupby("method").mean().T.round(3).to_string())
print("\nMost common short lists:")
print(out["shortlist"].replace("", "(empty)").value_counts(normalize=True).head(8).round(3).to_string())


def reliability(chance):
    """How sure it says it is against how often it's right, in ten steps."""
    sure, right = chance.max(axis=1), chance.argmax(axis=1) == truth
    step = np.minimum((sure * 10).astype(int), 9)
    kept = [s for s in range(10) if (step == s).sum() >= 50]
    said = np.array([sure[step == s].mean() for s in kept])
    was = np.array([right[step == s].mean() for s in kept])
    share = np.array([(step == s).mean() for s in kept])
    return said, was, (share * abs(said - was)).sum() / share.sum()


BLUE, ORANGE, INK, GREY = "#2a78d6", "#eb6834", "#0b0b0b", "#898781"
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].plot([0.2, 1], [0.2, 1], color=GREY, linewidth=1, linestyle="--")
axes[0].text(0.29, 0.25, "perfectly honest", color=GREY)
print()
for name, values, colour in [("before", before, ORANGE), ("after adjusting", after, BLUE)]:
    said, was, gap = reliability(values)
    print(f"Confidence {name}: off by {gap:.1%} on average")
    axes[0].plot(said, was, color=colour, linewidth=2, marker="o", markersize=8, label=f"{name} (off by {gap:.1%})")
axes[0].set(xlim=(0.2, 1), ylim=(0.2, 1), xlabel="how sure it says it is", ylabel="how often it's right")
axes[0].set_title("Does its confidence match reality?", loc="left")
axes[0].legend(frameon=False, loc="upper left")

means = results.groupby("method")[["right class listed"] + CLASSES].mean()
spots = np.arange(means.shape[1])
for offset, (name, colour) in zip([-0.2, 0.2], [("one cutoff", ORANGE), ("cutoff per class", BLUE)]):
    bars = axes[1].bar(spots + offset, means.loc[name], width=0.37, color=colour, label=name)
    axes[1].bar_label(bars, fmt=lambda v: f"{v:.0%}", color=INK, fontsize=8, padding=2, zorder=3,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
axes[1].axhline(1 - MISS, color=GREY, linewidth=1, linestyle="--")
axes[1].set_xticks(spots, ["overall"] + CLASSES, fontsize=9)
axes[1].set(ylim=(0, 1.18), yticks=np.arange(0, 1.01, 0.25), ylabel="short lists holding the right class")
axes[1].set_title(f"Does the short list keep its {1 - MISS:.0%} promise?", loc="left")
axes[1].legend(frameon=False, loc="upper right", ncols=2)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/confidence.png", dpi=150)
print("Saved results/confidence.csv and figures/confidence.png")