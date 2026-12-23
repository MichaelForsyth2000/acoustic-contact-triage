"""Does the model learn faster when it chooses what to ask the operator about?

Start with a few labelled contacts. Each round the operator names some more, and the
model is trained again and tested on ships it never heard. All eight kinds are
learned from scratch here. Our own CNN is left out, because it has already seen the labels.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustic_triage.search import load_everything, unheard_folds
from acoustic_triage.triage import by_contact, pick
from acoustic_triage.unknowns import classifier, squeeze

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--start", type=int, default=100, help="contacts labelled at the start")
parser.add_argument("--step", type=int, default=100, help="contacts labelled each round")
parser.add_argument("--rounds", type=int, default=15)
args = parser.parse_args()
WAYS = ["random", "least sure", "torn between two"]

table, _, numbers = load_everything()
clip_kind, passage = table["label"].to_numpy(), table["passage"].to_numpy()
rows = []
for k, test in enumerate(unheard_folds(table), start=1):
    pool = np.setdiff1d(np.arange(len(table)), test)
    # the squeeze never looks at labels, so it may use the whole unlabelled pool
    steps = {name: squeeze(part[pool], 100) for name, part in numbers.items()}
    clips = np.concatenate([steps[name].transform(part) for name, part in numbers.items()], axis=1)
    names, sounds = by_contact(clips[pool], passage[pool])
    _, first = np.unique(passage[pool], return_index=True)
    kind = clip_kind[pool][first]
    _, test_sounds = by_contact(clips[test], passage[test])
    _, first = np.unique(passage[test], return_index=True)
    test_kind = clip_kind[test][first]

    for way in WAYS:
        random = np.random.default_rng(k)  # the same starting contacts for every way
        labelled = np.zeros(len(names), bool)
        labelled[random.choice(len(names), args.start, replace=False)] = True
        for _ in range(args.rounds + 1):
            model = classifier(sounds[labelled], kind[labelled])
            right = model.predict(test_sounds) == test_kind
            each = pd.Series(right).groupby(test_kind).mean()
            rows.append({"fold": k, "way": way, "labels": labelled.sum(), "accuracy": right.mean(), "average over kinds": each.mean()})
            left = np.flatnonzero(~labelled)
            if len(left) < args.step:
                break
            labelled[left[pick(way, model.predict_proba(sounds[left]), args.step, random)]] = True
    print(f"\rfold {k} of 5 done", end="", flush=True)

results = pd.DataFrame(rows)
results.to_csv("results/active_learning.csv", index=False)
means = results.groupby(["labels", "way"])[["accuracy", "average over kinds"]].mean().unstack()
print("\n" + means.iloc[:: max(1, len(means) // 8)].round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
for ax, measure in zip(axes, ["accuracy", "average over kinds"]):
    for way, colour in zip(WAYS, ["#898781", "#eb6834", "#2a78d6"]):
        ax.plot(means.index, means[measure][way], color=colour, linewidth=2, label=way)
    ax.set(xlabel="contacts the operator has named", ylabel=measure)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_title("Does choosing what to ask help it learn faster?", loc="left")
axes[1].set_title("The same, with every kind counting equally", loc="left")
axes[0].legend(frameon=False, loc="lower right", title="which contacts it asks about", alignment="left")
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/active_learning.png", dpi=150)
print("\nSaved results/active_learning.csv and figures/active_learning.png")
