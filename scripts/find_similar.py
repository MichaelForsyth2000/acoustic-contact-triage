"""Search with one clip and show the closest past recordings, as an operator would see them.

    python3 scripts/find_similar.py                  a random clip
    python3 scripts/find_similar.py --kind tug       a random tug
    python3 scripts/find_similar.py --seed 3         a different random clip
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from acoustic_triage.cnn import pick_device
from acoustic_triage.search import (
    Fingerprint,
    Library,
    cnn_numbers,
    load_everything,
    load_network,
    unheard_folds,
)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--kind", help="for example tug, tanker or sailing")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

table, pictures, numbers = load_everything()
choices = np.arange(len(table)) if args.kind is None else np.flatnonzero(table["label"] == args.kind)
if len(choices) == 0:
    raise SystemExit(f"No clips of kind {args.kind!r}")
asked = np.random.default_rng(args.seed).choice(choices)
k = next(k for k, rows in enumerate(unheard_folds(table), start=1) if asked in rows)
numbers["ours"] = cnn_numbers(load_network(k, pick_device()), pictures, pick_device())

passage = table["passage"].to_numpy()
prints = Fingerprint(list(numbers.values())).make(list(numbers.values()))
found, scores = Library(prints, passage).search(prints[[asked]], k=10, skip=passage[[asked]])

print(f"Asked with: {table['label'][asked]}, recorded {table['date'][asked]} (this network never heard this ship)\n")
result = table.loc[found[0], ["label", "date", "mean_distance"]].reset_index(drop=True)
result.insert(0, "similarity", scores[0].round(2))
result["same ship"] = np.where(table["ship"].to_numpy()[found[0]] == table["ship"][asked], "yes", "")
result.index += 1
print(result.rename(columns={"label": "kind", "mean_distance": "distance (m)"}).to_string(na_rep=""))

fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
titles = [f"asked with: {table['label'][asked]}"]
titles += [f"match {i + 1}: {table['label'][row]} ({score:.2f})" for i, (row, score) in enumerate(zip(found[0], scores[0]))]
for ax, row, title in zip(axes, [asked, *found[0]], titles):
    ax.imshow(pictures[row, 0], origin="lower", aspect="auto", cmap="viridis", vmin=-2, vmax=2, extent=[0, 5, 0, 92])
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("seconds")
axes[0].set_yticks([0, 92 * 0.25, 92 * 0.5, 92 * 0.75, 92], ["20 Hz", "100 Hz", "500 Hz", "2.5 kHz", "12.5 kHz"])
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/similar.png", dpi=150)
print("\nSaved figures/similar.png")