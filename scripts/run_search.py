"""Does searching by sound bring back useful past recordings?

Two questions, both asked with ships our network never heard:
1. Are the ten closest past passages the same kind of vessel?
2. If this very ship was also recorded at least two days away, does it turn up in the top ten?

The library also holds fishing boats, pleasure craft and sailing boats. No network
was trained on those, so they show what happens when a new kind is simply added.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustic_triage.cnn import pick_device
from acoustic_triage.data import CLASSES, UNKNOWN
from acoustic_triage.search import (
    Fingerprint,
    Library,
    cnn_numbers,
    load_everything,
    load_network,
    unheard_folds,
)

K = 10
KINDS = CLASSES + UNKNOWN
WAYS = {"sonar": ["sonar"], "cnn14": ["cnn14"], "our CNN": ["ours"], "all three": ["sonar", "cnn14", "ours"]}

table, pictures, numbers = load_everything()
kind, ship, passage = (table[c].to_numpy() for c in ["label", "ship", "passage"])
# a ship can only be found again if it was also recorded at least two days away,
# which rules out one passage that simply ran past midnight
date = pd.to_datetime(table["date"].astype(str))
day = (date - date.min()).dt.days
first, last = day.groupby(ship).transform("min"), day.groupby(ship).transform("max")
again = ((day - first > 1) | (last - day > 1)).to_numpy() & (kind != "background")
day = day.to_numpy()

rows = []
for k, test in enumerate(unheard_folds(table), start=1):
    numbers["ours"] = cnn_numbers(load_network(k, pick_device()), pictures, pick_device())
    past = np.setdiff1d(np.arange(len(table)), test)
    asked = test[again[test]]
    for way, parts in WAYS.items():
        maker = Fingerprint([numbers[p][past] for p in parts])
        prints = maker.make([numbers[p] for p in parts])
        start = time.time()
        found, _ = Library(prints[past], passage[past]).search(prints[test], K)
        speed = (time.time() - start) / len(test)
        same_kind = kind[past][found] == kind[test][:, None]
        # for question 2 the library is everything except the passage we're asking about
        found, _ = Library(prints, passage).search(prints[asked], K, skip=passage[asked])
        apart = abs(day[found] - day[asked][:, None]) > 1
        same_ship = ((ship[found] == ship[asked][:, None]) & apart).any(axis=1)
        for name in KINDS:
            mine, theirs = kind[test] == name, kind[asked] == name
            rows.append({
                "fold": k, "way": way, "kind": name, "same kind in top 10": same_kind[mine].mean(),
                "first match same kind": same_kind[mine, 0].mean(),
                "same ship in top 10": same_ship[theirs].mean() if theirs.any() else np.nan,
                "ms per search": speed * 1000,
            })
    print(f"\rfold {k} of 5 done", end="", flush=True)

results = pd.DataFrame(rows)
results.to_csv("results/search.csv", index=False)
# what you'd get by picking ten past passages at random
passages = pd.DataFrame({"kind": kind, "passage": passage}).drop_duplicates()
luck = passages["kind"].value_counts(normalize=True)[KINDS]
days = pd.Series(passage).groupby(ship).transform("nunique").to_numpy()
ship_luck = (K * (days[again] - 1) / len(passages)).mean()
measures = ["same kind in top 10", "first match same kind", "same ship in top 10"]
print("\n" + results.groupby("way")[measures + ["ms per search"]].mean().loc[list(WAYS)].round(3).to_string())
print(f"By luck, the same ship would turn up {ship_luck:.1%} of the time ({again.sum()} clips asked)")
detail = results[results["way"] == "all three"].groupby("kind")[measures].mean().loc[KINDS]
detail["by luck"] = luck
print("\nAll three together, by kind:\n" + detail.round(3).to_string())

fig, ax = plt.subplots(figsize=(10, 4.8))
colours = ["#2a78d6"] * len(CLASSES) + ["#1baf7a"] * len(UNKNOWN)
bars = ax.bar(KINDS, detail["same kind in top 10"], 0.6, color=colours)
ax.bar_label(bars, fmt=lambda v: f"{v:.0%}", color="#0b0b0b", padding=2)
for i, chance in enumerate(luck):
    ax.plot([i - 0.38, i + 0.38], [chance, chance], color="#0b0b0b", linewidth=2, label="picking at random" if i == 0 else None)
ax.bar(0, 0, color="#2a78d6", label="kinds our network was trained on")
ax.bar(0, 0, color="#1baf7a", label="new kinds, added without any training")
ax.set(ylim=(0, 1), ylabel="share of the ten closest passages")
ax.set_title("Search by sound: how many of the ten closest are the same kind of vessel?", loc="left")
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/search.png", dpi=150)
print("\nSaved results/search.csv and figures/search.png")
