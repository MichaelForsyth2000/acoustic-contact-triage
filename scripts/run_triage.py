"""A simulated watch: more contacts than one person can check. Who should they hear first?

A contact is one ship on one day. Every contact gets an automatic answer, then a
simulated operator corrects as many as they have time for. All ships are unheard, and
some are fishing boats, pleasure craft and sailing boats, which the model can't name.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustic_triage.cnn import pick_device, predict
from acoustic_triage.confidence import fit_softness, soften
from acoustic_triage.data import CLASSES, COMBINED, UNKNOWNS
from acoustic_triage.search import load_everything, load_network, unheard_folds
from acoustic_triage.triage import by_contact, right_after_review, risk
from acoustic_triage.unknowns import classifier, squeeze

OPERATOR = 0.9  # assumed: how often the person gets it right
SHIFTS = 200  # random orders for "first come, first served"

table, pictures, numbers = load_everything()
kind, passage = table["label"].to_numpy(), table["passage"].to_numpy()
familiar = np.isin(kind, CLASSES)

# known ships: the combined answers from step 5. New kinds: ask the same three models.
chance = np.zeros((len(table), len(CLASSES)))
chance[familiar] = pd.read_csv(COMBINED)[CLASSES].to_numpy()
for k, test in enumerate(unheard_folds(table), start=1):
    new = test[~familiar[test]]
    train = np.setdiff1d(np.flatnonzero(familiar), test)
    chance[new] = predict(load_network(k, pick_device()), pictures[new], pick_device()) / 3
    for part in numbers.values():
        step = squeeze(part[train])
        model = classifier(step.transform(part[train]), kind[train])
        columns = [list(model.classes_).index(c) for c in CLASSES]
        chance[new] += model.predict_proba(step.transform(part[new]))[:, columns] / 3
truth = np.array([CLASSES.index(name) if name in CLASSES else -1 for name in kind])
chance = soften(chance, fit_softness(chance[familiar], truth[familiar]))

scores = pd.read_csv(UNKNOWNS / "scores.csv")
assert (scores["path"].to_numpy() == table["path"].to_numpy()).all(), "run scripts/run_unknowns.py again"
names, chance = by_contact(chance, passage)
_, unfamiliar = by_contact(scores["unknown_score"].to_numpy(), passage)
_, first = np.unique(passage, return_index=True)
kind = kind[first]
pd.DataFrame(chance, columns=CLASSES).assign(contact=names, unfamiliar=unfamiliar, really=kind).to_csv(
    "data/processed/contacts.csv", index=False)  # for the reports
answer = np.array(CLASSES)[chance.argmax(axis=1)]
auto_right = answer == kind
print(f"{len(names)} contacts, {np.isin(kind, CLASSES).mean():.0%} of a kind it knows. Automatic answers right: {auto_right.mean():.1%}")

random = np.random.default_rng(0)
ORDERS = {
    "first come, first served": [random.permutation(len(names)) for _ in range(SHIFTS)],
    "least sure first": [np.argsort(-(1 - chance.max(axis=1)), kind="stable")],
    "most unfamiliar first": [np.argsort(-unfamiliar, kind="stable")],
    "riskiest first (both)": [np.argsort(-risk(chance, unfamiliar), kind="stable")],
}
curves, rows = {}, []
for name, orders in ORDERS.items():
    curves[name] = np.mean([right_after_review(order, auto_right, OPERATOR) for order in orders], axis=0)
    for share in [0.1, 0.2, 0.3, 0.5]:
        n = int(share * len(names))
        caught = np.mean([(~auto_right[order[:n]]).sum() for order in orders]) / (~auto_right).sum()
        rows.append({"order": name, "time for": share, "right after review": curves[name][n], "mistakes reached": caught})
results = pd.DataFrame(rows)
results.to_csv("results/triage.csv", index=False)
print(results.pivot(index="order", columns="time for").loc[list(ORDERS)].round(3).to_string())

queue = pd.DataFrame({"contact": names, "answer": answer, "confidence": chance.max(axis=1).round(3),
                      "unfamiliar": unfamiliar.round(3), "risk": risk(chance, unfamiliar).round(3), "really": kind})
queue = queue.sort_values("risk", ascending=False)
queue.to_csv("data/processed/queue.csv", index=False)
print("\nTop of the queue:\n" + queue.head(8).drop(columns="contact").to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5))
colours = ["#898781", "#eb6834", "#1baf7a", "#2a78d6"]
for (name, curve), colour in zip(curves.items(), colours):
    ax.plot(np.linspace(0, 1, len(curve)), curve, color=colour, linewidth=2, label=name)
ax.set(xlim=(0, 1), xlabel="share of contacts the operator has time to check", ylabel="share of contacts named correctly")
ax.set_xticks(np.arange(0, 1.01, 0.25), ["none", "25%", "50%", "75%", "all"])
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Which contacts should a person hear first?", loc="left")
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/triage.png", dpi=150)
print("\nSaved results/triage.csv and figures/triage.png")
