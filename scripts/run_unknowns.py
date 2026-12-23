"""Can it tell when it hears a kind of vessel it was never taught?

Known clips come from ships the models never heard. For the "taught" method, the
type being tested is always left out: it learns "other" from the remaining two.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from acoustic_triage.baselines import feature_columns
from acoustic_triage.cnn import SmallCNN, pick_device, predict
from acoustic_triage.confidence import halves
from acoustic_triage.data import CLASSES, COMBINED, EMBEDDINGS, FEATURES, UNKNOWN, UNKNOWNS
from acoustic_triage.splits import make_folds, split_groups
from acoustic_triage.unknowns import Distance, Taught, alarm_level, classifier, squeeze, unsure

FALSE_ALARMS = 0.1
METHODS = ["unsure", "distance", "taught"]


def summer(rows):
    """Small boats are mostly out from May to September, so we also compare like with like."""
    return pd.to_datetime(rows["date"].astype(str)).dt.month.between(5, 9).to_numpy()


def ranking(known, unknown):
    """How often an unknown clip scores above a known one. 50% is a coin toss."""
    return roc_auc_score(np.r_[np.zeros(len(known)), np.ones(len(unknown))], np.r_[known, unknown])


table = pd.read_csv(FEATURES, low_memory=False)
strange = pd.read_csv(UNKNOWNS / "features.csv", low_memory=False)
labels = table["label"].to_numpy()
ships = split_groups(table, "new vessel").to_numpy()
columns = feature_columns(table)
known = {"sonar": table[columns].to_numpy(), "cnn14": np.log1p(np.load(EMBEDDINGS))}
unknown = {"sonar": strange[columns].to_numpy(), "cnn14": np.log1p(np.load(UNKNOWNS / "embeddings.npy"))}
pictures = torch.from_numpy(np.load(UNKNOWNS / "pictures.npy").astype(np.float32) / 10)[:, None]
combined = pd.read_csv(COMBINED)[CLASSES].to_numpy()  # already made by models that never heard the ship
known_summer, unknown_summer = summer(table), summer(strange)

rows, strange_scores, known_scores = [], np.zeros(len(strange)), np.zeros(len(table))
for k, (train, test) in enumerate(make_folds(table, "new vessel"), start=1):
    network = SmallCNN().to(pick_device())
    network.load_state_dict(torch.load(f"models/cnn_fold{k}.pt", map_location="cpu", weights_only=True))
    belief = predict(network, pictures, pick_device())
    small = {}
    for name in known:
        step = squeeze(known[name][train])
        small[name] = step.transform(known[name][train]), step.transform(known[name][test]), step.transform(unknown[name])
        model = classifier(small[name][0], labels[train])
        belief = belief + model.predict_proba(small[name][2])[:, [list(model.classes_).index(c) for c in CLASSES]]
    distance = Distance(small["sonar"][0], labels[train])
    setting, checking = halves(labels[test], ships[test])

    for kind in UNKNOWN:
        tested = (strange["label"] == kind).to_numpy()
        taught = [Taught(a, labels[train], c[~tested]) for a, _, c in small.values()]
        scores = {
            "unsure": (unsure(combined[test]), unsure(belief[tested] / 3)),
            "distance": (distance.score(small["sonar"][1]), distance.score(small["sonar"][2][tested])),
            "taught": (
                np.mean([t.score(b) for t, (_, b, _) in zip(taught, small.values())], axis=0),
                np.mean([t.score(c[tested]) for t, (_, _, c) in zip(taught, small.values())], axis=0),
            ),
        }
        for method, (ours, theirs) in scores.items():
            level = alarm_level(ours[setting], FALSE_ALARMS)
            rows.append({
                "fold": k, "unknown type": kind, "method": method,
                "caught": (theirs > level).mean(), "false alarms": (ours[checking] > level).mean(),
                "ranking": ranking(ours, theirs),
                "ranking, May to Sep": ranking(ours[known_summer[test]], theirs[unknown_summer[tested]]),
            })
        known_scores[test] += scores["taught"][0] / len(UNKNOWN)
        strange_scores[tested] += scores["taught"][1] / 5
    print(f"\rfold {k} of 5 done", end="", flush=True)

results = pd.DataFrame(rows)
results.to_csv("results/unknowns.csv", index=False)
means = results.drop(columns="fold").groupby(["method", "unknown type"]).mean()
print("\n" + means.loc[METHODS].round(3).to_string())
level = alarm_level(known_scores, FALSE_ALARMS)
print("\nWhich known classes set off the false alarms (taught)?")
print(pd.Series(known_scores > level).groupby(labels).mean().loc[CLASSES].round(3).to_string())
pd.concat([
    table[["path", "label"]].assign(unknown_score=known_scores),
    strange[["path", "label"]].assign(unknown_score=strange_scores),
]).assign(flagged=lambda d: d["unknown_score"] > level).to_csv(UNKNOWNS / "scores.csv", index=False)

NAMES = ["it isn't sure", "it sounds different", 'taught what "other" sounds like']
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, (method, name, colour) in enumerate(zip(METHODS, NAMES, ["#eb6834", "#1baf7a", "#2a78d6"])):
    bars = ax.bar(np.arange(3) + (i - 1) * 0.27, means.loc[method].loc[UNKNOWN, "caught"], 0.25, color=colour, label=name)
    ax.bar_label(bars, fmt=lambda v: f"{v:.0%}", color="#0b0b0b", fontsize=9, padding=2, zorder=3,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
ax.axhline(FALSE_ALARMS, color="#898781", linewidth=1, linestyle="--")
ax.text(2.45, FALSE_ALARMS, "guessing", color="#898781", va="bottom")
ax.set_xticks(range(3), ["fishing", "pleasure craft", "sailing"])
ax.set(xlim=(-0.5, 2.8), ylim=(0, 1), ylabel="share of unknown vessels caught")
ax.set_title("How often does it notice a vessel type it was never taught?", loc="left")
ax.legend(frameon=False, loc="upper left", title=f"at {FALSE_ALARMS:.0%} false alarms", alignment="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/unknowns.png", dpi=150)
print("\nSaved results/unknowns.csv and figures/unknowns.png")
