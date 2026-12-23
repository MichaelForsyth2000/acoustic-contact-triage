"""Can the monitor tell when something is wrong with the sound, without knowing any answers?

Part 1 breaks the hydrophone on purpose, in ways where we know the damage.
Part 2 watches real sound from the later years, using only the earlier ones as "usual".
"""
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acoustic_triage.baselines import feature_columns
from acoustic_triage.data import FEATURES, RAW
from acoustic_triage.drift import Watch
from acoustic_triage.features import RATE, band_features, demon_features, load_clip, tone_features

BATCH = 200


def quieter(sound, random):
    return sound * 0.25


def hum(sound, random):
    time = np.arange(len(sound)) / RATE
    return sound + sound.std() * np.sin(2 * np.pi * 50 * time + random.uniform(0, 6))


def muffled(sound, random):
    return sosfiltfilt(butter(2, 1_000, fs=RATE, output="sos"), sound) + 0.05 * sound


def hiss(sound, random):
    return sound + sound.std() * random.standard_normal(len(sound))


FAULTS = {"nothing wrong": None, "everything quieter": quieter, "electrical hum": hum, "muffled": muffled, "hiss": hiss}


def measure(job):
    path, fault, seed = job
    sound = load_clip(RAW / path)
    if FAULTS[fault]:
        sound = FAULTS[fault](sound, np.random.default_rng(seed))
    return {**band_features(sound), **tone_features(sound), **demon_features(sound)}


def main():
    table = pd.read_csv(FEATURES, low_memory=False)
    columns = feature_columns(table)
    values, labels, days = table[columns].to_numpy(), table["label"].to_numpy(), table["date"].to_numpy()
    early = days < 20200101
    model = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2_000)).fit(values[early], labels[early])
    season = pd.to_datetime(table["date"].astype(str)).dt.to_period("Q").astype(str).to_numpy()  # such as 2017Q3
    watch = Watch(values[early], season[early], BATCH)
    print(f"Usual sound: {early.sum()} clips from before 2020. The alarm goes off above {watch.alarm:.3f}")

    # part 1: the same later clips, with a different fault each time
    random = np.random.default_rng(0)
    seen = set(table["vessel"][early]) - {0}
    later = np.flatnonzero(~early & ~table["vessel"].isin(seen).to_numpy())  # ships the model never heard
    picked = random.choice(later, min(BATCH, len(later)), replace=False)
    rows = []
    with Pool() as pool:
        for fault in FAULTS:
            jobs = [(table["path"][i], fault, i) for i in picked]
            changed = pd.DataFrame(pool.map(measure, jobs, chunksize=10))[columns].to_numpy()
            gaps = watch.gaps(changed)
            rows.append({"fault": fault, "difference": gaps.mean(), "alarm": gaps.mean() > watch.alarm,
                         "right": (model.predict(changed) == labels[picked]).mean(), "most changed": columns[gaps.argmax()]})
    faults = pd.DataFrame(rows)
    print("\n" + faults.round(3).to_string(index=False))

    # part 2: real sound, one batch per season
    rows = []
    for name in sorted(set(season[~early])):
        inside = later[season[later] == name]
        if len(inside) >= BATCH // 4:
            batch = random.choice(inside, min(BATCH, len(inside)), replace=False)
            gap = watch.difference(values[batch])
            rows.append({"when": name, "clips": len(inside), "difference": gap, "alarm": gap > watch.alarm,
                         "right": (model.predict(values[inside]) == labels[inside]).mean()})
    real = pd.DataFrame(rows)
    print("\n" + real.round(3).to_string(index=False))
    faults.round(4).to_csv("results/drift_faults.csv", index=False)
    real.round(4).to_csv("results/drift_real.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
    for ax, names, data, title in [(axes[0], faults["fault"], faults, "Sound I broke on purpose"),
                                   (axes[1], real["when"], real, "Real sound from later years")]:
        ax.barh(names, data["difference"], height=0.6, color=["#eb6834" if a else "#2a78d6" for a in data["alarm"]])
        for y, right in enumerate(data["right"]):
            ax.text(0.005, y, f"{right:.0%} right", va="center", color="white", fontsize=9, weight="bold")
        ax.axvline(watch.alarm, color="#0b0b0b", linewidth=1, linestyle="--")
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.set_xlabel("Difference from the usual sound")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Orange bars pass the alarm level (dashed line)", x=0.01, ha="left", fontsize=10, color="#5c5b57")
    fig.savefig("figures/drift.png", dpi=160)


if __name__ == "__main__":
    main()
