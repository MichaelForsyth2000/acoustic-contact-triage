"""Check the download and draw one example clip per class."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import spectrogram

RAW = Path("data/raw/uniqueship")

# Any one fold lists every clip, so read fold 1 and join its three parts.
clips = pd.concat(
    pd.read_csv(RAW / "fold_1" / f"metadata_5s_{part}.csv", low_memory=False)
    for part in ["train", "validation", "test"]
)
clips["file"] = [RAW / p.removeprefix("../") for p in clips["path"]]
clips = clips[[f.exists() for f in clips["file"]]]
clips["vessel"] = clips["MMSI"].where(clips["MMSI"] != 0)  # background has no vessel
clips["year"] = clips["date"] // 10_000

summary = clips.groupby("label").agg(
    clips=("file", "size"),
    vessels=("vessel", "nunique"),
    first_year=("year", "min"),
    last_year=("year", "max"),
    median_distance_m=("mean_distance", "median"),
)
print(summary.round(0).to_string())
print(f"\n{len(clips)} clips, {clips['vessel'].nunique()} vessels")

fig, axes = plt.subplots(1, len(summary), figsize=(3 * len(summary), 3.5), sharey=True)
for ax, label in zip(np.atleast_1d(axes), summary.index):
    # the middle clip by distance, so no class gets a flattering example
    rows = clips[clips["label"] == label].sort_values(["mean_distance", "path"])
    sound, rate = sf.read(rows["file"].iloc[len(rows) // 2])
    freq, time, power = spectrogram(sound, rate, nperseg=8192, noverlap=6144)
    keep = freq <= 1000
    level = 10 * np.log10(power[keep] + 1e-20)
    ax.pcolormesh(time, freq[keep], level - np.median(level), vmin=-10, vmax=25, cmap="magma")
    ax.set(title=label, xlabel="time (s)")
np.atleast_1d(axes)[0].set_ylabel("frequency (Hz)")
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/example_clips.png", dpi=150)
print("Saved figures/example_clips.png")