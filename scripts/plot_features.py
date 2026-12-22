"""Draw what the features pick up: overall shape, tones and propeller beat."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from acoustic_triage.data import CLASSES, FEATURES, RAW
from acoustic_triage.features import (
    CENTRES,
    DEMON_BANDS,
    demon_spectrum,
    load_clip,
    tone_spectrum,
)

table = pd.read_csv(FEATURES)
bands = [c for c in table.columns if c.startswith("band_")]
tones = [c for c in table.columns if c.startswith("tone_max_")]

summary = table.groupby("label")[tones + ["demon_high_hz", "demon_high_strength"]].median()
print(summary.loc[CLASSES].round(1).T.to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for label in CLASSES:
    axes[0].semilogx(CENTRES, table.loc[table["label"] == label, bands].median(), label=label)
axes[0].set(title="Overall shape (median clip)", xlabel="frequency (Hz)", ylabel="relative level (dB)")
axes[0].legend()

# The clearest tug tones and tanker propeller beat, to show what the method finds.
tug = table[table["label"] == "tug"].nlargest(1, "tone_max_50_100").iloc[0]
axes[1].plot(*tone_spectrum(load_clip(RAW / tug["path"])), linewidth=0.8)
axes[1].set(title="Tones (LOFAR), clearest tug", xlabel="frequency (Hz)", ylabel="above local noise (dB)")

tanker = table[table["label"] == "tanker"].nlargest(1, "demon_high_strength").iloc[0]
axes[2].plot(*demon_spectrum(load_clip(RAW / tanker["path"]), DEMON_BANDS["high"]), linewidth=0.8)
axes[2].set(title="Propeller beat (DEMON), clearest tanker", xlabel="pulses per second", ylabel="above median (dB)")

fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/features.png", dpi=150)
print("Saved figures/features.png")
