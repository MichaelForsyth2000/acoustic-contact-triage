"""Compare the CNN's training settings without looking at fold 1's test ships.

Uses only the training part of fold 1. Each setting is scored on ships held back
from that training part, with two different sets of held-back ships.
"""
import time

import numpy as np
import pandas as pd
import torch

from acoustic_triage.cnn import train_cnn
from acoustic_triage.data import FEATURES, PICTURES
from acoustic_triage.splits import make_folds

SETTINGS = {
    "25 epochs": dict(epochs=25),
    "12 epochs": dict(epochs=12),
    "25 epochs, blended": dict(epochs=25, blend=0.4),
    "40 epochs, blended": dict(epochs=40, blend=0.4),
}

table = pd.read_csv(FEATURES, low_memory=False)
pictures = torch.from_numpy(np.load(PICTURES).astype(np.float32) / 10)[:, None]
train, _ = make_folds(table, "new vessel")[0]  # the test half is thrown away here

rows = []
for name, setting in SETTINGS.items():
    for seed in [0, 1]:
        start = time.time()
        _, history = train_cnn(pictures, table, train, "new vessel", seed=seed, **setting)
        epoch, loss, accuracy = min(history, key=lambda h: h[1])
        rows.append(dict(setting=name, seed=seed, best_epoch=epoch, loss=loss, accuracy=accuracy))
        print(f"{name:20s} seed {seed}: loss {loss:.3f}, accuracy {accuracy:.1%} at epoch {epoch}, {time.time() - start:.0f} s", flush=True)

results = pd.DataFrame(rows)
results.to_csv("results/cnn_tuning.csv", index=False)
print("\nAverage over the two sets of held-back ships (lower loss is better):")
print(results.groupby("setting")[["loss", "accuracy", "best_epoch"]].mean().sort_values("loss").round(3).to_string())
