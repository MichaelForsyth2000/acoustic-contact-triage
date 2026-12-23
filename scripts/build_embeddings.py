"""Describe every clip with the 2,048 numbers CNN14 hears in it."""
import time

import numpy as np
import pandas as pd
import torch

from acoustic_triage.cnn import pick_device
from acoustic_triage.data import EMBEDDINGS, FEATURES, RAW
from acoustic_triage.features import RATE, load_clip
from acoustic_triage.pretrained import load_cnn14, same_loudness

BATCH = 32
paths = pd.read_csv(FEATURES, usecols=["path"])["path"]
device = pick_device()
model = load_cnn14("models/cnn14.pt").to(device)
start = time.time()
rows = []
with torch.no_grad():
    for i in range(0, len(paths), BATCH):
        sounds = [load_clip(RAW / path) for path in paths[i : i + BATCH]]
        sounds = np.stack([np.resize(s, 5 * RATE) for s in sounds])  # repeats the few short clips
        sounds = same_loudness(torch.from_numpy(sounds.astype(np.float32)))
        rows.append(model(sounds.to(device)).cpu().numpy())
        print(f"\r{min(i + BATCH, len(paths))} of {len(paths)} clips", end="", flush=True)
embeddings = np.concatenate(rows).astype(np.float32)
np.save(EMBEDDINGS, embeddings)
print(f"\nSaved {embeddings.shape} to {EMBEDDINGS} in {time.time() - start:.0f} s, using {device}")
