"""Measure the vessel types the model was never taught: fishing, pleasure craft and sailing.

Makes the same features, pictures and CNN14 numbers as for the known classes.
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from acoustic_triage.cnn import pick_device
from acoustic_triage.data import RAW, UNKNOWN, UNKNOWNS, load_clips
from acoustic_triage.features import RATE, clip_features, load_clip
from acoustic_triage.pictures import clip_picture
from acoustic_triage.pretrained import load_cnn14, same_loudness


def measure(path):
    return clip_features(RAW / path), clip_picture(load_clip(RAW / path))


def main():
    clips = load_clips(UNKNOWN)
    clips = clips[[(RAW / path).exists() for path in clips["path"]]].reset_index(drop=True)
    print(clips.groupby("label").agg(clips=("path", "size"), vessels=("vessel", "nunique")).to_string())
    UNKNOWNS.mkdir(parents=True, exist_ok=True)

    start = time.time()
    with Pool() as pool:
        features, pictures = zip(*pool.imap(measure, clips["path"], chunksize=50))
    pd.concat([clips, pd.DataFrame(features)], axis=1).to_csv(UNKNOWNS / "features.csv", index=False)
    np.save(UNKNOWNS / "pictures.npy", np.stack(pictures))
    print(f"Features and pictures done in {time.time() - start:.0f} s")

    device = pick_device()
    model = load_cnn14("models/cnn14.pt").to(device)
    rows = []
    with torch.no_grad():
        for i in range(0, len(clips), 32):
            sounds = [load_clip(RAW / path) for path in clips["path"][i : i + 32]]
            sounds = np.stack([np.resize(s, 5 * RATE) for s in sounds]).astype(np.float32)
            rows.append(model(same_loudness(torch.from_numpy(sounds)).to(device)).cpu().numpy())
            print(f"\r{min(i + 32, len(clips))} of {len(clips)} clips", end="", flush=True)
    np.save(UNKNOWNS / "embeddings.npy", np.concatenate(rows))
    print(f"\nSaved everything to {UNKNOWNS} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()