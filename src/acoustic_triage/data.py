"""Find the clips on disk, their labels and their published splits."""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/uniqueship")
FEATURES = Path("data/processed/features.csv")
PICTURES = Path("data/processed/pictures.npy")
EMBEDDINGS = Path("data/processed/embeddings.npy")
COMBINED = Path("data/processed/combined_probabilities.csv")
UNKNOWNS = Path("data/processed/unknowns")  # the same three, for vessel types never trained on
EVIDENCE = Path("data/processed/evidence.jsonl")  # one line per contact
CLASSES = ["cargo", "tanker", "tug", "passengership", "background"]
UNKNOWN = ["fishing", "pleasurecraft", "sailing"]
FOLDS = range(1, 6)
KEEP = ["path", "label", "MMSI", "date", "hydrophone", "mean_distance"]


def load_clips(classes=CLASSES):
    """One row per clip. Columns fold_1 to fold_5 say train, validation or test."""
    clips = None
    for fold in FOLDS:
        rows = pd.concat(
            pd.read_csv(
                RAW / f"fold_{fold}" / f"metadata_5s_{part}.csv", usecols=KEEP, low_memory=False
            ).assign(**{f"fold_{fold}": part})
            for part in ["train", "validation", "test"]
        )
        rows = rows[rows["label"].isin(classes)]
        if clips is None:
            clips = rows
        else:
            clips = clips.merge(rows[["path", f"fold_{fold}"]], on="path", validate="one_to_one")
    clips["path"] = clips["path"].str.removeprefix("../")
    clips["vessel"] = clips["MMSI"].astype(int)  # 0 means background, no vessel
    return clips.drop(columns="MMSI").reset_index(drop=True)
