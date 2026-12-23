"""Turn every clip into a picture and save them as one array (about 250 MB)."""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from acoustic_triage.data import FEATURES, PICTURES, RAW
from acoustic_triage.features import load_clip
from acoustic_triage.pictures import clip_picture


def picture_from(path):
    return clip_picture(load_clip(RAW / path))


def main():
    # same rows, same order as the feature table, so picture i belongs to row i
    paths = pd.read_csv(FEATURES, usecols=["path"])["path"]
    start = time.time()
    with Pool() as pool:
        pictures = np.stack(list(pool.imap(picture_from, paths, chunksize=50)))
    np.save(PICTURES, pictures)
    print(f"Saved {pictures.shape} to {PICTURES} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
