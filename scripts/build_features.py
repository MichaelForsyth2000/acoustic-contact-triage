"""Work out the features for every clip and save them as one table."""
import time
from multiprocessing import Pool

import pandas as pd

from acoustic_triage.data import FEATURES, RAW, load_clips
from acoustic_triage.features import clip_features


def main():
    clips = load_clips()
    files = [RAW / path for path in clips["path"]]
    start = time.time()
    rows = []
    with Pool() as pool:  # one worker per processor core
        for row in pool.imap(clip_features, files, chunksize=50):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(f"\r{len(rows)} of {len(files)} clips", end="", flush=True)
    print(f"\nDone in {time.time() - start:.0f} s")

    table = pd.concat([clips, pd.DataFrame(rows)], axis=1)
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(FEATURES, index=False)
    print(f"Saved {len(table)} clips x {len(rows[0])} features to {FEATURES}")
    print(f"Missing feature values: {table[list(rows[0])].isna().sum().sum()}")


if __name__ == "__main__":
    main()
