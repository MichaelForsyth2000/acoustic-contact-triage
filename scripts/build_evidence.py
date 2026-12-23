"""Collect everything the system knows about each contact into one small record.

This is all a report writer gets to see. The true kind is stored next to the
evidence for scoring, and is never shown to the writer.
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from acoustic_triage.cnn import pick_device
from acoustic_triage.confidence import class_cutoffs
from acoustic_triage.data import CLASSES, EVIDENCE, RAW
from acoustic_triage.features import DEMON_BANDS, demon_spectrum, load_clip, tone_spectrum
from acoustic_triage.reports import decide, next_step, spoken
from acoustic_triage.search import Fingerprint, Library, cnn_numbers, load_everything, load_network, unheard_folds
from acoustic_triage.triage import risk
from acoustic_triage.unknowns import alarm_level

CLEAR_TONE, CLEAR_BEAT = 8, 15  # dB above the noise around it


def listen(path):
    """The clearest steady tones and the propeller beat in one clip."""
    sound = load_clip(RAW / path)
    freq, excess = tone_spectrum(sound)
    excess[(freq < 10) | (freq >= 1_000)] = 0
    tones = []
    while len(tones) < 3 and excess.max() >= CLEAR_TONE:
        top = excess.argmax()
        tones.append({"hz": int(freq[top]), "db_above_noise": int(round(excess[top]))})
        excess[abs(freq - freq[top]) <= 5] = 0  # the same tone spills into its neighbours
    freq, excess = demon_spectrum(sound, DEMON_BANDS["high"])
    clear = excess.max() >= CLEAR_BEAT
    beat = {"pulses_per_second": round(float(freq[excess.argmax()]), 1), "db_above_noise": int(round(excess.max()))}
    return tones or "no clear tones", beat if clear else "no clear beat"


def closest(matches, how_many=3):
    """The best matches to show an operator, no two from the same passage."""
    best = matches.drop_duplicates("passage").head(how_many)
    return [{"clip": m.path, "kind": m.label, "date": str(m.date)} for m in best.itertuples()]


def main():
    contacts = pd.read_csv("data/processed/contacts.csv")
    table, pictures, numbers = load_everything()
    passage = table["passage"].to_numpy()
    rows = table.groupby("passage").indices  # the clips of each contact
    chance, unfamiliar = contacts[CLASSES].to_numpy(), contacts["unfamiliar"].to_numpy()
    fold = np.zeros(len(table), int)
    for k, test in enumerate(unheard_folds(table), start=1):
        fold[test] = k
    contacts["fold"] = [fold[rows[name][0]] for name in contacts["contact"]]
    middle = np.array([rows[name][len(rows[name]) // 2] for name in contacts["contact"]])  # the clip we listen to
    known = contacts["really"].isin(CLASSES).to_numpy()
    truth = contacts["really"].map({name: i for i, name in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy()

    with Pool() as pool:
        heard = pool.map(listen, table["path"].to_numpy()[middle], chunksize=50)

    records = []
    for k in range(1, 6):
        mine = np.flatnonzero(contacts["fold"] == k)
        others = np.flatnonzero((contacts["fold"] != k) & known)
        limits = class_cutoffs(chance[others], truth[others])
        alarm = alarm_level(unfamiliar[others])
        numbers["ours"] = cnn_numbers(load_network(k, pick_device()), pictures, pick_device())
        past = np.flatnonzero(fold != k)  # only ships from the other folds count as past recordings
        maker = Fingerprint([part[past] for part in numbers.values()])
        prints = maker.make(list(numbers.values()))
        found, _ = Library(prints[past], passage[past]).search(prints[middle[mine]], k=10)
        for i, matches in zip(mine, found):
            likely = dict(zip(CLASSES, chance[i]))
            shortlist = [name for name, listed in zip(CLASSES, chance[i] >= limits) if listed]
            call, sure = decide(likely, shortlist, unfamiliar[i], alarm)
            wrong = float(risk(chance[[i]], unfamiliar[[i]])[0])
            kinds = table["label"].to_numpy()[past][matches]
            tones, beat = heard[i]
            records.append({
                "contact": contacts["contact"][i], "fold": k, "really": contacts["really"][i],
                "clip": table["path"][middle[i]], "matches": closest(table.iloc[past[matches]]),
                "decision": {"call": call, "confidence": sure, "action": next_step(wrong)},
                "evidence": {
                    "classifier": {spoken(name): int(round(100 * p)) for name, p in likely.items()},
                    "shortlist": [spoken(name) for name in shortlist] or "empty",
                    "familiarity": {"unfamiliar_score": int(round(100 * unfamiliar[i])), "alarm_level": int(round(100 * alarm))},
                    "tones": tones,
                    "propeller": beat,
                    "similar": {"kinds": {spoken(name): int(n) for name, n in pd.Series(kinds).value_counts().items()}, "out_of": 10},
                    "queue": {"risk_score": int(round(100 * wrong))},
                },
            })
        print(f"\rfold {k} of 5 done", end="", flush=True)
    EVIDENCE.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    calls = pd.DataFrame([{"call": r["decision"]["call"], "really": spoken(r["really"])} for r in records])
    print(f"\nSaved {len(records)} contacts to {EVIDENCE}\n")
    print(pd.crosstab(calls["call"], calls["really"]).to_string())
    print("\nOne example:\n" + json.dumps(records[0], indent=1))


if __name__ == "__main__":
    main()
