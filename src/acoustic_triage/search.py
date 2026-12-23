"""Find past recordings that sound like this one.

Every clip gets a fingerprint: a list of numbers, scaled so that similar sounds
point the same way. Searching means finding the fingerprints that point closest to
the new one. This is the same idea a RAG system uses to look up documents.
"""
import numpy as np
import pandas as pd
import torch

from acoustic_triage.baselines import feature_columns
from acoustic_triage.cnn import SmallCNN
from acoustic_triage.data import CLASSES, EMBEDDINGS, FEATURES, PICTURES, UNKNOWN, UNKNOWNS
from acoustic_triage.splits import make_folds, split_groups
from acoustic_triage.unknowns import squeeze


def load_everything():
    """All clips, known and unknown kinds: the table, their pictures and their descriptions."""
    tables = [pd.read_csv(path, low_memory=False) for path in [FEATURES, UNKNOWNS / "features.csv"]]
    table = pd.concat(tables, ignore_index=True)
    table["ship"] = split_groups(table, "new vessel").astype(str)
    table["passage"] = split_groups(table, "new passage").astype(str)
    pictures = np.concatenate([np.load(PICTURES), np.load(UNKNOWNS / "pictures.npy")])
    cnn14 = np.concatenate([np.load(EMBEDDINGS), np.load(UNKNOWNS / "embeddings.npy")])
    numbers = {"sonar": table[feature_columns(table)].to_numpy(), "cnn14": np.log1p(cnn14)}
    return table, torch.from_numpy(pictures.astype(np.float32) / 10)[:, None], numbers


def unheard_folds(table):
    """Five sets of rows. Set k holds ships that our network number k never heard."""
    known = np.flatnonzero(table["label"].isin(CLASSES))
    new = np.flatnonzero(table["label"].isin(UNKNOWN))  # no network has heard any of these
    pairs = zip(make_folds(table.iloc[known], "new vessel"), make_folds(table.iloc[new], "new vessel"))
    return [np.concatenate([known[a], new[b]]) for (_, a), (_, b) in pairs]


def load_network(k, device):
    network = SmallCNN().to(device)
    network.load_state_dict(torch.load(f"models/cnn_fold{k}.pt", map_location="cpu", weights_only=True))
    return network


def cnn_numbers(network, pictures, device, batch=512):
    """The 640 numbers our own network uses to describe each picture."""
    network.eval()
    with torch.no_grad():
        parts = [network.embed(pictures[i : i + batch].to(device)).cpu() for i in range(0, len(pictures), batch)]
    return torch.cat(parts).numpy()


def unit(rows):
    """Scale every row to length 1, so only its direction matters."""
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12)


class Fingerprint:
    """Turns one or more descriptions of a clip into a single fingerprint."""

    def __init__(self, library, size=100):
        self.steps = [squeeze(part, size) for part in library]

    def make(self, clips):
        parts = [unit(step.transform(part)) for step, part in zip(self.steps, clips)]
        return unit(np.concatenate(parts, axis=1)).astype(np.float32)


class Library:
    """Past clips to search. Clips from one passage of a ship count as one result."""

    def __init__(self, fingerprints, passages):
        self.order = np.argsort(passages, kind="stable")
        self.fingerprints = fingerprints[self.order]
        self.names, self.starts = np.unique(np.asarray(passages)[self.order], return_index=True)

    def search(self, queries, k=10, skip=None):
        """The best clip from each of the k closest passages: (rows, how similar).

        `skip` names one passage per query to leave out, such as the query's own.
        """
        rows, scores = [], []
        ends = np.append(self.starts[1:], len(self.order))
        for i in range(0, len(queries), 500):
            similar = queries[i : i + 500] @ self.fingerprints.T
            best = np.maximum.reduceat(similar, self.starts, axis=1)
            if skip is not None:
                where = np.searchsorted(self.names, skip[i : i + 500]).clip(max=len(self.names) - 1)
                same = self.names[where] == skip[i : i + 500]
                best[np.flatnonzero(same), where[same]] = -np.inf
            top = np.argsort(-best, axis=1)[:, :k]
            for query, passages in zip(similar, top):
                clips = [self.starts[p] + query[self.starts[p] : ends[p]].argmax() for p in passages]
                rows.append(self.order[clips])
            scores.append(np.take_along_axis(best, top, axis=1))
        return np.array(rows), np.concatenate(scores)
    