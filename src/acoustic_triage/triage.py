"""Decide which contacts a person should listen to first, and what to learn from them."""
import numpy as np


def by_contact(values, contacts):
    """Average the clips of each contact. Returns (contact names, one row per contact)."""
    names, where = np.unique(contacts, return_inverse=True)
    total = np.zeros((len(names), *values.shape[1:]))
    np.add.at(total, where, values)
    counts = np.bincount(where).reshape(-1, *[1] * (values.ndim - 1))
    return names, total / counts


def risk(chance, unfamiliar):
    """How likely the automatic answer is to be wrong.

    It's only right if the vessel is a kind the model knows AND it names the right one.
    """
    return 1 - (1 - unfamiliar) * chance.max(axis=1)


def right_after_review(order, auto_right, operator=0.9):
    """Share of right answers after a person reviews the first 0, 1, 2... contacts.

    `operator` is how often the person is right. Everything they don't reach keeps
    its automatic answer.
    """
    gain = operator - auto_right[order].astype(float)
    return (auto_right.sum() + np.concatenate([[0], np.cumsum(gain)])) / len(order)


def pick(way, chance, how_many, random):
    """Choose which unlabelled contacts to ask a person about next."""
    if way == "random":
        return random.choice(len(chance), how_many, replace=False)
    ordered = np.sort(chance, axis=1)
    if way == "least sure":
        doubt = 1 - ordered[:, -1]
    elif way == "torn between two":
        doubt = ordered[:, -2] - ordered[:, -1]  # closest to 0 when two kinds tie
    else:
        raise ValueError(f"unknown way {way!r}")
    return np.argsort(-doubt)[:how_many]
