"""A split that leaks would ruin the headline result, so check each promise."""
import numpy as np
import pandas as pd
import pytest

from acoustic_triage.splits import SPLITS, make_folds


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    vessel = rng.integers(1, 60, size=1_000)
    label = np.array(["cargo", "tanker", "tug"])[vessel % 3]
    background = rng.random(1_000) < 0.2
    return pd.DataFrame(
        {
            "vessel": np.where(background, 0, vessel),
            "label": np.where(background, "background", label),
            "date": rng.integers(20200101, 20200111, size=1_000),
        }
    )


@pytest.mark.parametrize("split", SPLITS)
def test_every_clip_is_tested_once(table, split):
    tested = np.concatenate([test for _, test in make_folds(table, split)])
    assert sorted(tested) == list(range(len(table)))


def shared(table, folds, columns):
    """How many groups appear in both training and test, summed over folds."""
    keys = table[columns].astype(str).agg("_".join, axis=1).to_numpy()
    return sum(len(set(keys[train]) & set(keys[test])) for train, test in folds)


def test_new_vessel_never_shares_a_vessel(table):
    folds = make_folds(table, "new vessel")
    ships = [(tr[table["vessel"].to_numpy()[tr] != 0], te) for tr, te in folds]
    assert shared(table, ships, ["vessel"]) == 0
    assert shared(table, folds, ["vessel", "date"]) == 0  # background days too


def test_new_passage_shares_vessels_but_not_passages(table):
    folds = make_folds(table, "new passage")
    assert shared(table, folds, ["vessel", "date"]) == 0
    assert shared(table, folds, ["vessel"]) > 0
