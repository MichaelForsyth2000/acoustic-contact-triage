"""The gate that guards the current model, and the monitor that watches the incoming sound."""
import numpy as np

from acoustic_triage.drift import Watch
from acoustic_triage.gate import compare, gain_range

CLASSES = ["cargo", "tug"]


def beliefs(right, truth, seed=0):
    """Belief in two kinds, giving the right answer about this often."""
    correct = np.random.default_rng(seed).random(len(truth)) < right
    answer = np.where(correct, truth, 1 - truth)
    return np.where(np.arange(2) == answer[:, None], right, 1 - right)


def passed(new, now, truth, ships):
    return {name: ok for name, (ok, _) in compare(new, now, truth, ships, CLASSES).items()}


truth = np.arange(2_000) % 2
ships = np.repeat(np.arange(200), 10)


def test_a_better_model_gets_in_and_a_worse_one_does_not():
    good, poor = beliefs(0.8, truth, 1), beliefs(0.6, truth, 2)
    assert all(passed(good, poor, truth, ships).values())
    assert not passed(poor, good, truth, ships)["clearly more accurate"]


def test_the_same_model_is_not_an_improvement():
    same = beliefs(0.7, truth)
    assert not passed(same, same, truth, ships)["clearly more accurate"]


def test_a_gain_that_costs_one_kind_is_blocked():
    now = beliefs(0.7, truth)
    new = now.copy()
    new[truth == 0] = [0.9, 0.1]  # every cargo right
    tugs = np.flatnonzero(truth == 1)[:300]
    new[tugs] = [0.9, 0.1]  # but many tugs lost
    assert not passed(new, now, truth, ships)["no kind gets much worse"]


def test_the_range_allows_for_clips_of_one_ship_agreeing():
    now = np.tile([0.4, 0.6], (2_000, 1))
    new = now.copy()
    new[ships < 20] = [0.6, 0.4]  # the change is all in 20 ships
    truth_by_ship = (ships >= 20).astype(int)
    _, low, high = gain_range(new, now, truth_by_ship, ships)
    _, low_clips, high_clips = gain_range(new, now, truth_by_ship, np.arange(2_000))
    assert high - low > 2 * (high_clips - low_clips)


def test_the_monitor_ignores_ordinary_seasons_and_spots_a_change():
    random = np.random.default_rng(0)
    season = np.repeat(np.arange(8), 200)
    usual = random.normal(size=(1_600, 6)) + random.normal(scale=0.2, size=(8, 1))[season]
    watch = Watch(usual, season, batch=100)
    assert watch.difference(random.normal(size=(100, 6))) < watch.alarm
    changed = random.normal(size=(100, 6))
    changed[:, :3] += 2
    assert watch.difference(changed) > watch.alarm
    assert watch.gaps(changed)[:3].min() > watch.gaps(changed)[3:].max()
