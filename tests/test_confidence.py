import numpy as np

from acoustic_triage.confidence import class_cutoffs, cutoff, fit_softness, halves, soften


def made_up(n, seed=0):
    """Clips whose probabilities are exactly right by construction."""
    random = np.random.default_rng(seed)
    chance = random.dirichlet(np.ones(3), n)
    truth = np.array([random.choice(3, p=row) for row in chance])
    return chance, truth


def test_overconfidence_is_found_and_fixed():
    chance, truth = made_up(5_000)
    overconfident = soften(chance, 0.5)
    assert abs(fit_softness(overconfident, truth) - 2) < 0.2


def test_short_lists_hold_the_right_class_as_often_as_promised():
    limits = class_cutoffs(*made_up(5_000, seed=1), miss=0.1)
    chance, truth = made_up(5_000, seed=2)
    listed = chance >= limits
    for k in range(3):
        assert abs(listed[truth == k, k].mean() - 0.9) < 0.03


def test_too_few_examples_means_never_ruling_a_class_out():
    assert cutoff(np.array([0.9, 0.8, 0.7]), miss=0.1) == 0


def test_no_ship_is_in_both_halves():
    ships = np.repeat(np.arange(40), 5)
    a, b = halves(np.repeat([0, 1], 100), ships)
    assert not set(ships[a]) & set(ships[b])