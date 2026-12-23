import numpy as np

from acoustic_triage.unknowns import Distance, Taught, alarm_level, squeeze, unsure

random = np.random.default_rng(0)
KNOWN = np.concatenate([random.normal(-4, 1, (200, 5)), random.normal(4, 1, (200, 5))])
LABELS = np.repeat(["a", "b"], 200)
STRANGE = random.normal(0, 1, (100, 5)) + [0, 0, 0, 0, 12]


def test_unsure_is_highest_when_every_class_is_equally_likely():
    scores = unsure(np.array([[0.5, 0.5], [0.99, 0.01]]))
    assert scores[0] > scores[1]


def test_distance_spots_something_far_from_every_class():
    scorer = Distance(KNOWN, LABELS)
    assert scorer.score(STRANGE).min() > np.median(scorer.score(KNOWN))


def test_taught_gives_other_vessels_a_higher_score():
    scorer = Taught(KNOWN, LABELS, STRANGE[:50])
    assert scorer.score(STRANGE[50:]).mean() > scorer.score(KNOWN).mean() + 0.3


def test_alarm_level_lets_through_the_agreed_share():
    scores = random.normal(size=10_000)
    assert abs((scores > alarm_level(scores, 0.1)).mean() - 0.1) < 0.01


def test_squeeze_never_asks_for_more_numbers_than_there_are():
    assert squeeze(KNOWN).transform(KNOWN).shape == (400, 5)
    