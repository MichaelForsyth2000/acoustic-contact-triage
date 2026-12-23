import numpy as np
import pytest

from acoustic_triage.triage import by_contact, pick, right_after_review, risk


def test_clips_of_one_contact_are_averaged():
    names, values = by_contact(np.array([[1.0, 0], [0, 1], [4, 4]]), np.array(["b", "b", "a"]))
    assert list(names) == ["a", "b"]
    np.testing.assert_allclose(values, [[4, 4], [0.5, 0.5]])


def test_risk_is_high_when_unsure_or_unfamiliar():
    sure, unsure = np.array([[0.95, 0.05]]), np.array([[0.5, 0.5]])
    assert risk(unsure, np.zeros(1)) > risk(sure, np.zeros(1))
    assert risk(sure, np.array([0.8])) > risk(sure, np.zeros(1))


def test_checking_the_mistakes_first_pays_off_soonest():
    right = np.array([True, True, False, False])
    best = right_after_review(np.array([2, 3, 0, 1]), right, operator=1)
    worst = right_after_review(np.array([0, 1, 2, 3]), right, operator=1)
    assert best[2] == 1 and worst[2] == 0.5
    assert best[-1] == worst[-1] == 1


def test_pick_asks_about_the_clips_in_doubt():
    chance = np.array([[0.9, 0.1, 0], [0.4, 0.3, 0.3], [0.5, 0.49, 0.01]])
    assert pick("least sure", chance, 1, None)[0] == 1
    assert pick("torn between two", chance, 1, None)[0] == 2
    with pytest.raises(ValueError):
        pick("guess", chance, 1, None)
        