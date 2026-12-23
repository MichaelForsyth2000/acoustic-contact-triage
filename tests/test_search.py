import numpy as np

from acoustic_triage.search import Fingerprint, Library, unit

random = np.random.default_rng(0)
CLIPS = random.normal(size=(60, 8))
PASSAGES = np.repeat([f"ship_{i}" for i in range(20)], 3)


def test_a_clip_finds_itself_first():
    prints = unit(CLIPS)
    rows, scores = Library(prints, PASSAGES).search(prints, k=5)
    assert (rows[:, 0] == np.arange(60)).all()
    np.testing.assert_allclose(scores[:, 0], 1, rtol=1e-5)


def test_each_passage_appears_once():
    rows, _ = Library(unit(CLIPS), PASSAGES).search(unit(CLIPS), k=10)
    assert all(len(set(PASSAGES[row])) == 10 for row in rows)


def test_skip_leaves_out_its_own_passage():
    rows, _ = Library(unit(CLIPS), PASSAGES).search(unit(CLIPS), k=10, skip=PASSAGES)
    assert not any(own in PASSAGES[row] for own, row in zip(PASSAGES, rows))


def test_fingerprints_ignore_the_units_of_the_measurements():
    small = Fingerprint([CLIPS]).make([CLIPS])
    large = Fingerprint([CLIPS * 1000]).make([CLIPS * 1000])
    np.testing.assert_allclose(small, large, atol=1e-3)
    