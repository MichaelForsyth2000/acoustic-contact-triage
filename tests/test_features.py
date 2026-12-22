"""Check the features on made-up sounds where the right answer is known."""
import numpy as np

from acoustic_triage.features import RATE, band_features, demon_features, tone_features

TIME = np.arange(5 * RATE) / RATE


def noise(seed=0):
    return 0.1 * np.random.default_rng(seed).normal(size=len(TIME))


def test_finds_a_hidden_tone():
    sound = noise() + 0.01 * np.sin(2 * np.pi * 137 * TIME)
    assert tone_features(sound)["tone_strongest_hz"] == 137


def test_noise_alone_has_no_tones():
    found = tone_features(noise())
    assert sum(v for k, v in found.items() if "count" in k) == 0


def test_finds_the_propeller_beat():
    sound = noise() * (1 + 0.2 * np.cos(2 * np.pi * 7.3 * TIME))
    found = demon_features(sound)
    assert abs(found["demon_high_hz"] - 7.3) < 0.2
    assert found["demon_high_strength"] > 20
    assert demon_features(noise())["demon_high_strength"] < 15


def test_loudness_does_not_change_the_shape():
    quiet, loud = band_features(noise()), band_features(10 * noise())
    assert np.allclose(list(quiet.values()), list(loud.values()))
