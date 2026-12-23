"""Quick checks that the pictures and the network behave."""
import numpy as np
import pytest

from acoustic_triage.features import RATE
from acoustic_triage.pictures import BANDS, FRAMES, HIGH_HZ, LOW_HZ, clip_picture

TIME = np.arange(5 * RATE) / RATE


def test_a_tone_lights_up_the_right_band():
    sound = np.random.default_rng(0).normal(size=len(TIME)) + np.sin(2 * np.pi * 440 * TIME)
    brightest = clip_picture(sound).mean(axis=1).argmax()
    centres = np.geomspace(LOW_HZ, HIGH_HZ, BANDS + 2)[1:-1]
    assert abs(centres[brightest] / 440 - 1) < 0.08


def test_picture_ignores_loudness_and_handles_short_clips():
    sound = np.random.default_rng(0).normal(size=len(TIME))
    assert np.allclose(clip_picture(sound), clip_picture(20 * sound), atol=0.02)
    assert clip_picture(sound[: 4 * RATE]).shape == (BANDS, FRAMES)


def test_stopping_check_never_shares_a_ship_with_training():
    pytest.importorskip("torch")
    import pandas as pd

    from acoustic_triage.cnn import held_back

    vessel = np.random.default_rng(0).integers(1, 80, size=600)
    label = np.array(["cargo", "tanker"])[vessel % 2]
    table = pd.DataFrame({"vessel": vessel, "label": label, "date": 20200101})
    learn, check = held_back(table, np.arange(600), "new vessel", seed=0)
    assert len(check) > 0
    assert not set(vessel[learn]) & set(vessel[check])


def test_network_can_learn_an_easy_pattern():
    torch = pytest.importorskip("torch")
    import pandas as pd

    from acoustic_triage.cnn import predict, train_cnn

    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, size=300)
    pictures = rng.normal(size=(300, 1, BANDS, FRAMES)).astype(np.float32)
    pictures[label == 1, :, 40:46] += 2  # tankers get a bright stripe
    table = pd.DataFrame(
        {"vessel": np.arange(1, 301), "label": np.array(["cargo", "tanker"])[label], "date": 20200101}
    )
    pictures = torch.from_numpy(pictures)
    model, _ = train_cnn(pictures, table, np.arange(200), "new vessel", epochs=6, device="cpu")
    guess = predict(model, pictures[200:], "cpu").argmax(1)
    assert (guess == label[200:]).mean() > 0.9
