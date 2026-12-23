import numpy as np
import torch

from acoustic_triage.pretrained import CNN14, SIZE, same_loudness


def test_one_row_of_numbers_per_clip():
    with torch.no_grad():
        out = CNN14().eval()(torch.randn(2, 32_000))
    assert out.shape == (2, SIZE)


def test_loudness_is_removed():
    sound = torch.randn(1, 32_000)
    np.testing.assert_allclose(same_loudness(sound), same_loudness(sound * 50), rtol=1e-4)


def test_silence_does_not_break_it():
    assert torch.isfinite(same_loudness(torch.zeros(1, 32_000))).all()
    