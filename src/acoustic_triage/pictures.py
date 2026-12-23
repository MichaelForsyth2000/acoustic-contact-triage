"""Turn a clip into a picture: frequency up the side, time along the bottom.

Bands are evenly spaced in pitch (a tenth of an octave each), so the low
frequencies where ships hum get as much room as the high ones.
"""
import numpy as np
from scipy.sparse import csr_array
from scipy.signal import stft

from acoustic_triage.features import RATE

WINDOW = 8_192  # 0.26 s, which separates tones about 4 Hz apart
HOP = 2_048
LOW_HZ, HIGH_HZ = 20.0, 12_500.0
BANDS = 92
FRAMES = 75


def band_filters():
    """One triangle per band. Each row says how much every frequency counts."""
    freq = np.fft.rfftfreq(WINDOW, 1 / RATE)
    step = freq[1]
    edges = np.geomspace(LOW_HZ, HIGH_HZ, BANDS + 2)
    filters = np.zeros((BANDS, len(freq)))
    for i in range(BANDS):
        low, centre, high = edges[i : i + 3]
        low, high = min(low, centre - step), max(high, centre + step)  # never empty
        rising, falling = (freq - low) / (centre - low), (high - freq) / (high - centre)
        filters[i] = np.clip(np.minimum(rising, falling), 0, None)
        filters[i] /= filters[i].sum()
    return csr_array(filters)  # mostly zeros, so skip them


FILTERS = band_filters()


def clip_picture(sound):
    """Levels in dB, relative to the clip's own average so loudness gives nothing away."""
    _, _, spectrum = stft(
        sound, RATE, nperseg=WINDOW, noverlap=WINDOW - HOP, boundary=None, padded=False
    )
    level = 10 * np.log10(FILTERS @ np.abs(spectrum) ** 2 + 1e-20)
    if level.shape[1] < FRAMES:  # a few clips are 4 s long, so repeat them to fill the frame
        level = np.tile(level, 2)
    level = level[:, :FRAMES]
    return (level - level.mean()).astype(np.float16)
