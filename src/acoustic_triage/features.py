"""Turn a 5-second hydrophone clip into features a sonar operator would recognise.

Three groups:
- band_*  : overall shape of the sound, from low rumble to high hiss
- tone_*  : LOFAR, steady tones from engines and other machinery
- demon_* : DEMON, how fast the propeller noise pulses
"""
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt, welch

RATE = 32_000

# Third-octave band centres, 12.5 Hz to 10 kHz: each is about 26% higher than the last.
CENTRES = 1000 * 2.0 ** (np.arange(-19, 11) / 3)
TONE_BANDS = [(10, 50), (50, 100), (100, 200), (200, 400), (400, 1000)]
DEMON_BANDS = {"low": (500, 2_000), "high": (2_000, 8_000)}
PULSE_HZ = (1.0, 30.0)


def load_clip(path):
    sound, rate = sf.read(path)
    if rate != RATE:
        raise ValueError(f"{path}: expected {RATE} Hz, got {rate}")
    return sound - sound.mean()


def to_db(power):
    return 10 * np.log10(power + 1e-20)


def band_features(sound):
    """Level in each third-octave band, relative to the clip's own average.

    Relative levels ignore loudness, which depends on distance and on the
    recorder, not only on the ship.
    """
    freq, power = welch(sound, RATE, nperseg=RATE)  # 1 Hz steps
    edge = 2 ** (1 / 6)
    levels = np.array(
        [to_db(power[(freq >= c / edge) & (freq < c * edge)].mean()) for c in CENTRES]
    )
    relative = levels - levels.mean()
    return {f"band_{c:.0f}": v for c, v in zip(CENTRES, relative)}


def tone_spectrum(sound):
    """LOFAR: how far each 1 Hz step stands above the noise around it, in dB."""
    freq, power = welch(sound, RATE, nperseg=RATE, noverlap=RATE * 3 // 4)
    keep = freq <= 1_100
    level = to_db(power[keep])
    return freq[keep], level - median_filter(level, size=31)


def tone_features(sound, threshold=8.0):
    freq, excess = tone_spectrum(sound)
    out = {}
    for low, high in TONE_BANDS:
        band = excess[(freq >= low) & (freq < high)]
        out[f"tone_max_{low}_{high}"] = band.max()
        out[f"tone_count_{low}_{high}"] = int((band > threshold).sum())
    inside = (freq >= 10) & (freq < 1_000)
    out["tone_strongest_hz"] = freq[inside][excess[inside].argmax()]
    return out


def demon_spectrum(sound, band):
    """DEMON: the spectrum of how the loudness of one band rises and falls."""
    sos = butter(4, band, btype="bandpass", fs=RATE, output="sos")
    envelope = np.abs(hilbert(sosfiltfilt(sos, sound)))
    envelope = resample_poly(envelope, 1, 320)  # loudness only needs 100 samples a second
    envelope = envelope / envelope.mean() - 1
    envelope = envelope * np.hanning(len(envelope))
    power = np.abs(np.fft.rfft(envelope, n=1_000)) ** 2  # 0.1 Hz steps
    freq = np.fft.rfftfreq(1_000, d=1 / 100)
    keep = (freq >= PULSE_HZ[0]) & (freq <= PULSE_HZ[1])
    return freq[keep], to_db(power[keep]) - np.median(to_db(power[keep]))


def demon_features(sound):
    out = {}
    for name, band in DEMON_BANDS.items():
        freq, excess = demon_spectrum(sound, band)
        out[f"demon_{name}_hz"] = freq[excess.argmax()]
        out[f"demon_{name}_strength"] = excess.max()
    return out


def clip_features(path):
    sound = load_clip(path)
    return {**band_features(sound), **tone_features(sound), **demon_features(sound)}

