"""Event detection for toyreg: RMS envelope and threshold peak picking."""
import numpy as np
from scipy.signal import find_peaks


def rms_envelope(x, fs_hz=1000.0, smooth_s=0.05):
    """Short-time root-mean-square envelope with a centered moving window.

    Args:
        x: 1-D input signal.
        fs_hz: Sampling rate in Hz.
        smooth_s: Window length in seconds (library default: 0.05).

    Returns:
        Non-negative envelope with the same shape as ``x``.
    """
    x = np.asarray(x, dtype=float)
    width = max(1, int(round(fs_hz * smooth_s)))
    left = (width - 1) // 2
    padded = np.pad(x ** 2, (left, width - 1 - left), mode="reflect")
    power = np.convolve(padded, np.ones(width, dtype=float) / width, mode="valid")
    return np.sqrt(np.maximum(power, 0.0))


def _peaks_above(env, threshold, fs_hz, min_distance_s):
    """Return times of local maxima above a threshold with a separation rule."""
    distance = max(1, int(round(fs_hz * min_distance_s)))
    indices, _ = find_peaks(env, height=threshold, distance=distance)
    return indices.astype(float) / fs_hz


def fixed_threshold_detect(x, fs_hz=1000.0, threshold=0.9, smooth_s=0.05,
                           min_distance_s=0.25):
    """Peak detection with a constant envelope threshold.

    Args:
        x: 1-D input signal.
        fs_hz: Sampling rate in Hz.
        threshold: Absolute envelope threshold (library default: 0.9).
        smooth_s: Envelope smoothing window in seconds.
        min_distance_s: Minimum peak separation in seconds.

    Returns:
        1-D array of detected event times in seconds.
    """
    env = rms_envelope(x, fs_hz=fs_hz, smooth_s=smooth_s)
    return _peaks_above(env, threshold, fs_hz, min_distance_s)


def adaptive_threshold_detect(x, fs_hz=1000.0, mad_k=1.5, smooth_s=0.05,
                              min_distance_s=0.25):
    """Peak detection with a data-driven envelope threshold.

    The threshold is the envelope mean plus ``mad_k`` standard deviations,
    computed over the full record.

    Args:
        x: 1-D input signal.
        fs_hz: Sampling rate in Hz.
        mad_k: Threshold multiplier (library default: 1.5).
        smooth_s: Envelope smoothing window in seconds.
        min_distance_s: Minimum peak separation in seconds.

    Returns:
        Tuple ``(times_s, threshold)`` with detected event times in seconds
        and the scalar envelope threshold that was applied.
    """
    env = rms_envelope(x, fs_hz=fs_hz, smooth_s=smooth_s)
    median = float(np.median(env))
    mad = float(np.median(np.abs(env - median)))
    threshold = median + mad_k * 1.4826 * mad
    times = _peaks_above(env, threshold, fs_hz, min_distance_s)
    return times, float(threshold)
