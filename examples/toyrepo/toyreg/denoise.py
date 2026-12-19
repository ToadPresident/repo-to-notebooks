"""Denoising methods for toyreg: moving average, Savitzky-Golay, Haar wavelets."""
import numpy as np
from scipy.signal import savgol_filter


def moving_average(x, window=5):
    """Centered moving-average smoother with reflect padding.

    Args:
        x: 1-D input signal.
        window: Odd window length in samples (library default: 5).

    Returns:
        Smoothed signal with the same shape as ``x``.
    """
    x = np.asarray(x, dtype=float)
    if window < 1 or window % 2 != 1:
        raise ValueError("window must be a positive odd integer")
    if window == 1:
        return x.copy()
    pad = window // 2
    padded = np.pad(x, pad, mode="reflect")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")


def savgol_denoise(x, window=11, polyorder=2):
    """Savitzky-Golay smoothing with local least-squares polynomials.

    Args:
        x: 1-D input signal.
        window: Odd window length in samples (library default: 11).
        polyorder: Polynomial order, smaller than ``window``
            (library default: 2).

    Returns:
        Smoothed signal with the same shape as ``x``.
    """
    return savgol_filter(np.asarray(x, dtype=float), window_length=window,
                         polyorder=polyorder, mode="interp")


def _haar_forward(x, level):
    """Orthonormal Haar DWT; returns approximation and detail coefficient lists."""
    approx = np.asarray(x, dtype=float)
    details = []
    for _ in range(level):
        half = len(approx) // 2
        even = approx[: 2 * half : 2]
        odd = approx[1 : 2 * half : 2]
        approx = (even + odd) / np.sqrt(2.0)
        details.append((odd - even) / np.sqrt(2.0))
    return approx, details


def _haar_inverse(approx, details):
    """Inverse of ``_haar_forward``."""
    current = approx
    for detail in reversed(details):
        even = (current - detail) / np.sqrt(2.0)
        odd = (current + detail) / np.sqrt(2.0)
        out = np.empty(2 * len(current), dtype=float)
        out[0::2] = even
        out[1::2] = odd
        current = out
    return current


def _wavelet_soft_core(x, level, threshold_scale):
    """Single-shift Haar soft thresholding with a MAD noise-scale estimate."""
    n = len(x)
    multiple = 1 << level
    remainder = (-n) % multiple
    left = remainder // 2
    right = remainder - left
    padded = np.pad(np.asarray(x, dtype=float), (left, right), mode="reflect")
    approx, details = _haar_forward(padded, level)
    finest = details[0]
    sigma_hat = np.median(np.abs(finest)) / 0.6744897501960817
    threshold = threshold_scale * sigma_hat * np.sqrt(2.0 * np.log(len(padded)))
    shrunk = [np.sign(d) * np.maximum(np.abs(d) - threshold, 0.0) for d in details]
    reconstructed = _haar_inverse(approx, shrunk)
    return reconstructed[left : left + n]


def wavelet_soft_threshold(x, level=3, threshold_scale=0.5,
                           experimental_cycle_spinning=False):
    """Haar wavelet denoising with MAD-scaled soft thresholding.

    Detail coefficients are soft-thresholded with
    lambda = threshold_scale * sigma_hat * sqrt(2 ln N), where
    sigma_hat = median(|d_1|) / 0.6745 estimates the noise scale from the
    finest detail band.

    Args:
        x: 1-D input signal.
        level: Number of Haar decomposition levels (library default: 3).
        threshold_scale: Multiplier on the threshold (library default: 0.5).
        experimental_cycle_spinning: Opt-in experimental switch (default
            False). When True, average denoised outputs over eight circular
            shifts to approximate a translation-invariant transform.

    Returns:
        Denoised signal with the same shape as ``x``.
    """
    x = np.asarray(x, dtype=float)
    if not experimental_cycle_spinning:
        return _wavelet_soft_core(x, level, threshold_scale)
    shifts = 8
    acc = np.zeros_like(x)
    for shift in range(shifts):
        shifted = np.roll(x, shift)
        denoised = _wavelet_soft_core(shifted, level, threshold_scale)
        acc += np.roll(denoised, -shift)
    return acc / shifts
