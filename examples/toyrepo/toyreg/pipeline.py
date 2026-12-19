"""Tiered end-to-end pipeline for toyreg (historical tiers T0, T1, T2)."""
import hashlib
import numpy as np

from .classify import build_event_dataset, evaluate_classification
from .config import (
    DETECTION_TOLERANCE_S,
    FS_HZ,
    TIER_METADATA,
)
from .denoise import moving_average, savgol_denoise, wavelet_soft_threshold
from .detect import adaptive_threshold_detect, fixed_threshold_detect
from .evaluate import detection_metrics


def denoise_with_config(x, config, fs_hz=FS_HZ):
    """Apply the denoiser selected by a config dict.

    Args:
        x: 1-D input signal.
        config: Denoise config dict (``method`` plus method parameters).
        fs_hz: Sampling rate in Hz (unused; kept for API symmetry).

    Returns:
        Denoised 1-D array.
    """
    method = config.get("method", "none")
    if method == "none":
        return np.asarray(x, dtype=float).copy()
    if method == "moving_average":
        return moving_average(x, window=int(config.get("ma_window", 5)))
    if method == "savgol":
        return savgol_denoise(
            x, window=int(config.get("savgol_window", 11)),
            polyorder=int(config.get("savgol_polyorder", 2)))
    if method == "wavelet":
        return wavelet_soft_threshold(
            x, level=int(config.get("wavelet_level", 3)),
            threshold_scale=float(config.get("wavelet_scale", 0.5)),
            experimental_cycle_spinning=bool(
                config.get("experimental_cycle_spinning", False)))
    raise ValueError("unknown denoise method: %r" % (method,))


def detect_with_config(x, config, fs_hz=FS_HZ):
    """Apply the detector selected by a config dict.

    Args:
        x: 1-D input signal.
        config: Detect config dict (``mode`` plus mode parameters).
        fs_hz: Sampling rate in Hz.

    Returns:
        Tuple ``(times_s, threshold)``.
    """
    mode = config["mode"]
    if mode == "fixed":
        threshold = float(config["fixed_threshold"])
        times = fixed_threshold_detect(
            x, fs_hz=fs_hz, threshold=threshold,
            smooth_s=float(config.get("smooth_s", 0.05)),
            min_distance_s=float(config.get("min_distance_s", 0.25)))
        return times, threshold
    if mode == "adaptive":
        return adaptive_threshold_detect(
            x, fs_hz=fs_hz, mad_k=float(config["mad_k"]),
            smooth_s=float(config.get("smooth_s", 0.05)),
            min_distance_s=float(config.get("min_distance_s", 0.25)))
    raise ValueError("unknown detect mode: %r" % (mode,))


def array_sha256(values):
    """SHA-256 of a float64 array's little-endian canonical bytes."""
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def run_tier(signal, tier, fs_hz=FS_HZ, tolerance_s=DETECTION_TOLERANCE_S):
    """Run one historical tier (T0/T1/T2) on a generated signal dict.

    Args:
        signal: Output of ``signals.generate_signal``.
        tier: Tier name in ``TIER_METADATA``.
        fs_hz: Sampling rate in Hz.
        tolerance_s: Detection matching tolerance in seconds.

    Returns:
        dict with ``tier``, ``denoised``, ``detected_s``, ``threshold``,
        ``denoised_sha256``, and ``detection`` metrics.
    """
    meta = TIER_METADATA[tier]
    denoised = denoise_with_config(signal["noisy"], meta["denoise"], fs_hz=fs_hz)
    detected_s, threshold = detect_with_config(denoised, meta["detect"], fs_hz=fs_hz)
    truth_s = [event["time_s"] for event in signal["events"]]
    metrics = detection_metrics(detected_s, truth_s, tolerance_s=tolerance_s)
    return {
        "tier": tier,
        "denoised": denoised,
        "detected_s": detected_s,
        "threshold": threshold,
        "denoised_sha256": array_sha256(denoised),
        "detection": metrics,
    }


def run_tier_classification(signal_denoised, signal_events, detected_s,
                            classify_config, tolerance_s=DETECTION_TOLERANCE_S,
                            fs_hz=FS_HZ):
    """Conditional classification evaluation on one tier's matched detections.

    The classification result is conditional on the tier's detection output
    and on one-to-one matching to ground truth within ``tolerance_s``.

    Args:
        signal_denoised: 1-D denoised signal for the same tier.
        signal_events: Ground-truth event list.
        detected_s: Detected event times in seconds.
        classify_config: Classify config dict.
        tolerance_s: Matching tolerance in seconds.
        fs_hz: Sampling rate in Hz.

    Returns:
        dict returned by ``evaluate_classification`` plus ``dataset``.
    """
    dataset = build_event_dataset(
        signal_denoised, signal_events, detected_s,
        tolerance_s=tolerance_s, fs_hz=fs_hz,
        half_window_s=float(classify_config["feature_half_window_s"]),
        band_hz=tuple(classify_config["band_hz"]),
        high_cutoff_hz=float(classify_config["high_cutoff_hz"]))
    result = evaluate_classification(dataset)
    result["dataset"] = dataset
    return result


def diff_metadata(old, new, prefix=""):
    """Recursively diff two metadata dicts into a sorted change list.

    Args:
        old: Baseline metadata dict.
        new: Variant metadata dict.
        prefix: Internal dotted-path prefix.

    Returns:
        List of dicts ``{"path": ..., "from": ..., "to": ...}``.
    """
    changes = []
    for key in sorted(set(old) | set(new)):
        old_value = old.get(key)
        new_value = new.get(key)
        path = prefix + key
        if isinstance(old_value, dict) and isinstance(new_value, dict):
            changes.extend(diff_metadata(old_value, new_value, path + "."))
        elif old_value != new_value:
            changes.append({"path": path, "from": old_value, "to": new_value})
    return changes


def tier_metadata_diff():
    """Return metadata diffs T0->T1, T1->T2, and T0->T2."""
    tiers = ("T0", "T1", "T2")
    out = {}
    for a, b in (("T0", "T1"), ("T1", "T2"), ("T0", "T2")):
        out[a + "_to_" + b] = diff_metadata(TIER_METADATA[a], TIER_METADATA[b])
    return out
