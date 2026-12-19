"""Evaluation metrics and event matching for toyreg."""
import numpy as np


def snr_db(estimate, reference):
    """Signal-to-noise ratio of ``estimate`` against ``reference`` in dB.

    SNR = 10 log10( mean(reference^2) / mean((estimate - reference)^2) ).

    Args:
        estimate: Noisy or denoised 1-D signal.
        reference: Clean reference signal with the same shape.

    Returns:
        SNR in dB (float).
    """
    estimate = np.asarray(estimate, dtype=float)
    reference = np.asarray(reference, dtype=float)
    signal_power = np.mean(reference ** 2)
    noise_power = np.mean((estimate - reference) ** 2)
    return float(10.0 * np.log10(signal_power / noise_power))


def snr_improvement_db(denoised, noisy, reference):
    """SNR gain of ``denoised`` over ``noisy`` in dB.

    SNR_imp = 10 log10( mean((noisy - reference)^2) /
                        mean((denoised - reference)^2) ).
    """
    noisy = np.asarray(noisy, dtype=float)
    denoised = np.asarray(denoised, dtype=float)
    reference = np.asarray(reference, dtype=float)
    noise_before = np.mean((noisy - reference) ** 2)
    noise_after = np.mean((denoised - reference) ** 2)
    return float(10.0 * np.log10(noise_before / noise_after))


def match_detections(detected_s, truth_s, tolerance_s=0.10):
    """One-to-one greedy matching of detected and true event times.

    Candidate pairs within ``tolerance_s`` are sorted by absolute time
    error, then detection index, then truth index, and accepted greedily.

    Args:
        detected_s: Detected event times in seconds.
        truth_s: Ground-truth event times in seconds.
        tolerance_s: Maximum allowed absolute time error in seconds.

    Returns:
        dict with ``pairs`` (list of (det_index, truth_index, error_s)),
        ``tp``, ``fp``, and ``fn``.
    """
    detected_s = np.asarray(detected_s, dtype=float)
    truth_s = np.asarray(truth_s, dtype=float)
    candidates = []
    for i, detected in enumerate(detected_s):
        for j, truth in enumerate(truth_s):
            error_s = abs(float(detected) - float(truth))
            if error_s <= tolerance_s:
                candidates.append((error_s, i, j))
    candidates.sort()
    used_detected = set()
    used_truth = set()
    pairs = []
    for error_s, i, j in candidates:
        if i in used_detected or j in used_truth:
            continue
        used_detected.add(i)
        used_truth.add(j)
        pairs.append((i, j, float(error_s)))
    tp = len(pairs)
    return {
        "pairs": pairs,
        "tp": int(tp),
        "fp": int(len(detected_s) - tp),
        "fn": int(len(truth_s) - tp),
    }


def detection_metrics(detected_s, truth_s, tolerance_s=0.10):
    """Precision, recall, and F1 for event detection.

    Args:
        detected_s: Detected event times in seconds.
        truth_s: Ground-truth event times in seconds.
        tolerance_s: Matching tolerance in seconds.

    Returns:
        dict with counts (``tp``, ``fp``, ``fn``, ``n_detected``,
        ``n_truth``), metrics (``precision``, ``recall``, ``f1``), and
        ``pairs`` returned by ``match_detections``.
    """
    match = match_detections(detected_s, truth_s, tolerance_s)
    tp, fp, fn = match["tp"], match["fp"], match["fn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    match.update({
        "n_detected": int(len(detected_s)),
        "n_truth": int(len(truth_s)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    })
    return match
