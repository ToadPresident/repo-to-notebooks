"""Event feature extraction and closed-form linear discriminant analysis."""
import numpy as np

from .evaluate import match_detections

FEATURE_NAMES = ("peak_amplitude", "dominant_frequency_hz",
                 "high_band_energy_ratio")


def extract_event_features(x, time_s, fs_hz=1000.0, half_window_s=0.10,
                           band_hz=(5.0, 80.0), high_cutoff_hz=30.0):
    """Extract three features from a fixed window around an event time.

    Features (in ``FEATURE_NAMES`` order):
      1. ``peak_amplitude``: max |x| in the window (a.u.).
      2. ``dominant_frequency_hz``: frequency of the largest Hann-windowed
         rFFT magnitude inside ``band_hz`` (Hz).
      3. ``high_band_energy_ratio``: share of in-band rFFT energy at or above
         ``high_cutoff_hz`` (dimensionless, in [0, 1]).

    Args:
        x: 1-D signal (typically denoised).
        time_s: Event time in seconds (window centre).
        fs_hz: Sampling rate in Hz.
        half_window_s: Half window length in seconds (library default: 0.10).
        band_hz: Lower and upper analysis band in Hz.
        high_cutoff_hz: Split frequency for the energy-ratio feature (Hz).

    Returns:
        List of three floats in ``FEATURE_NAMES`` order.
    """
    x = np.asarray(x, dtype=float)
    center = int(round(time_s * fs_hz))
    half = int(round(half_window_s * fs_hz))
    start = max(0, center - half)
    stop = min(len(x), center + half + 1)
    segment = x[start:stop]
    peak_amplitude = float(np.max(np.abs(segment)))
    taper = np.hanning(len(segment))
    spectrum = np.abs(np.fft.rfft(segment * taper))
    freqs = np.fft.rfftfreq(len(segment), d=1.0 / fs_hz)
    in_band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    band_freqs = freqs[in_band]
    band_mag = spectrum[in_band]
    dominant_frequency_hz = float(band_freqs[int(np.argmax(band_mag))])
    energy = band_mag ** 2
    high_energy = float(energy[band_freqs >= high_cutoff_hz].sum())
    total_energy = float(energy.sum())
    ratio = high_energy / total_energy if total_energy > 0.0 else 0.0
    return [peak_amplitude, dominant_frequency_hz, float(ratio)]


def fit_lda(features, labels):
    """Closed-form two-class linear discriminant analysis (Fisher LDA).

    Args:
        features: Array of shape (n_samples, n_features).
        labels: Binary array of shape (n_samples,) with values 0 and 1.

    Returns:
        Tuple ``(weights, intercept)``: class 1 is predicted when
        ``features @ weights + intercept > 0``.
    """
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    X0 = X[y == 0]
    X1 = X[y == 1]
    if len(X0) < 2 or len(X1) < 2:
        raise ValueError("each class needs at least two samples")
    mean0 = X0.mean(axis=0)
    mean1 = X1.mean(axis=0)
    centered0 = X0 - mean0
    centered1 = X1 - mean1
    pooled = (centered0.T @ centered0 + centered1.T @ centered1) / (
        len(X0) + len(X1) - 2)
    weights = np.linalg.solve(pooled, mean1 - mean0)
    intercept = float(-weights @ (mean1 + mean0) / 2.0)
    return weights, intercept


def predict_lda(features, weights, intercept):
    """Classify feature rows with a fitted LDA model.

    Args:
        features: Array of shape (n_samples, n_features).
        weights: Weight vector from ``fit_lda``.
        intercept: Intercept from ``fit_lda``.

    Returns:
        1-D integer array of predicted labels in {0, 1}.
    """
    X = np.asarray(features, dtype=float)
    scores = X @ np.asarray(weights, dtype=float) + float(intercept)
    return (scores > 0.0).astype(int)


def build_event_dataset(denoised, events, detected_s, tolerance_s=0.10,
                        fs_hz=1000.0, half_window_s=0.12,
                        band_hz=(5.0, 80.0), high_cutoff_hz=30.0):
    """Match detections to truth and extract features for matched events.

    The split is inherited from the event centre time stored in ``events``
    (``train`` if ``time_s < 6.0`` s, otherwise ``test``). Class ``A`` maps to
    label 0 and class ``B`` maps to label 1.

    Args:
        denoised: 1-D signal used for feature extraction.
        events: Ground-truth event list (dicts with ``time_s``, ``cls``,
            ``split``).
        detected_s: Detected event times in seconds.
        tolerance_s: Matching tolerance in seconds.
        fs_hz: Sampling rate in Hz.
        half_window_s: Feature window half-length in seconds.
        band_hz: Spectral analysis band in Hz.
        high_cutoff_hz: High-band cutoff in Hz.

    Returns:
        List of matched-event dicts with ``truth_index``, ``detected_index``,
        ``time_s`` (detected), ``cls``, ``split``, ``label``, ``features``,
        and ``error_s``.
    """
    match = match_detections(
        detected_s, [event["time_s"] for event in events], tolerance_s)
    dataset = []
    detected = np.asarray(detected_s, dtype=float)
    for det_index, truth_index, error_s in match["pairs"]:
        event = events[truth_index]
        features = extract_event_features(
            denoised, float(detected[det_index]), fs_hz=fs_hz,
            half_window_s=half_window_s, band_hz=band_hz,
            high_cutoff_hz=high_cutoff_hz)
        dataset.append({
            "truth_index": int(truth_index),
            "detected_index": int(det_index),
            "time_s": float(detected[det_index]),
            "cls": event["cls"],
            "split": event["split"],
            "label": 0 if event["cls"] == "A" else 1,
            "features": [float(value) for value in features],
            "error_s": float(error_s),
        })
    return dataset


def evaluate_classification(dataset):
    """Fit LDA on train events and evaluate on test events.

    Args:
        dataset: Output of ``build_event_dataset``.

    Returns:
        dict with ``weights``, ``intercept``, counts, accuracies, majority
        baseline, 2x2 ``confusion_matrix`` (rows=true, columns=predicted),
        predictions, and labels.
    """
    train = [row for row in dataset if row["split"] == "train"]
    test = [row for row in dataset if row["split"] == "test"]
    X_train = np.array([row["features"] for row in train], dtype=float)
    y_train = np.array([row["label"] for row in train], dtype=int)
    X_test = np.array([row["features"] for row in test], dtype=float)
    y_test = np.array([row["label"] for row in test], dtype=int)
    weights, intercept = fit_lda(X_train, y_train)
    train_pred = predict_lda(X_train, weights, intercept)
    test_pred = predict_lda(X_test, weights, intercept)
    confusion = np.zeros((2, 2), dtype=int)
    for true_label, pred_label in zip(y_test, test_pred):
        confusion[int(true_label), int(pred_label)] += 1
    if len(y_test) > 0:
        majority = float(max(np.mean(y_test == 0), np.mean(y_test == 1)))
    else:
        majority = 0.0
    return {
        "weights": [float(value) for value in weights],
        "intercept": float(intercept),
        "train_count": int(len(train)),
        "test_count": int(len(test)),
        "train_accuracy": (float(np.mean(train_pred == y_train))
                           if len(y_train) else 0.0),
        "test_accuracy": (float(np.mean(test_pred == y_test))
                          if len(y_test) else 0.0),
        "majority_baseline_test_accuracy": majority,
        "confusion_matrix": confusion.tolist(),
        "train_labels": [int(value) for value in y_train],
        "train_predictions": [int(value) for value in train_pred],
        "test_labels": [int(value) for value in y_test],
        "test_predictions": [int(value) for value in test_pred],
    }
