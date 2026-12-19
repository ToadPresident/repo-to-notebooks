"""Deterministic synthetic signal generator for toyreg.

A signal is a sum of low-frequency baseline tones, seeded Gaussian sensor
noise, and sixteen transient burst events of two classes (A and B). Each
event has seeded jitter in carrier frequency, amplitude, and envelope width.
Events with centre time below ``TRAIN_END_S`` form the training split; the
remaining events form the test split. All randomness comes from ``seed``.
"""
import numpy as np

from .config import DURATION_S, FS_HZ, SEED, TRAIN_END_S

BASELINE_TONES = ((4.0, 0.35), (7.0, 0.25), (11.0, 0.20), (14.0, 0.15))
NOISE_SIGMA = 0.55
EVENT_TIMES = (
    (0.55, "A"), (1.10, "B"), (1.85, "A"), (2.50, "B"),
    (3.20, "A"), (3.95, "B"), (4.70, "A"), (5.40, "B"),
    (6.25, "B"), (6.80, "A"), (7.35, "B"), (8.25, "A"),
    (9.55, "B"), (10.10, "A"), (10.85, "B"), (11.45, "A"),
)
CLASS_PARAMETERS = {
    "A": {
        "freq_hz": 34.0, "env_sigma_s": 0.038, "amplitude": 1.45,
        "freq_jitter": 0.12, "amp_jitter": 0.06, "sigma_jitter": 0.10,
    },
    "B": {
        "freq_hz": 25.0, "env_sigma_s": 0.085, "amplitude": 1.20,
        "freq_jitter": 0.12, "amp_jitter": 0.06, "sigma_jitter": 0.10,
    },
}


def generate_signal(seed=SEED, fs_hz=FS_HZ, duration_s=DURATION_S):
    """Generate clean and noisy signals plus the ground-truth event table.

    Args:
        seed: RNG seed controlling jitter, noise, and all randomness.
        fs_hz: Sampling rate in Hz.
        duration_s: Signal duration in seconds.

    Returns:
        dict with ``t``, ``clean``, ``noisy`` (1-D arrays of length N), and
        ``events`` (list of dicts with ``time_s``, ``cls``, ``split``,
        ``freq_hz``, ``env_sigma_s``, ``amplitude``).
    """
    n = int(round(fs_hz * duration_s))
    t = np.arange(n, dtype=float) / fs_hz
    rng = np.random.default_rng(seed)
    clean = np.zeros(n, dtype=float)
    for freq_hz, amp in BASELINE_TONES:
        clean += amp * np.sin(2.0 * np.pi * freq_hz * t)
    events = []
    for time_s, cls in EVENT_TIMES:
        params = CLASS_PARAMETERS[cls]
        freq_hz = params["freq_hz"] * (
            1.0 + rng.uniform(-params["freq_jitter"], params["freq_jitter"]))
        amp = params["amplitude"] * (
            1.0 + rng.uniform(-params["amp_jitter"], params["amp_jitter"]))
        env_sigma_s = params["env_sigma_s"] * (
            1.0 + rng.uniform(-params["sigma_jitter"], params["sigma_jitter"]))
        envelope = np.exp(-0.5 * ((t - time_s) / env_sigma_s) ** 2)
        clean += amp * envelope * np.sin(2.0 * np.pi * freq_hz * (t - time_s))
        events.append({
            "time_s": float(time_s),
            "cls": cls,
            "split": "train" if time_s < TRAIN_END_S else "test",
            "freq_hz": float(freq_hz),
            "env_sigma_s": float(env_sigma_s),
            "amplitude": float(amp),
        })
    noisy = clean + rng.normal(0.0, NOISE_SIGMA, size=n)
    return {"t": t, "clean": clean, "noisy": noisy, "events": events}
