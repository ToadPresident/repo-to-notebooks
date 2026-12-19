"""Experiment configuration and historical tier metadata for toyreg.

Calibers
--------
``LIBRARY_DEFAULT_CONFIG``
    What a library user gets from the function signatures and defaults.
``RESEARCH_CONFIG``
    The configuration used for the frozen pipeline results and the
    recommended tier T2.
``EXPERIMENTAL_ABLATION_OVERRIDES``
    An explicitly opt-in experimental switch (translation-invariant
    cycle-spinning wavelet denoising), evaluated only in the Volume 01
    ablation and never enabled by default.

Tiers ``T0``/``T1``/``T2`` are defined by ``TIER_METADATA``; every tier
records exactly which module stages and parameters it uses so that tier
comparisons can be built from metadata diffs.
"""

FS_HZ = 1000.0
DURATION_S = 12.0
SEED = 20261219
TRAIN_END_S = 6.0
CHAIN_START_S = 7.0
CHAIN_END_S = 9.0
DETECTION_TOLERANCE_S = 0.10

LIBRARY_DEFAULT_CONFIG = {
    "denoise": {
        "method": "moving_average",
        "ma_window": 5,
        "savgol_window": 11,
        "savgol_polyorder": 2,
        "wavelet_level": 3,
        "wavelet_scale": 0.5,
        "experimental_cycle_spinning": False,
    },
    "detect": {
        "mode": "fixed",
        "fixed_threshold": 0.9,
        "mad_k": 1.5,
        "smooth_s": 0.05,
        "min_distance_s": 0.25,
    },
    "classify": {
        "feature_half_window_s": 0.10,
        "band_hz": [5.0, 80.0],
        "high_cutoff_hz": 30.0,
    },
}

RESEARCH_CONFIG = {
    "denoise": {
        "method": "savgol",
        "ma_window": 5,
        "savgol_window": 15,
        "savgol_polyorder": 3,
        "wavelet_level": 3,
        "wavelet_scale": 0.5,
        "experimental_cycle_spinning": False,
    },
    "detect": {
        "mode": "adaptive",
        "fixed_threshold": 0.9,
        "mad_k": 1.5,
        "smooth_s": 0.05,
        "min_distance_s": 0.25,
    },
    "classify": {
        "feature_half_window_s": 0.12,
        "band_hz": [5.0, 80.0],
        "high_cutoff_hz": 30.0,
    },
}

EXPERIMENTAL_ABLATION_OVERRIDES = {
    "denoise": {
        "method": "wavelet",
        "experimental_cycle_spinning": True,
    },
}

TIER_METADATA = {
    "T0": {
        "description": "raw signal, fixed threshold",
        "denoise": {"method": "none"},
        "detect": {
            "mode": "fixed",
            "fixed_threshold": 0.9,
            "smooth_s": 0.05,
            "min_distance_s": 0.25,
        },
    },
    "T1": {
        "description": "research Savitzky-Golay denoising, fixed threshold",
        "denoise": {
            "method": "savgol",
            "savgol_window": 15,
            "savgol_polyorder": 3,
        },
        "detect": {
            "mode": "fixed",
            "fixed_threshold": 0.9,
            "smooth_s": 0.05,
            "min_distance_s": 0.25,
        },
    },
    "T2": {
        "description": "research Savitzky-Golay denoising, adaptive threshold",
        "denoise": {
            "method": "savgol",
            "savgol_window": 15,
            "savgol_polyorder": 3,
        },
        "detect": {
            "mode": "adaptive",
            "mad_k": 1.5,
            "smooth_s": 0.05,
            "min_distance_s": 0.25,
        },
    },
}
