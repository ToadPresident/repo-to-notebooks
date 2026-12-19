#!/usr/bin/env python3
"""Generate the frozen data, frozen results, and hash manifest for toyreg.

Run from anywhere with the project Python:

    python examples/toyrepo/experiments/run_frozen.py

Outputs (all under ``examples/toyrepo/experiments/``):
    frozen_signal.npz      deterministic npz with ``noisy`` and ``clean``
    frozen_results.json    recomputed metrics, tiers, chain replay, metadata
    frozen_manifest.json   SHA-256 manifest for frozen inputs and toyreg sources
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npformat

HERE = Path(__file__).resolve().parent
TOYREPO = HERE.parent
EXAMPLES = TOYREPO.parent
sys.path.insert(0, str(TOYREPO))

from toyreg import classify, config, denoise, detect, evaluate, pipeline, signals  # noqa: E402


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_deterministic_npz(path: Path, arrays: dict) -> None:
    """Write an npz with fixed zip timestamps so its bytes are deterministic."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            npformat.write_array(buf, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, buf.getvalue())


def metrics_payload(metrics: dict) -> dict:
    out = {key: value for key, value in metrics.items() if key != "pairs"}
    out["pairs"] = [[int(i), int(j), float(err)] for i, j, err in metrics["pairs"]]
    return out


def main() -> int:
    sig = signals.generate_signal()
    fs_hz = config.FS_HZ
    noisy = sig["noisy"]
    clean = sig["clean"]
    events = sig["events"]
    assert len(events) == 16, len(events)
    assert sum(e["split"] == "train" for e in events) == 8
    assert sum(e["split"] == "test" for e in events) == 8

    npz_path = HERE / "frozen_signal.npz"
    write_deterministic_npz(npz_path, {"noisy": noisy, "clean": clean})
    npz_sha = sha256_file(npz_path)
    with np.load(npz_path, allow_pickle=False) as loaded:
        assert np.array_equal(loaded["noisy"], noisy)
        assert np.array_equal(loaded["clean"], clean)

    # --- Library vs research vs experimental calibers ------------------
    experimental_config = copy.deepcopy(config.RESEARCH_CONFIG)
    for section, overrides in config.EXPERIMENTAL_ABLATION_OVERRIDES.items():
        experimental_config[section].update(overrides)

    # --- Denoising results (full 12 s record) ---------------------------
    snr_noisy_full = evaluate.snr_db(noisy, clean)
    denoise_rows = [
        ("moving_average_default", "moving_average (library default, W=5)",
         "library_default", {"window": 5}, {"method": "moving_average", "ma_window": 5}),
        ("savgol_default", "Savitzky-Golay (library default, W=11, p=2)",
         "library_default", {"window": 11, "polyorder": 2},
         {"method": "savgol", "savgol_window": 11, "savgol_polyorder": 2}),
        ("savgol_research", "Savitzky-Golay (research config, W=15, p=3)",
         "research", {"window": 15, "polyorder": 3},
         {"method": "savgol", "savgol_window": 15, "savgol_polyorder": 3}),
        ("wavelet_soft_research", "Wavelet soft threshold (research config, L=3, c=0.5)",
         "research", {"level": 3, "threshold_scale": 0.5},
         {"method": "wavelet", "wavelet_level": 3, "wavelet_scale": 0.5,
          "experimental_cycle_spinning": False}),
        ("wavelet_soft_cycle_spinning_experimental",
         "Wavelet soft threshold + cycle spinning (opt-in experimental, L=3, c=0.5)",
         "experimental_opt_in",
         {"level": 3, "threshold_scale": 0.5, "experimental_cycle_spinning": True},
         experimental_config["denoise"]),
    ]
    denoise_full = {}
    for key, label, caliber, params, cfg in denoise_rows:
        den = pipeline.denoise_with_config(noisy, cfg)
        denoise_full[key] = {
            "label": label,
            "caliber": caliber,
            "params": params,
            "snr_denoised_db": evaluate.snr_db(den, clean),
            "snr_improvement_db": evaluate.snr_improvement_db(den, noisy, clean),
            "denoised_sha256": pipeline.array_sha256(den),
        }

    # --- Historical tiers T0/T1/T2 --------------------------------------
    tier_runs = {tier: pipeline.run_tier(sig, tier) for tier in ("T0", "T1", "T2")}
    tiers = {}
    for tier, run in tier_runs.items():
        tiers[tier] = {
            "metadata": config.TIER_METADATA[tier],
            "threshold": float(run["threshold"]),
            "denoised_sha256": run["denoised_sha256"],
            "detected_s": [float(v) for v in run["detected_s"]],
            "detection": metrics_payload(run["detection"]),
        }
    assert tiers["T1"]["denoised_sha256"] == tiers["T2"]["denoised_sha256"]
    assert tiers["T0"]["denoised_sha256"] != tiers["T1"]["denoised_sha256"]

    # --- Controlled 2x2 detection ablation ------------------------------
    raw_adaptive = pipeline.detect_with_config(noisy, config.RESEARCH_CONFIG["detect"])
    truth_all = [e["time_s"] for e in events]
    raw_adaptive_metrics = evaluate.detection_metrics(
        raw_adaptive[0], truth_all, config.DETECTION_TOLERANCE_S)
    ablation_2x2 = {
        "raw_fixed": {
            "label": "raw signal + fixed threshold (tier T0)",
            "frozen_tier": "T0",
            "detected_s": tiers["T0"]["detected_s"],
            "detection": tiers["T0"]["detection"],
        },
        "raw_adaptive": {
            "label": "raw signal + adaptive threshold (controlled variant, not a frozen tier)",
            "frozen_tier": None,
            "threshold": float(raw_adaptive[1]),
            "detected_s": [float(v) for v in raw_adaptive[0]],
            "detection": metrics_payload(raw_adaptive_metrics),
        },
        "denoised_fixed": {
            "label": "research SavGol + fixed threshold (tier T1)",
            "frozen_tier": "T1",
            "detected_s": tiers["T1"]["detected_s"],
            "detection": tiers["T1"]["detection"],
        },
        "denoised_adaptive": {
            "label": "research SavGol + adaptive threshold (tier T2)",
            "frozen_tier": "T2",
            "detected_s": tiers["T2"]["detected_s"],
            "detection": tiers["T2"]["detection"],
        },
    }

    # --- Conditional classification per tier ----------------------------
    classify_tiers = {}
    tier_datasets = {}
    for tier, run in tier_runs.items():
        result = pipeline.run_tier_classification(
            run["denoised"], events, run["detected_s"],
            config.RESEARCH_CONFIG["classify"],
            tolerance_s=config.DETECTION_TOLERANCE_S, fs_hz=fs_hz)
        dataset = result.pop("dataset")
        tier_datasets[tier] = dataset
        classify_tiers[tier] = result
        classify_tiers[tier]["expected_detected_s"] = [
            float(v) for v in run["detected_s"]]

    headline_dataset = tier_datasets["T2"]
    train_rows = [row for row in headline_dataset if row["split"] == "train"]
    feature_names = list(classify.FEATURE_NAMES)
    feature_stats = {}
    for cls_name, label in (("A", 0), ("B", 1)):
        rows = [row["features"] for row in train_rows if row["label"] == label]
        arr = np.asarray(rows, dtype=float)
        feature_stats[cls_name] = {
            "count": int(len(rows)),
            "mean": [float(v) for v in arr.mean(axis=0)],
            "std": [float(v) for v in arr.std(axis=0)],
        }

    # --- Chain replay on the [7, 9) s excerpt ---------------------------
    i0 = int(round(config.CHAIN_START_S * fs_hz))
    i1 = int(round(config.CHAIN_END_S * fs_hz))
    raw_w = noisy[i0:i1]
    clean_w = clean[i0:i1]
    den_w = pipeline.denoise_with_config(raw_w, config.RESEARCH_CONFIG["denoise"])
    detect_cfg = config.RESEARCH_CONFIG["detect"]
    # The adaptive threshold is a record-level statistic: the real T2 stage
    # estimates it over the full 12 s recording. For the excerpt replay we
    # keep that archived full-record threshold (provenance: full T2 run) and
    # execute the RMS envelope and peak picking live on the excerpt.
    threshold_w = float(tiers["T2"]["threshold"])
    env_w = detect.rms_envelope(
        den_w, fs_hz=fs_hz, smooth_s=float(detect_cfg["smooth_s"]))
    local_times_w = detect._peaks_above(
        env_w, threshold_w, fs_hz, float(detect_cfg["min_distance_s"]))
    times_w = local_times_w + config.CHAIN_START_S
    # Diagnostic only: what happens if median/MAD are estimated on the excerpt.
    naive_times_local, naive_threshold = detect.adaptive_threshold_detect(
        den_w, fs_hz=fs_hz, mad_k=float(detect_cfg["mad_k"]),
        smooth_s=float(detect_cfg["smooth_s"]),
        min_distance_s=float(detect_cfg["min_distance_s"]))
    naive_times = naive_times_local + config.CHAIN_START_S
    window_event_pairs = [
        (idx, e) for idx, e in enumerate(events)
        if config.CHAIN_START_S <= e["time_s"] < config.CHAIN_END_S]
    assert len(window_event_pairs) == 2, window_event_pairs
    window_events = [e for _, e in window_event_pairs]
    truth_w = [e["time_s"] for e in window_events]
    chain_det_metrics = evaluate.detection_metrics(
        times_w, truth_w, config.DETECTION_TOLERANCE_S)
    naive_metrics = evaluate.detection_metrics(
        naive_times, truth_w, config.DETECTION_TOLERANCE_S)

    lda_weights = classify_tiers["T2"]["weights"]
    lda_intercept = classify_tiers["T2"]["intercept"]
    match_w = evaluate.match_detections(times_w, truth_w, config.DETECTION_TOLERANCE_S)
    chain_events = []
    for det_index, truth_local_index, error_s in match_w["pairs"]:
        truth_global_index, event = window_event_pairs[int(truth_local_index)]
        det_time = float(times_w[int(det_index)])
        features = classify.extract_event_features(
            den_w, det_time - config.CHAIN_START_S, fs_hz=fs_hz,
            half_window_s=float(config.RESEARCH_CONFIG["classify"]["feature_half_window_s"]),
            band_hz=tuple(config.RESEARCH_CONFIG["classify"]["band_hz"]),
            high_cutoff_hz=float(config.RESEARCH_CONFIG["classify"]["high_cutoff_hz"]))
        score = float(np.dot(np.asarray(lda_weights, float), np.asarray(features, float)) + lda_intercept)
        pred_label = int(classify.predict_lda([features], lda_weights, lda_intercept)[0])
        pred_cls = "A" if pred_label == 0 else "B"
        chain_events.append({
            "truth_index": int(truth_global_index),
            "truth_window_index": int(truth_local_index),
            "detected_index": int(det_index),
            "truth_time_s": float(event["time_s"]),
            "time_s": det_time,
            "error_s": float(error_s),
            "truth_cls": event["cls"],
            "true_label": 0 if event["cls"] == "A" else 1,
            "features": [float(v) for v in features],
            "score": score,
            "pred_label": pred_label,
            "pred_cls": pred_cls,
        })
    chain_events.sort(key=lambda row: row["time_s"])
    assert [row["time_s"] for row in chain_events] == [float(t) for t in times_w]
    chain_correct = sum(1 for row in chain_events if row["pred_label"] == row["true_label"])
    chain_accuracy = chain_correct / len(chain_events) if chain_events else 0.0

    # Chain consistency assertions:
    # 1. Window-local T2 detections equal full-record T2 detections inside [7, 9) s.
    full_T2_in_window = [float(t) for t in tiers["T2"]["detected_s"]
                         if config.CHAIN_START_S <= t < config.CHAIN_END_S]
    chain_times = [float(t) for t in times_w]
    chain_detection_matches_full = (
        len(full_T2_in_window) == len(chain_times)
        and all(abs(a - b) <= 1e-12 for a, b in zip(full_T2_in_window, chain_times)))
    # 2. Window-local chain features equal the headline T2 dataset features.
    chain_features_match_full = True
    for row in chain_events:
        full_rows = [r for r in headline_dataset if r["truth_index"] == row["truth_index"]]
        assert len(full_rows) == 1
        full_features = full_rows[0]["features"]
        if not all(abs(a - b) <= 1e-12 for a, b in zip(row["features"], full_features)):
            chain_features_match_full = False

    assert chain_detection_matches_full, (
        "window-local T2 detections must equal full-record T2 detections inside the excerpt")
    assert chain_features_match_full, (
        "window-local T2 features must equal headline T2 dataset features")

    chain = {
        "window": {
            "start_s": config.CHAIN_START_S,
            "end_s": config.CHAIN_END_S,
            "i0": i0,
            "i1": i1,
            "n_samples": int(i1 - i0),
            "raw_sha256": pipeline.array_sha256(raw_w),
            "clean_sha256": pipeline.array_sha256(clean_w),
        },
        "denoise": {
            "method": "savgol",
            "config": config.RESEARCH_CONFIG["denoise"],
            "snr_noisy_db": evaluate.snr_db(raw_w, clean_w),
            "snr_denoised_db": evaluate.snr_db(den_w, clean_w),
            "snr_improvement_db": evaluate.snr_improvement_db(den_w, raw_w, clean_w),
            "denoised_sha256": pipeline.array_sha256(den_w),
        },
        "detect": {
            "tier": "T2",
            "config": config.RESEARCH_CONFIG["detect"],
            "threshold": float(threshold_w),
            "detected_s": chain_times,
            "truth_s": [float(t) for t in truth_w],
            "n_truth": len(truth_w),
            "n_detected": len(chain_times),
            "tp": int(chain_det_metrics["tp"]),
            "fp": int(chain_det_metrics["fp"]),
            "fn": int(chain_det_metrics["fn"]),
            "precision": float(chain_det_metrics["precision"]),
            "recall": float(chain_det_metrics["recall"]),
            "f1": float(chain_det_metrics["f1"]),
            "errors_s": [float(row["error_s"]) for row in chain_events],
            "matches_full_T2_in_window": bool(chain_detection_matches_full),
            "threshold_source": "full-record tier T2 adaptive threshold",
            "window_local_threshold_diagnostic": {
                "note": (
                    "diagnostic only: median/MAD estimated on the 2 s excerpt "
                    "instead of the full record; not used by the chain"
                ),
                "threshold": float(naive_threshold),
                "detected_s": [float(v) for v in naive_times],
                "n_detected": int(naive_metrics["n_detected"]),
                "tp": int(naive_metrics["tp"]),
                "fp": int(naive_metrics["fp"]),
                "fn": int(naive_metrics["fn"]),
                "f1": float(naive_metrics["f1"]),
            },
        },
        "classify": {
            "lda_source": "tier T2 training split (event time < 6.0 s)",
            "lda_weights": [float(v) for v in lda_weights],
            "lda_intercept": float(lda_intercept),
            "events": chain_events,
            "n_events": len(chain_events),
            "times_s": [row["time_s"] for row in chain_events],
            "true_labels": [row["truth_cls"] for row in chain_events],
            "pred_labels": [row["pred_cls"] for row in chain_events],
            "accuracy": float(chain_accuracy),
            "features": [row["features"] for row in chain_events],
            "scores": [row["score"] for row in chain_events],
            "features_match_full_T2": bool(chain_features_match_full),
        },
    }

    results = {
        "schema": "toyreg-frozen-v1",
        "generated_by": "examples/toyrepo/experiments/run_frozen.py",
        "signal_npz_sha256": npz_sha,
        "signal": {
            "fs_hz": float(fs_hz),
            "duration_s": float(config.DURATION_S),
            "n_samples": int(len(noisy)),
            "seed": int(config.SEED),
            "noise_sigma": float(signals.NOISE_SIGMA),
            "baseline_tones": [[float(f), float(a)] for f, a in signals.BASELINE_TONES],
            "n_events": len(events),
            "n_train_events": sum(e["split"] == "train" for e in events),
            "n_test_events": sum(e["split"] == "test" for e in events),
            "train_end_s": float(config.TRAIN_END_S),
            "tolerance_s": float(config.DETECTION_TOLERANCE_S),
            "snr_noisy_full_db": float(snr_noisy_full),
            "noisy_sha256": pipeline.array_sha256(noisy),
            "clean_sha256": pipeline.array_sha256(clean),
            "chain_window": chain["window"],
        },
        "events": events,
        "calibers": {
            "library_default": config.LIBRARY_DEFAULT_CONFIG,
            "research": config.RESEARCH_CONFIG,
            "experimental_ablation": experimental_config,
        },
        "denoise": {
            "base_snr_db": float(snr_noisy_full),
            "full": denoise_full,
        },
        "tier_metadata": config.TIER_METADATA,
        "metadata_diff": pipeline.tier_metadata_diff(),
        "detect": {
            "tolerance_s": float(config.DETECTION_TOLERANCE_S),
            "tiers": tiers,
            "ablation_2x2": ablation_2x2,
            "frontend_hash": {
                "T0": tiers["T0"]["denoised_sha256"],
                "T1": tiers["T1"]["denoised_sha256"],
                "T2": tiers["T2"]["denoised_sha256"],
                "T1_equals_T2": tiers["T1"]["denoised_sha256"] == tiers["T2"]["denoised_sha256"],
            },
        },
        "classify": {
            "feature_names": feature_names,
            "headline_tier": "T2",
            "config": config.RESEARCH_CONFIG["classify"],
            "train_feature_stats": feature_stats,
            "tiers": classify_tiers,
            "tier_datasets": tier_datasets,
            "lda_model": {
                "weights": [float(v) for v in lda_weights],
                "intercept": float(lda_intercept),
                "source_tier": "T2",
            },
            "protocol": (
                "conditional on each tier's detection output and one-to-one "
                "matching to ground truth within 0.10 s; train split = event "
                "centre time < 6.0 s, test split = event centre time >= 6.0 s"
            ),
        },
        "chain": chain,
    }

    results_path = HERE / "frozen_results.json"
    results_bytes = (json.dumps(results, indent=2, sort_keys=True) + "\n").encode("utf-8")
    results_path.write_bytes(results_bytes)
    results_sha = sha256_bytes(results_bytes)

    manifest_files = {
        "toyrepo/experiments/frozen_results.json": results_sha,
        "toyrepo/experiments/frozen_signal.npz": npz_sha,
        "toyrepo/experiments/run_frozen.py": sha256_file(Path(__file__).resolve()),
        "toyrepo/toyreg/__init__.py": sha256_file(TOYREPO / "toyreg" / "__init__.py"),
        "toyrepo/toyreg/classify.py": sha256_file(TOYREPO / "toyreg" / "classify.py"),
        "toyrepo/toyreg/config.py": sha256_file(TOYREPO / "toyreg" / "config.py"),
        "toyrepo/toyreg/denoise.py": sha256_file(TOYREPO / "toyreg" / "denoise.py"),
        "toyrepo/toyreg/detect.py": sha256_file(TOYREPO / "toyreg" / "detect.py"),
        "toyrepo/toyreg/evaluate.py": sha256_file(TOYREPO / "toyreg" / "evaluate.py"),
        "toyrepo/toyreg/pipeline.py": sha256_file(TOYREPO / "toyreg" / "pipeline.py"),
        "toyrepo/toyreg/signals.py": sha256_file(TOYREPO / "toyreg" / "signals.py"),
    }
    manifest = {
        "schema": "toyreg-manifest-v1",
        "generated_by": "examples/toyrepo/experiments/run_frozen.py",
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (HERE / "frozen_manifest.json").write_bytes(manifest_bytes)

    # --- Report ---------------------------------------------------------
    print("frozen_signal.npz  sha256:", npz_sha)
    print("frozen_results.json sha256:", results_sha)
    print("snr noisy full dB:", round(snr_noisy_full, 6))
    for key, row in denoise_full.items():
        print("  denoise", key, "imp_db=", round(row["snr_improvement_db"], 6))
    for tier in ("T0", "T1", "T2"):
        d = tiers[tier]["detection"]
        print("  detect", tier, "n_det=", d["n_detected"], "tp/fp/fn=",
              d["tp"], d["fp"], d["fn"], "P/R/F1=",
              round(d["precision"], 6), round(d["recall"], 6), round(d["f1"], 6))
    for tier in ("T0", "T1", "T2"):
        c = classify_tiers[tier]
        print("  classify", tier, "train/test n=", c["train_count"], c["test_count"],
              "test_acc=", round(c["test_accuracy"], 6),
              "majority=", round(c["majority_baseline_test_accuracy"], 6))
    print("chain denoise snr_imp_db:", round(chain["denoise"]["snr_improvement_db"], 6))
    print("chain detect times:", chain_times, "f1=", chain["detect"]["f1"])
    print("chain classify times:", chain["classify"]["times_s"],
          "pred:", chain["classify"]["pred_labels"],
          "acc=", chain["classify"]["accuracy"])
    print("chain detect matches full T2 subset:", chain_detection_matches_full)
    print("chain features match full T2 dataset:", chain_features_match_full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
