#!/usr/bin/env python3
"""Build Volume 00 (overview and end-to-end chain replay).

Built last (Phase 4): extracts function slices from the finalized module
notebooks by function content (AST), verifies them against the repository
functions, records slice hashes in the appendix, and cross-checks the module
notebooks' saved CHAIN lines against the frozen chain expectations.
"""
from __future__ import annotations

import copy
import re

import nbformat
import numpy as np

from _common import (
    NB_DIR,
    GUARD_SOURCE,
    SETUP_SOURCE_COMMON,
    VerifiedValueRegistry,
    assert_close_sequence,
    assert_equal_sequence,
    assert_same_shape,
    chain_lines,
    code_cell,
    colab_badge,
    execute_and_save,
    extract_function_from_notebook,
    json_payload_cell,
    load_frozen,
    md_cell,
    palette_source,
    parse_chain_line,
    plot_style_source,
    repo_slice,
)
from toyreg import classify as tr_classify
from toyreg import denoise as tr_denoise
from toyreg import detect as tr_detect
from toyreg import evaluate as tr_evaluate
from toyreg import pipeline as tr_pipeline

FILENAME = "00_overview.ipynb"
WINDOW_TEXT = "[7.0, 9.0)"


def f6(value: float) -> str:
    return f"{value:.6f}"


def build() -> None:
    frozen = load_frozen()
    res = frozen["results"]
    noisy = frozen["noisy"]
    clean = frozen["clean"]
    cw = res["chain"]["window"]
    chain_denoise = res["chain"]["denoise"]
    chain_detect = res["chain"]["detect"]
    chain_classify = res["chain"]["classify"]
    assert chain_detect["n_detected"] == len(chain_detect["detected_s"]) == chain_detect["tp"] + chain_detect["fp"] == 2, "chain.detect.count_length"
    assert chain_detect["n_truth"] == len(chain_detect["truth_s"]) == chain_detect["tp"] + chain_detect["fn"] == 2, "chain.detect.truth_length"
    assert len(chain_detect["errors_s"]) == chain_detect["tp"] == 2, "chain.detect.errors_length"
    assert (chain_classify["n_events"] == len(chain_classify["times_s"])
            == len(chain_classify["features"]) == len(chain_classify["scores"])
            == len(chain_classify["true_labels"])
            == len(chain_classify["pred_labels"])
            == len(chain_classify["events"]) == 2), "chain.classify.count_length"
    lda_model = res["classify"]["lda_model"]
    assert len(chain_classify["lda_weights"]) == len(lda_model["weights"]) == 3, "chain.lda_weights_length"
    assert_close_sequence(chain_classify["lda_weights"], lda_model["weights"],
                          atol=1e-12, label="chain.lda_weights_copy")
    assert abs(float(chain_classify["lda_intercept"]) - float(lda_model["intercept"])) < 1e-12, "chain.lda_intercept_copy"
    tolerance = float(res["signal"]["tolerance_s"])

    # ---------------- Slice extraction from finalized module notebooks ---
    slice_specs = [
        ("01_denoise.en.ipynb", "array_sha256", "pipeline.py"),
        ("01_denoise.en.ipynb", "snr_db", "evaluate.py"),
        ("01_denoise.en.ipynb", "snr_improvement_db", "evaluate.py"),
        ("01_denoise.en.ipynb", "savgol_denoise", "denoise.py"),
        ("02_detect.ipynb", "rms_envelope", "detect.py"),
        ("02_detect.ipynb", "_peaks_above", "detect.py"),
        ("02_detect.ipynb", "match_detections", "evaluate.py"),
        ("02_detect.ipynb", "detection_metrics", "evaluate.py"),
        ("03_classify.ipynb", "extract_event_features", "classify.py"),
        ("03_classify.ipynb", "predict_lda", "classify.py"),
    ]
    slices = {}
    for nb_name, func_name, module in slice_specs:
        nb_path = NB_DIR / nb_name
        assert nb_path.exists(), f"finalized module notebook missing: {nb_name}"
        extracted = extract_function_from_notebook(nb_path, func_name)
        assert extracted["cell_role"] == "slice", (nb_name, func_name,
                                                   extracted["cell_role"])
        repo_info = repo_slice(module, func_name)
        assert extracted["source"] == repo_info["source"], (
            f"notebook slice differs from repo source: {nb_name}:{func_name}")
        info = dict(repo_info)
        info["source_notebook"] = nb_name
        info["notebook_cell_index"] = extracted["cell_index"]
        info["notebook_source_sha256"] = extracted["source_sha256"]
        slices[func_name] = info
    assert len(slices) == len(slice_specs)

    # ---------------- Verify module notebooks' CHAIN lines ---------------
    def check_module_chains() -> None:
        expected_01 = {
            "window": "[7.0,9.0)s",
            "n_samples": "2000",
            "method": "savgol(15,3)",
            "snr_noisy_db": f6(chain_denoise["snr_noisy_db"]),
            "snr_denoised_db": f6(chain_denoise["snr_denoised_db"]),
            "snr_improvement_db": f6(chain_denoise["snr_improvement_db"]),
        }
        expected_02 = {
            "window": "[7.0,9.0)s",
            "tier": "T2",
            "threshold_source": "full_record_T2",
            "threshold": f6(chain_detect["threshold"]),
            "n_truth": str(chain_detect["n_truth"]),
            "n_detected": str(chain_detect["n_detected"]),
            "tp": str(chain_detect["tp"]),
            "fp": str(chain_detect["fp"]),
            "fn": str(chain_detect["fn"]),
            "precision": f6(chain_detect["precision"]),
            "recall": f6(chain_detect["recall"]),
            "f1": f6(chain_detect["f1"]),
            "detections_s": f"[{chain_detect['detected_s'][0]:.6f}, {chain_detect['detected_s'][1]:.6f}]",
            "truth_s": f"[{chain_detect['truth_s'][0]:.2f}, {chain_detect['truth_s'][1]:.2f}]",
        }
        expected_03 = {
            "window": "[7.0,9.0)s",
            "n_events": str(chain_classify["n_events"]),
            "times_s": f"[{chain_classify['times_s'][0]:.6f}, {chain_classify['times_s'][1]:.6f}]",
            "true_labels": str(chain_classify["true_labels"]),
            "pred_labels": str(chain_classify["pred_labels"]),
            "accuracy": f6(chain_classify["accuracy"]),
        }
        for nb_name, prefix, target in (
            ("01_denoise.zh.ipynb", "CHAIN 01 denoise", expected_01),
            ("01_denoise.en.ipynb", "CHAIN 01 denoise", expected_01),
            ("02_detect.ipynb", "CHAIN 02 detect", expected_02),
            ("03_classify.ipynb", "CHAIN 03 classify", expected_03),
        ):
            book = nbformat.read(str(NB_DIR / nb_name), as_version=4)
            lines = [ln for ln in chain_lines(book) if ln.startswith(prefix)]
            assert len(lines) == 1, (nb_name, lines)
            parsed = parse_chain_line(lines[0])
            for key, value in target.items():
                assert parsed.get(key) == value, (nb_name, key, parsed.get(key), value)
            print(f"[chain-check] {nb_name}: matches frozen on {len(target)} fields")

    check_module_chains()

    # ---------------- Build-time chain recomputation ---------------------
    fs_hz = float(res["signal"]["fs_hz"])
    assert isinstance(cw["i0"], int) and isinstance(cw["i1"], int)
    assert float(cw["start_s"]) == 7.0 and float(cw["end_s"]) == 9.0
    assert cw["i0"] == 7000 and cw["i1"] == 9000 and cw["n_samples"] == 2000
    assert cw["n_samples"] == cw["i1"] - cw["i0"]
    assert cw["i0"] == int(round(float(cw["start_s"]) * fs_hz))
    assert cw["i1"] == int(round(float(cw["end_s"]) * fs_hz))
    assert (float(cw["end_s"]) - float(cw["start_s"])) * fs_hz == float(cw["n_samples"])
    i0, i1 = cw["i0"], cw["i1"]
    raw_w = noisy[i0:i1]
    clean_w = clean[i0:i1]
    assert tr_pipeline.array_sha256(raw_w) == cw["raw_sha256"]
    assert tr_pipeline.array_sha256(clean_w) == cw["clean_sha256"]
    den_w = tr_denoise.savgol_denoise(raw_w, window=15, polyorder=3)
    assert den_w.shape == (cw["n_samples"],) and np.all(np.isfinite(den_w))
    snr_before = tr_evaluate.snr_db(raw_w, clean_w)
    snr_after = tr_evaluate.snr_db(den_w, clean_w)
    snr_imp = tr_evaluate.snr_improvement_db(den_w, raw_w, clean_w)
    assert abs(snr_before - chain_denoise["snr_noisy_db"]) < 1e-9
    assert abs(snr_after - chain_denoise["snr_denoised_db"]) < 1e-9
    assert abs(snr_imp - chain_denoise["snr_improvement_db"]) < 1e-9

    env_w = tr_detect.rms_envelope(den_w, fs_hz=fs_hz, smooth_s=0.05)
    threshold_w = float(chain_detect["threshold"])
    det_times = tr_detect._peaks_above(env_w, threshold_w, fs_hz, 0.25) + cw["start_s"]
    window_events = [e for e in res["events"]
                     if cw["start_s"] <= e["time_s"] < cw["end_s"]]
    assert len(window_events) == 2
    truth_times = [e["time_s"] for e in window_events]
    det_metrics = tr_evaluate.detection_metrics(det_times, truth_times, tolerance)
    assert len(det_times) == len(chain_detect["detected_s"]) == 2
    assert_close_sequence(det_times, chain_detect["detected_s"],
                          atol=1e-12, label="chain.detected_s")
    assert det_metrics["tp"] == chain_detect["tp"] == 2
    assert det_metrics["fp"] == chain_detect["fp"] == 0
    assert det_metrics["fn"] == chain_detect["fn"] == 0
    assert abs(det_metrics["f1"] - chain_detect["f1"]) < 1e-9
    error_by_detection = {int(i): float(err) for i, j, err in det_metrics["pairs"]}
    assert set(error_by_detection) == set(range(len(det_times)))
    live_errors = [error_by_detection[i] for i in range(len(det_times))]
    assert len(chain_detect["errors_s"]) == len(live_errors) == 2
    assert_close_sequence(chain_detect["errors_s"], live_errors,
                          atol=1e-9, label="chain.errors_s")
    assert_close_sequence(chain_detect["truth_s"], truth_times,
                          atol=1e-12, label="chain.truth_s")
    full_t2_in_window = [float(t) for t in res["detect"]["tiers"]["T2"]["detected_s"]
                         if cw["start_s"] <= t < cw["end_s"]]
    assert len(full_t2_in_window) == 2
    assert_close_sequence(full_t2_in_window, det_times,
                          atol=1e-12, label="chain.full_t2_in_window")

    weights = np.asarray(lda_model["weights"], dtype=float)
    intercept = float(lda_model["intercept"])
    match_w = tr_evaluate.match_detections(det_times, truth_times, tolerance)
    rows = []
    for det_index in sorted(range(len(det_times)), key=lambda k: det_times[k]):
        truth_local = None
        for i, j, err in match_w["pairs"]:
            if i == det_index:
                truth_local = j
        assert truth_local is not None
        event = window_events[truth_local]
        feats = tr_classify.extract_event_features(
            den_w, float(det_times[det_index]) - cw["start_s"], fs_hz=fs_hz,
            half_window_s=0.12, band_hz=(5.0, 80.0), high_cutoff_hz=30.0)
        assert len(feats) == 3
        score = float(np.dot(weights, np.asarray(feats, dtype=float)) + intercept)
        pred = int(tr_classify.predict_lda([feats], weights, intercept)[0])
        rows.append({
            "time_s": float(det_times[det_index]),
            "truth_time_s": float(event["time_s"]),
            "truth_cls": event["cls"],
            "pred_cls": "A" if pred == 0 else "B",
            "features": [float(v) for v in feats],
            "score": score,
            "pred_label": pred,
        })
    assert len(rows) == len(chain_classify["events"]) == 2
    assert_same_shape(rows, chain_classify["events"], "chain.events")
    live_scores = [row["score"] for row in rows]
    live_features = [row["features"] for row in rows]
    live_times = [row["time_s"] for row in rows]
    live_true_labels = [row["truth_cls"] for row in rows]
    live_pred_labels = [row["pred_cls"] for row in rows]
    assert len(chain_classify["scores"]) == len(live_scores) == 2
    assert_close_sequence(chain_classify["scores"], live_scores,
                          atol=1e-9, label="chain.scores")
    assert len(chain_classify["features"]) == len(live_features) == 2
    assert_same_shape(chain_classify["features"], live_features, "chain.features")
    for exp_row, got_row in zip(chain_classify["features"], live_features):
        assert len(exp_row) == len(got_row) == 3
        assert_close_sequence(exp_row, got_row, atol=1e-12, label="chain.features.row")
    assert_close_sequence(chain_classify["times_s"], live_times,
                          atol=1e-12, label="chain.times_s")
    assert_equal_sequence(list(chain_classify["true_labels"]), live_true_labels,
                          "chain.true_labels")
    assert_equal_sequence(list(chain_classify["pred_labels"]), live_pred_labels,
                          "chain.pred_labels")
    for got, expected in zip(rows, chain_classify["events"]):
        assert abs(got["time_s"] - expected["time_s"]) < 1e-12
        assert abs(got["truth_time_s"] - expected["truth_time_s"]) < 1e-12
        assert got["truth_cls"] == expected["truth_cls"]
        assert got["pred_cls"] == expected["pred_cls"]
        assert len(got["features"]) == len(expected["features"]) == 3
        assert abs(got["score"] - expected["score"]) < 1e-9
        assert_close_sequence(got["features"], expected["features"],
                              atol=1e-12, label="chain.event.features")
    accuracy = sum(1 for row in rows if row["truth_cls"] == row["pred_cls"]) / len(rows)
    assert abs(accuracy - chain_classify["accuracy"]) < 1e-9
    assert_equal_sequence([row["truth_cls"] for row in rows],
                          chain_classify["true_labels"], "chain.true_labels.rows")
    assert_equal_sequence([row["pred_cls"] for row in rows],
                          chain_classify["pred_labels"], "chain.pred_labels.rows")
    replay_scores = live_scores
    replay_pred_labels = live_pred_labels

    # ---------------- Full-record T0-T2 tier matrix recomputation --------
    # Recompute every value shown in the compact tier matrix from the full
    # frozen arrays and assert per-value agreement with the frozen results.
    events_all = res["events"]
    truth_all = [e["time_s"] for e in events_all]
    classify_cfg_live = res["classify"]["config"]
    research_den_live = tr_pipeline.denoise_with_config(
        noisy, res["calibers"]["research"]["denoise"], fs_hz=fs_hz)
    assert abs(tr_evaluate.snr_db(research_den_live, clean)
               - res["denoise"]["full"]["savgol_research"]["snr_denoised_db"]) < 1e-9
    research_imp_live = tr_evaluate.snr_improvement_db(research_den_live, noisy, clean)
    assert abs(research_imp_live
               - res["denoise"]["full"]["savgol_research"]["snr_improvement_db"]) < 1e-9
    assert abs(tr_evaluate.snr_db(noisy, clean) - res["denoise"]["base_snr_db"]) < 1e-9
    tier_reference = {}
    lda_t2_live = None
    for tier in ("T0", "T1", "T2"):
        meta = res["tier_metadata"][tier]
        den_tier = tr_pipeline.denoise_with_config(
            noisy, meta["denoise"], fs_hz=fs_hz)
        det_live, thr_live = tr_pipeline.detect_with_config(
            den_tier, meta["detect"], fs_hz=fs_hz)
        det_metrics_live = tr_evaluate.detection_metrics(
            det_live, truth_all, tolerance)
        dataset_live = tr_classify.build_event_dataset(
            den_tier, events_all, det_live,
            tolerance_s=tolerance, fs_hz=fs_hz,
            half_window_s=float(classify_cfg_live["feature_half_window_s"]),
            band_hz=tuple(classify_cfg_live["band_hz"]),
            high_cutoff_hz=float(classify_cfg_live["high_cutoff_hz"]))
        cls_live = tr_classify.evaluate_classification(dataset_live)
        fd = res["detect"]["tiers"][tier]
        fc = res["classify"]["tiers"][tier]
        assert len(fd["detected_s"]) == len(det_live) == det_metrics_live["n_detected"]
        assert_close_sequence(fd["detected_s"], det_live,
                              atol=1e-12, label=f"{tier}.detected_s")
        assert abs(float(fd["threshold"]) - float(thr_live)) < 1e-9
        for key in ("tp", "fp", "fn", "n_detected", "n_truth"):
            assert fd["detection"][key] == det_metrics_live[key], (tier, key)
        for key in ("precision", "recall", "f1"):
            assert abs(float(fd["detection"][key]) - float(det_metrics_live[key])) < 1e-9, (tier, key)
        for key in ("train_count", "test_count", "confusion_matrix",
                    "train_labels", "train_predictions", "test_labels",
                    "test_predictions"):
            assert fc[key] == cls_live[key], (tier, key)
        assert len(fc["weights"]) == len(cls_live["weights"]) == 3
        assert_close_sequence(fc["weights"], cls_live["weights"],
                              atol=1e-9, label=f"{tier}.weights")
        for key in ("intercept", "train_accuracy", "test_accuracy",
                    "majority_baseline_test_accuracy"):
            assert abs(float(fc[key]) - float(cls_live[key])) < 1e-9, (tier, key)
        if tier == "T2":
            lda_t2_live = {
                "weights": [float(v) for v in cls_live["weights"]],
                "intercept": float(cls_live["intercept"]),
            }
        tier_reference[tier] = {
            "denoise": meta["denoise"],
            "detect": meta["detect"],
            "threshold": float(thr_live),
            "detection": {k: det_metrics_live[k] for k in (
                "n_detected", "n_truth", "tp", "fp", "fn",
                "precision", "recall", "f1")},
            "denoise_imp_db": 0.0 if tier == "T0" else float(research_imp_live),
            "classify": {
                "train_count": int(cls_live["train_count"]),
                "test_count": int(cls_live["test_count"]),
                "test_accuracy": float(cls_live["test_accuracy"]),
                "majority_baseline_test_accuracy": float(cls_live["majority_baseline_test_accuracy"]),
            },
        }

    # Direct LDA-copy and score reconciliation against the recomputed T2 model.
    assert lda_t2_live is not None
    assert len(lda_model["weights"]) == len(lda_t2_live["weights"]) == 3, "lda_model.weights_length_vs_live_T2"
    assert_close_sequence(lda_model["weights"], lda_t2_live["weights"],
                          atol=1e-9, label="lda_model.weights_vs_live_T2")
    assert abs(float(lda_model["intercept"])
               - lda_t2_live["intercept"]) < 1e-9, "lda_model.intercept_vs_live_T2"
    assert len(chain_classify["lda_weights"]) == len(lda_t2_live["weights"]) == 3, "chain.lda_weights_length_vs_live_T2"
    assert_close_sequence(chain_classify["lda_weights"], lda_t2_live["weights"],
                          atol=1e-9, label="chain.lda_weights_vs_live_T2")
    assert abs(float(chain_classify["lda_intercept"])
               - lda_t2_live["intercept"]) < 1e-9, "chain.lda_intercept_vs_live_T2"
    live_t2_scores = [
        float(np.dot(np.asarray(lda_t2_live["weights"], dtype=float),
                     np.asarray(feat, dtype=float)) + lda_t2_live["intercept"])
        for feat in live_features
    ]
    assert (len(live_t2_scores) == len(chain_classify["scores"])
            == len(chain_classify["events"]) == len(rows) == 2), "chain.score_count_vs_live_T2"
    assert_close_sequence(chain_classify["scores"], live_t2_scores,
                          atol=1e-9, label="chain.scores_vs_live_T2")
    for _idx, (_ev, _sc) in enumerate(zip(chain_classify["events"], live_t2_scores)):
        assert abs(float(_ev["score"]) - _sc) < 1e-9, (
            "chain.event.score_vs_live_T2", _idx)
    for _idx, (_row, _sc) in enumerate(zip(rows, live_t2_scores)):
        assert abs(float(_row["score"]) - _sc) < 1e-9, (
            "chain.live_row.score_vs_live_T2", _idx)

    # Freeze independent expected snapshots before any rendering/mutation.
    expected_table21_snapshot = {
        "cw": copy.deepcopy(cw),
        "snr_before": float(snr_before),
        "snr_after": float(snr_after),
        "snr_imp": float(snr_imp),
        "det_times": [float(v) for v in det_times],
        "truth_times": [float(v) for v in truth_times],
        "det_metrics": copy.deepcopy(det_metrics),
        "live_errors": [float(v) for v in live_errors],
        "rows_len": int(len(rows)),
        "live_t2_scores": [float(v) for v in live_t2_scores],
        "accuracy": float(accuracy),
    }
    expected_tier_reference_snapshot = copy.deepcopy(tier_reference)
    expected_table42_snapshot = {
        "denoise": [
            float(snr_before), float(snr_after), float(snr_imp),
        ],
        "detect": [
            float(threshold_w), float(det_times[0]), float(det_times[1]),
            float(truth_times[0]), float(truth_times[1]),
            int(det_metrics["tp"]), int(det_metrics["fp"]),
            int(det_metrics["fn"]), float(det_metrics["f1"]),
            int(det_metrics["n_detected"]), int(det_metrics["n_truth"]),
        ],
        "classify": [
            float(live_times[0]), float(live_times[1]), float(accuracy),
            int(len(rows)),
        ],
    }

    # ---------------- Payload --------------------------------------------
    denoise_imp_research = res["denoise"]["full"]["savgol_research"]["snr_improvement_db"]
    tier_summary = {}
    for tier in ("T0", "T1", "T2"):
        meta = res["tier_metadata"][tier]
        det = res["detect"]["tiers"][tier]
        cls = res["classify"]["tiers"][tier]
        tier_summary[tier] = {
            "denoise": meta["denoise"],
            "detect": meta["detect"],
            "threshold": float(det["threshold"]),
            "detection": {k: det["detection"][k] for k in (
                "n_detected", "n_truth", "tp", "fp", "fn",
                "precision", "recall", "f1")},
            "denoise_imp_db": 0.0 if tier == "T0" else float(denoise_imp_research),
            "classify": {
                "train_count": cls["train_count"],
                "test_count": cls["test_count"],
                "test_accuracy": cls["test_accuracy"],
                "majority_baseline_test_accuracy": cls["majority_baseline_test_accuracy"],
            },
        }
    for tier in ("T0", "T1", "T2"):
        ts = tier_summary[tier]
        tr = tier_reference[tier]
        assert ts["denoise"] == tr["denoise"] and ts["detect"] == tr["detect"]
        assert abs(ts["threshold"] - tr["threshold"]) < 1e-12
        assert abs(ts["denoise_imp_db"] - tr["denoise_imp_db"]) < 1e-12
        for key in ("n_detected", "n_truth", "tp", "fp", "fn"):
            assert ts["detection"][key] == tr["detection"][key], (tier, key)
        for key in ("precision", "recall", "f1"):
            assert abs(ts["detection"][key] - tr["detection"][key]) < 1e-12, (tier, key)
        for key in ("train_count", "test_count"):
            assert ts["classify"][key] == tr["classify"][key], (tier, key)
        for key in ("test_accuracy", "majority_baseline_test_accuracy"):
            assert abs(ts["classify"][key] - tr["classify"][key]) < 1e-12, (tier, key)
    cached_artifacts = {
        "threshold_full_t2": float(chain_detect["threshold"]),
        "threshold_source": "full_record_T2",
        "lda_weights": [float(v) for v in lda_t2_live["weights"]],
        "lda_intercept": float(lda_t2_live["intercept"]),
        "lda_source": chain_classify["lda_source"],
    }
    payload_obj = {
        "expected": {
            "signals": {
                "fs_hz": float(fs_hz),
                "duration_s": res["signal"]["duration_s"],
                "n_samples": res["signal"]["n_samples"],
                "seed": res["signal"]["seed"],
                "noise_sigma": res["signal"]["noise_sigma"],
                "n_events": res["signal"]["n_events"],
                "n_train_events": res["signal"]["n_train_events"],
                "n_test_events": res["signal"]["n_test_events"],
                "train_end_s": res["signal"]["train_end_s"],
                "tolerance_s": tolerance,
            },
            "chain_window": cw,
            "window_raw": [float(v) for v in raw_w],
            "window_clean": [float(v) for v in clean_w],
            "window_events": window_events,
            "full_t2_in_window": full_t2_in_window,
            "chain_denoise": chain_denoise,
            "chain_detect": chain_detect,
            "chain_classify": chain_classify,
            "lda_model": lda_model,
            "cached_artifacts": cached_artifacts,
            "tier_summary": tier_summary,
            "tier_matrix_reference": tier_reference,
            "tier_metadata": res["tier_metadata"],
            "metadata_diff": res["metadata_diff"],
            "frontend_hash": res["detect"]["frontend_hash"],
            "provenance": {
                "lda_source": chain_classify["lda_source"],
                "threshold_source": chain_detect["threshold_source"],
                "denoise_imp_full_research_db": float(denoise_imp_research),
                "full_record_snr_noisy_db": float(res["signal"]["snr_noisy_full_db"]),
                "npz_sha256": frozen["npz_sha256"],
            },
        },
        "calibers": res["calibers"],
    }
    payload_src, payload_sha = json_payload_cell(payload_obj)

    sig = res["signal"]
    frontend = res["detect"]["frontend_hash"]

    # ---------------- Cell specs -----------------------------------------
    cells: list = []

    def md(text: str) -> None:
        cells.append(md_cell(text))

    def code(role: str, text: str, hidden: bool = False) -> None:
        cells.append(code_cell(text, role, hidden=hidden))

    def slice_block(func_name: str) -> None:
        info = slices[func_name]
        md(f"**Source slice (extracted from finalized Volume {info['source_notebook']}).** "
           f"Function `{info['function']}`; originating repository file "
           f"`{info['file']}`, lines {info['line_start']}–{info['line_end']}, "
           f"file SHA-256 `{info['file_sha256'][:12]}…`; notebook cell source SHA-256 "
           f"`{info['notebook_source_sha256']}`. Extracted by function content (AST), "
           f"verified identical to the repository function at build time.")
        code("slice", info["source"])

    # ---------------- Header ---------------------------------------------
    md(f"""# 00 Overview: Offline Replay of the toyreg Signal-Processing Pipeline

{colab_badge(FILENAME)}

**Abstract.** This overview volume is a thin integration layer over the finalized volumes 01–03. It maps the real toyreg processing graph (denoise → detect → features → classify, with the denoised signal feeding both detection and feature extraction), documents the replay boundary between executed code and cached artifacts, and replays a short end-to-end chain on the frozen `[7.0, 9.0)` s excerpt (2000 samples, two events). Each stage's output is actually consumed by the next: window-local Savitzky–Golay denoising raises excerpt SNR from {f6(chain_denoise['snr_noisy_db'])} dB to {f6(chain_denoise['snr_denoised_db'])} dB (improvement {f6(chain_denoise['snr_improvement_db'])} dB); envelope peak picking with the archived full-record T2 threshold (τ = {f6(chain_detect['threshold'])}) yields detections at {chain_detect['detected_s'][0]:.3f} s and {chain_detect['detected_s'][1]:.3f} s (TP=2, FP=0, FN=0, F1 = {f6(chain_detect['f1'])}); live feature extraction with embedded LDA parameters fitted on the Volume 03 T2 training split predicts labels `{chain_classify['pred_labels']}` matching truth (accuracy {f6(chain_classify['accuracy'])}). The compact historical-tier matrix reports detection F1 {f6(tier_summary['T0']['detection']['f1'])} → {f6(tier_summary['T1']['detection']['f1'])} → {f6(tier_summary['T2']['detection']['f1'])} and conditional classification accuracy {f6(tier_summary['T2']['classify']['test_accuracy'])} on separate matched sets (n=8, 7, 8). This volume is an offline cached replay on synthetic exploratory data, not full pipeline inference, and is not a substitute for the module volumes.""")
    md("""**Volume roadmap.** Section 1 gives the project map, navigation table (Table 1.1), replay boundary (Table 1.2), and pipeline graph (Figure 1.1); Section 2 defines and executes the end-to-end chain with printed hand-off contracts, separated frozen-expectation and cross-volume assertions, and a chain figure (Table 2.1, Figure 2.1); Section 3 documents setup, configuration layers (Table 3.1), and platform notes; Section 4 reports the compact T0–T2 matrix and chain results (Tables 4.1, 4.2); Section 5 summarizes historical evolution and metadata diffs; Sections 6–7 discuss limitations and conclude; references and a reproducibility appendix follow. Environment quick view: CPU default, NumPy/SciPy/Matplotlib as preinstalled in Colab, offline replay in seconds (Section 3.4).""")
    code("guard", GUARD_SOURCE)

    # ---------------- Setup / data ---------------------------------------
    setup_src = SETUP_SOURCE_COMMON + "\nfrom scipy.signal import find_peaks, savgol_filter\n"
    code("setup", setup_src)
    code("style", plot_style_source())
    code("palette", palette_source())
    code("data_payload", payload_src, hidden=True)
    code("data", """\
# Data contract: embedded excerpt shapes, finiteness, and digests.
EXPECTED = PAYLOAD["expected"]
CW = EXPECTED["chain_window"]
S = EXPECTED["signals"]
CACHED = EXPECTED["cached_artifacts"]
FS_HZ = float(S["fs_hz"])
RAW_W = np.asarray(EXPECTED["window_raw"], dtype=float)
CLEAN_W = np.asarray(EXPECTED["window_clean"], dtype=float)
WINDOW_EVENTS = EXPECTED["window_events"]
assert CW["i0"] == 7000 and CW["i1"] == 9000 and CW["n_samples"] == 2000
assert float(CW["start_s"]) == 7.0 and float(CW["end_s"]) == 9.0
assert CW["i0"] == int(round(float(CW["start_s"]) * FS_HZ))
assert CW["i1"] == int(round(float(CW["end_s"]) * FS_HZ))
assert CW["n_samples"] == CW["i1"] - CW["i0"]
assert (float(CW["end_s"]) - float(CW["start_s"])) * FS_HZ == float(CW["n_samples"])
assert len(EXPECTED["window_raw"]) == len(EXPECTED["window_clean"]) == CW["n_samples"]
assert RAW_W.shape == (CW["n_samples"],) and CLEAN_W.shape == (CW["n_samples"],)
assert np.all(np.isfinite(RAW_W)) and np.all(np.isfinite(CLEAN_W))
assert len(WINDOW_EVENTS) == 2 and len(EXPECTED["full_t2_in_window"]) == 2
print(f"[data] window=[{CW['start_s']:.1f},{CW['end_s']:.1f})s n_samples={CW['n_samples']} fs_hz={S['fs_hz']:.1f} seed={S['seed']} n_window_events={len(WINDOW_EVENTS)} tolerance_s={S['tolerance_s']:.2f} raw_sha256={CW['raw_sha256']} clean_sha256={CW['clean_sha256']} payload_sha256={PAYLOAD_SHA256}")""")

    # ---------------- Section 1 ------------------------------------------
    md(f"""## 1 Introduction and Project Map

### 1.1 Volume role and scope

`toyreg` is a synthetic signal-processing repository with three method modules: denoising (Volume 01), event detection (Volume 02), and event classification (Volume 03). This volume tells the whole story in one sitting: it shows the processing graph verified against `toyreg/pipeline.py`, routes readers to the deep-dive volumes (Table 1.1), states exactly what is executed versus cached in the replay (Table 1.2), and demonstrates a short end-to-end chain whose outputs are consumed downstream. The repository pipeline normally processes the full {sig['duration_s']:.0f} s record on CPU; no external weight files or GPU are required, and the classification stage uses LDA parameters fitted on the T2 training split (event time < 6.0 s) and embedded in this suite. This overview replays only a 2 s excerpt offline.

### 1.2 Navigation

**Table 1.1.** Volume navigation. Relative links open sibling notebooks in the same directory; Colab badges link to the notebooks under `examples/notebooks/` in the public repository. Reading order: enter here, then follow 01 → 02 → 03, or start topic-first at 02 for detection or 03 for classification.

| Volume | Module | Materials | Notebook | Colab |
|---|---|---|---|---|
| 01 (English) | Denoising | full 12 s frozen record + chain excerpt | [`01_denoise.en.ipynb`](01_denoise.en.ipynb) | {colab_badge("01_denoise.en.ipynb")} |
| 01 (中文) | 去噪（双语版） | full 12 s frozen record + chain excerpt | [`01_denoise.zh.ipynb`](01_denoise.zh.ipynb) | {colab_badge("01_denoise.zh.ipynb")} |
| 02 | Event detection | full record + ground-truth events + chain excerpt | [`02_detect.ipynb`](02_detect.ipynb) | {colab_badge("02_detect.ipynb")} |
| 03 | Event classification | full record + T2 detections + truth labels/splits | [`03_classify.ipynb`](03_classify.ipynb) | {colab_badge("03_classify.ipynb")} |

Supporting documents: [fact baseline](../baseline.md) and [style contract](../style-contract.md).

### 1.3 Replay boundary

**Table 1.2.** Replay boundary for the overview chain. "Executed here" means code sliced from the finalized module notebook runs in this notebook on embedded data; "cached input" means an embedded artifact (scalar or fitted parameters) produced upstream is reused with provenance. The full pipeline lives in `toyreg`; this suite is an offline cached replay.

| Stage | Executed here | Cached input | Provenance |
|---|---|---|---|
| Data excerpt | load embedded frozen slice `[7.0, 9.0)` s (samples 7000:9000, 2000 samples) | frozen raw/clean arrays | `frozen_signal.npz` slice `[7000:9000]`; raw SHA-256 `{cw['raw_sha256'][:16]}…` |
| Denoise (01) | `savgol_denoise` slice from Volume 01 on the excerpt (W=15, p=3) | none | slice `toyreg/denoise.py:27-40`; frozen `chain.denoise` |
| Detect (02) | `rms_envelope` + `_peaks_above` slices from Volume 02 on the denoised excerpt | scalar threshold τ = {f6(chain_detect['threshold'])} (full-record T2 adaptive threshold) | slice `toyreg/detect.py`; frozen `chain.detect`; Volume 02 §4.3 explains why the record-level threshold is archived |
| Classify (03) | `extract_event_features` + `predict_lda` slices from Volume 03 on upstream detections | LDA weights `[{f6(lda_model['weights'][0])}, {f6(lda_model['weights'][1])}, {f6(lda_model['weights'][2])}]`, intercept {f6(lda_model['intercept'])} (embedded from the Volume 03 T2 training split) | slice `toyreg/classify.py`; frozen `classify.lda_model` |

The pipeline order was verified against `toyreg/pipeline.py::run_tier_classification` and `classify.build_event_dataset`: denoising runs first; detection consumes the denoised signal; feature extraction consumes both the denoised signal and detected times; classification consumes the extracted features and fitted LDA weights. The denoised signal therefore feeds two downstream consumers, which Figure 1.1 makes explicit rather than drawing a single serial chain. Related methods are those of Savitzky and Golay for local polynomial smoothing (Savitzky & Golay, 1964), SciPy's peak and filtering routines (Virtanen et al., 2020), Fisher's linear discriminant (Fisher, 1936), and NumPy arrays (Harris et al., 2020).""")
    pipeline_fig = r"""# Figure 1.1: true toyreg processing graph and replay boundary.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(9.8, 4.5))
ax.set_xlim(0.0, 13.8)
ax.set_ylim(0.0, 5.25)
ax.axis("off")

def box(x, y, w, h, title, body, edge):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", linewidth=1.6, edgecolor=edge, facecolor="#FFFFFF", zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="top", fontsize=10.0, zorder=3)
    ax.text(x + w / 2, y + h / 2 - 0.34, body, ha="center", va="center", fontsize=8.4, linespacing=1.3, zorder=3)
    return patch

box(0.15, 2.05, 2.35, 1.35, "Frozen excerpt", "x_e[n], [7.0, 9.0) s\n2000 samples", SEMANTIC_COLORS["input"])
denoise_patch = box(3.15, 2.05, 2.55, 1.35, "01 Denoise", "savgol_denoise\nW=15, p=3 (live)", SEMANTIC_COLORS["savgol"])
box(6.55, 3.65, 2.75, 1.35, "02 Detect", "rms_envelope + peaks\nτ cached (full T2)", SEMANTIC_COLORS["adaptive_threshold"])
box(6.55, 0.45, 2.75, 1.35, "03 Features", r"extract_event_features" "\n" r"(live $\hat{x}_e$, $t_k$)", SEMANTIC_COLORS["wavelet_cs"])
box(10.25, 2.05, 3.35, 1.35, "03 Classify", "predict_lda\n(w, b) embedded (T2 train)", SEMANTIC_COLORS["wavelet_cs"])

arrow_kwargs = dict(arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color="#333333", zorder=1)
ax.add_patch(FancyArrowPatch((2.56, 2.72), (3.09, 2.72), **arrow_kwargs))
ax.add_patch(FancyArrowPatch((5.76, 2.72), (6.49, 4.05), **arrow_kwargs))
ax.add_patch(FancyArrowPatch((5.76, 2.45), (6.49, 1.40), **arrow_kwargs))
ax.add_patch(FancyArrowPatch((7.92, 3.59), (7.92, 1.86), **arrow_kwargs))
ax.add_patch(FancyArrowPatch((9.36, 1.12), (10.19, 2.45), **arrow_kwargs))
ax.text(2.83, 2.94, "x_e", ha="center", fontsize=8.5)
xhat_high = ax.text(5.88, 3.58, r"$\hat{x}_e$", ha="right", fontsize=8.5)
xhat_low = ax.text(5.66, 1.62, r"$\hat{x}_e$", ha="right", fontsize=8.5)
ax.text(8.04, 2.72, "t_k", ha="left", va="center", fontsize=8.5)
ax.text(9.58, 1.90, "x_k", ha="center", fontsize=8.5)
ax.text(11.93, 1.78, "labels y_k (A/B)", ha="center", va="top", fontsize=8.5)
ax.text(0.15, 0.16, "Solid boxes: code executed live on the frozen excerpt in this volume; cached artifacts are marked inside the detect and classify boxes.", fontsize=8.5, va="bottom")
assert_no_glyph_warnings(fig)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
denoise_bb = denoise_patch.get_window_extent(renderer)
low_bb = xhat_low.get_window_extent(renderer)
high_bb = xhat_high.get_window_extent(renderer)
clearance = denoise_bb.y0 - low_bb.y1
assert clearance > 2.0, clearance
assert not high_bb.overlaps(denoise_bb)
print(f"[fig_boundary] fig1_1_xhat_e_box_clearance_px={clearance:.1f}")
show_fig(fig)"""
    code("teaching", pipeline_fig)
    md("""**Figure 1.1.** True toyreg processing graph for the overview chain. Solid boxes show stages executed live from slices of the finalized module volumes; cached artifacts are marked inside the detect box (full-record T2 adaptive threshold τ) and the classify box (LDA weights and intercept fitted on the Volume 03 T2 training split and embedded in this suite, with no external weight files or GPU). Arrows show actual data flow: the excerpt $x_e[n]$ is denoised to $\\hat{x}_e[n]$ (written $\\hat{x}_e$ in the box labels); $\\hat{x}_e$ feeds both detection and feature extraction; detected times $t_k$ (denoted $\\hat{t}_k$ in Eq. (1)) feed feature extraction; and the feature vector $\\mathbf{x}_k$ feeds classification to produce labels $\\hat{y}_k$. Reading: the chain is a DAG with a branch at the denoised signal rather than a strictly serial pipeline.""")

    # ---------------- Section 2 ------------------------------------------
    section_2_1_md = f"""## 2 End-to-End Chain Replay on a Short Excerpt

### 2.1 Chain definition and hand-off contracts

On the excerpt $x_e[n] = x[i_0 + n]$ ($i_0={cw['i0']}$, $N_w={cw['n_samples']}$, `[7.0, 9.0)` s, samples 7000:9000) the chain is defined by Eq. (1): window-local denoising produces $\\hat{{x}}_e$; envelope peak picking with the archived full-record T2 threshold produces detected times $\\hat{{t}}_k$; features $\\mathbf{{x}}_k$ are computed from $\\hat{{x}}_e$ at $\\hat{{t}}_k$; and embedded T2 LDA parameters $(\\mathbf{{w}}, b)$ produce labels $\\hat{{y}}_k$.

$$\\hat{{x}}_e = D_\\theta(x_e), \\qquad \\hat{{t}} = G_{{\\tau}}(\\hat{{x}}_e), \\qquad \\mathbf{{x}}_k = F(\\hat{{x}}_e, \\hat{{t}}_k), \\qquad \\hat{{y}}_k = \\mathbb{{1}}\\!\\left[\\mathbf{{w}}^\\top \\mathbf{{x}}_k + b > 0\\right].\\tag{{1}}$$

Two design choices follow the replay boundary of Table 1.2. First, the adaptive threshold is a record-level statistic in `toyreg` (median and MAD over the recording); the overview reuses the archived full-record T2 scalar $\\tau={f6(chain_detect['threshold'])}$ instead of re-estimating it on 2 s of data — Volume 02 §4.3 reports that the naive window-local estimate gives $\\tau={f6(chain_detect['window_local_threshold_diagnostic']['threshold'])}$ and two false positives (F1 {f6(chain_detect['window_local_threshold_diagnostic']['f1'])}). Second, the LDA model parameters are embedded from the Volume 03 training split (event time < 6.0 s), while features and decision scores are computed live from the upstream chain outputs.

> **Erratum inheritance.** The adaptive-threshold function in Volume 02 has a stale docstring (mean plus standard deviations) while its code computes median plus scaled MAD (Volume 02 §2.3). This volume reuses the archived scalar threshold from that code path and does not edit the slice; code is authoritative.

Table 2.1 states the runtime contract and assertion at every hand-off. Equality claims below name the compared fields: detected times and metrics, feature rows (with dimension 3), decision scores, predicted labels, and accuracy — not whole-object equality.

**Table 2.1.** Chain hand-off contracts and assertions (fields actually compared by the runtime cells). Stage outputs are consumed by the next stage, not merely compared to archives.

| Stage | Input contract | Output contract | Runtime assertion |
|---|---|---|---|
| Denoise | `[7.0, 9.0)` raw excerpt (samples 7000:9000), shape (2000,), float64, finite, frozen-input SHA-256 `{cw['raw_sha256'][:16]}…` | forward `den_w`, shape (2000,), finite; SNR {f6(chain_denoise['snr_noisy_db'])} → {f6(chain_denoise['snr_denoised_db'])} dB; ΔSNR {f6(chain_denoise['snr_improvement_db'])} dB; same-run SHA-256 printed | length/shape and finiteness checked; SNR fields within 1e-9 of frozen `chain.denoise`; same-run hash printed, not compared with frozen snapshot |
| Detect | live `den_w`; cached threshold from `cached_artifacts.threshold_full_t2`; envelope window 0.05 s; min distance 0.25 s | envelope shape (2000,); detections `[{chain_detect['detected_s'][0]:.3f}, {chain_detect['detected_s'][1]:.3f}]` s; truth `[7.35, 8.25]` s; TP 2, FP 0, FN 0; P/R/F1 = {f6(chain_detect['f1'])}; `n_truth=2`, `n_detected=2`; errors `[{live_errors[0]:.6f}, {live_errors[1]:.6f}]` s | threshold equals frozen `chain.detect.threshold`; lengths checked before elementwise comparison; truth/detection times within 1e-12; counts sum-consistent and equal; P/R/F1 within 1e-9; summary `errors_s` compared elementwise with matched per-event errors in detection order within 1e-9; times equal in-window full T2 detections within 1e-12 s |
| Classify | live `den_w` + detection times; embedded LDA weights/intercept from `cached_artifacts` | `n_events=2`; features per event, dimension 3; scores `[{replay_scores[0]:.6f}, {replay_scores[1]:.6f}]`; labels `{replay_pred_labels}`; accuracy {f6(accuracy)} | lengths and feature dimensions checked before comparison; times/classes equal; top-level summary `features` and `scores` compared elementwise with per-event live recomputation (≤1e-12 / ≤1e-9); labels equal; accuracy consistent |

The runtime code separates two assertion groups by name: `[frozen_check]` verifies single-volume frozen-payload consistency (lengths, dimensions, count sums, cached-artifact consistency), and `[cross_volume]` verifies the chain outputs against the exact `CHAIN` field lists of Volumes 01–03.

### 2.2 Source slices

The function slices below are extracted from the finalized module notebooks by function content (AST) at build time and verified identical to the repository source; hashes are recorded in the appendix. Sources are organized by consuming volume."""

    md(section_2_1_md)
    slice_block("array_sha256")
    slice_block("snr_db")
    slice_block("snr_improvement_db")
    slice_block("savgol_denoise")
    slice_block("rms_envelope")
    slice_block("_peaks_above")
    slice_block("match_detections")
    slice_block("detection_metrics")
    slice_block("extract_event_features")
    slice_block("predict_lda")

    md("""### 2.3 Chain execution and hand-off contracts

The next three cells execute the chain stages in order, printing the input/output contract fields at each hand-off. Each cell asserts its outputs against frozen expectations shared with the module volumes; arrays flow directly from one cell to the next. The frozen-input hashes of the embedded raw/clean excerpt are checked strictly; recomputed stage metrics are asserted with numerical tolerances, and derived array hashes are computed only within the same run.""")
    stage1 = """\
# Stage 1 (Denoise): consumes the raw excerpt and produces den_w.
assert array_sha256(RAW_W) == CW["raw_sha256"]
assert array_sha256(CLEAN_W) == CW["clean_sha256"]
assert RAW_W.shape == (CW["n_samples"],) and CLEAN_W.shape == (CW["n_samples"],)
den_w = savgol_denoise(RAW_W, window=15, polyorder=3)
snr_before = snr_db(RAW_W, CLEAN_W)
snr_after = snr_db(den_w, CLEAN_W)
snr_imp = snr_improvement_db(den_w, RAW_W, CLEAN_W)
expected_denoise = EXPECTED["chain_denoise"]
assert den_w.shape == RAW_W.shape and np.all(np.isfinite(den_w))
assert abs(snr_before - expected_denoise["snr_noisy_db"]) < 1e-9
assert abs(snr_after - expected_denoise["snr_denoised_db"]) < 1e-9
assert abs(snr_imp - expected_denoise["snr_improvement_db"]) < 1e-9
den_w_hash = array_sha256(den_w)
print(f"[stage 1] denoise input_shape={RAW_W.shape} output_shape={den_w.shape} dtype={den_w.dtype} finite=True snr_noisy_db={snr_before:.6f} snr_denoised_db={snr_after:.6f} snr_improvement_db={snr_imp:.6f} denoised_sha256_same_run={den_w_hash}")
print("[frozen_check] denoise_fields_match_frozen=True compared=snr_noisy_db,snr_denoised_db,snr_improvement_db")"""
    code("teaching", stage1)
    stage2 = """\
# Stage 2 (Detect): consumes den_w from Stage 1; uses the cached full-record T2 threshold.
threshold_w = float(CACHED["threshold_full_t2"])
assert CACHED["threshold_source"] == "full_record_T2"
expected_detect = EXPECTED["chain_detect"]
assert abs(threshold_w - expected_detect["threshold"]) < 1e-12
env_w = rms_envelope(den_w, fs_hz=FS_HZ, smooth_s=0.05)
local_times = _peaks_above(env_w, threshold_w, FS_HZ, 0.25)
det_times = local_times + CW["start_s"]
truth_times = [e["time_s"] for e in WINDOW_EVENTS]
det_info = detection_metrics(det_times, truth_times, float(S["tolerance_s"]))
assert env_w.shape == den_w.shape and np.all(np.isfinite(env_w))
assert len(WINDOW_EVENTS) == len(truth_times) == expected_detect["n_truth"] == len(expected_detect["truth_s"]) == 2
assert len(det_times) == expected_detect["n_detected"] == len(expected_detect["detected_s"]) == 2
assert len(truth_times) == len(expected_detect["truth_s"]) == 2
assert_close_sequence(truth_times, expected_detect["truth_s"], atol=1e-12, label="detect.truth_s")
assert len(det_times) == len(expected_detect["detected_s"]) == 2
assert_close_sequence(det_times, expected_detect["detected_s"], atol=1e-12, label="detect.detected_s")
assert len(EXPECTED["full_t2_in_window"]) == len(det_times) == 2
assert_close_sequence(det_times, EXPECTED["full_t2_in_window"], atol=1e-12, label="detect.full_t2_in_window")
assert det_info["n_truth"] == expected_detect["n_truth"] and det_info["n_detected"] == expected_detect["n_detected"]
assert det_info["tp"] + det_info["fp"] == det_info["n_detected"]
assert det_info["tp"] + det_info["fn"] == det_info["n_truth"]
assert det_info["tp"] == expected_detect["tp"] and det_info["fp"] == expected_detect["fp"] and det_info["fn"] == expected_detect["fn"]
assert abs(det_info["precision"] - expected_detect["precision"]) < 1e-9
assert abs(det_info["recall"] - expected_detect["recall"]) < 1e-9
assert abs(det_info["f1"] - expected_detect["f1"]) < 1e-9
assert len(det_info["pairs"]) == det_info["tp"]
pair_errors = {int(i): float(err) for i, j, err in det_info["pairs"]}
assert set(pair_errors) == set(range(len(det_times)))
live_errors = [pair_errors[i] for i in range(len(det_times))]
assert len(expected_detect["errors_s"]) == len(live_errors) == 2
assert_close_sequence(expected_detect["errors_s"], live_errors, atol=1e-9, label="detect.errors_s")
print(f"[stage 2] detect input_shape={den_w.shape} threshold={threshold_w:.6f} n_truth={det_info['n_truth']} n_detected={det_info['n_detected']} tp={det_info['tp']} fp={det_info['fp']} fn={det_info['fn']} precision={det_info['precision']:.6f} recall={det_info['recall']:.6f} f1={det_info['f1']:.6f} detections_s={[round(float(t), 6) for t in det_times]} truth_s={[round(float(t), 2) for t in truth_times]}")
print("[frozen_check] detect_fields_match_frozen=True compared=threshold,n_truth,n_detected,tp,fp,fn,precision,recall,f1,detections_s,truth_s,errors_s")"""
    code("teaching", stage2)
    stage3 = """\
# Stage 3 (Classify): consumes den_w from Stage 1 and det_times from Stage 2; embedded T2 LDA parameters.
weights = np.asarray(CACHED["lda_weights"], dtype=float)
intercept = float(CACHED["lda_intercept"])
lda = EXPECTED["lda_model"]
assert len(weights) == 3 and len(lda["weights"]) == 3
assert_close_sequence(weights, lda["weights"], atol=1e-12, label="classify.lda_weights")
assert abs(intercept - float(lda["intercept"])) < 1e-12
expected_classify = EXPECTED["chain_classify"]
assert len(expected_classify["events"]) == len(expected_classify["times_s"]) == len(expected_classify["true_labels"]) == len(expected_classify["pred_labels"]) == len(expected_classify["scores"]) == len(expected_classify["features"]) == expected_classify["n_events"] == 2
assert all(len(row) == 3 for row in expected_classify["features"])
match = match_detections(det_times, truth_times, float(S["tolerance_s"]))
stage3_rows = []
for det_index in sorted(range(len(det_times)), key=lambda k: det_times[k]):
    truth_local = None
    for i, j, err in match["pairs"]:
        if i == det_index:
            truth_local = j
    assert truth_local is not None
    event = WINDOW_EVENTS[truth_local]
    feats = extract_event_features(den_w, float(det_times[det_index]) - CW["start_s"], fs_hz=FS_HZ, half_window_s=0.12, band_hz=(5.0, 80.0), high_cutoff_hz=30.0)
    assert len(feats) == 3
    score = float(np.dot(weights, np.asarray(feats, dtype=float)) + intercept)
    pred = int(predict_lda([feats], weights, intercept)[0])
    stage3_rows.append({"time_s": float(det_times[det_index]), "truth_time_s": float(event["time_s"]), "truth_cls": event["cls"], "features": [float(v) for v in feats], "score": score, "pred_label": pred, "pred_cls": "A" if pred == 0 else "B"})
assert len(stage3_rows) == expected_classify["n_events"] == len(expected_classify["events"]) == 2
assert len(match["pairs"]) == len(stage3_rows)
for got, expected in zip(stage3_rows, expected_classify["events"]):
    assert abs(got["time_s"] - expected["time_s"]) < 1e-12
    assert abs(got["truth_time_s"] - expected["truth_time_s"]) < 1e-12
    assert got["truth_cls"] == expected["truth_cls"]
    assert got["pred_cls"] == expected["pred_cls"]
    assert len(got["features"]) == len(expected["features"]) == 3
    assert abs(got["score"] - expected["score"]) < 1e-9
    assert_close_sequence(got["features"], expected["features"], atol=1e-12, label="stage3.features")
accuracy = sum(1 for row in stage3_rows if row["truth_cls"] == row["pred_cls"]) / len(stage3_rows)
assert abs(accuracy - expected_classify["accuracy"]) < 1e-9
assert_equal_sequence([row["truth_cls"] for row in stage3_rows], expected_classify["true_labels"], "stage3.true_labels")
assert_equal_sequence([row["pred_cls"] for row in stage3_rows], expected_classify["pred_labels"], "stage3.pred_labels")
live_scores = [row["score"] for row in stage3_rows]
live_features = [row["features"] for row in stage3_rows]
live_times = [row["time_s"] for row in stage3_rows]
assert len(expected_classify["scores"]) == len(live_scores) == 2
assert_close_sequence(expected_classify["scores"], live_scores, atol=1e-9, label="stage3.scores")
assert len(expected_classify["features"]) == len(live_features) == 2
for exp_row, got_row in zip(expected_classify["features"], live_features):
    assert len(exp_row) == len(got_row) == 3
    assert_close_sequence(exp_row, got_row, atol=1e-12, label="stage3.features")
assert len(expected_classify["times_s"]) == len(live_times) == 2
assert_close_sequence(expected_classify["times_s"], live_times, atol=1e-12, label="stage3.times_s")
for row in stage3_rows:
    print(f"[stage 3] classify event truth_time_s={row['truth_time_s']:.2f} detected_time_s={row['time_s']:.3f} truth_cls={row['truth_cls']} features={[round(v, 6) for v in row['features']]} score={row['score']:.6f} pred_cls={row['pred_cls']}")
print(f"[stage 3] classify n_events={len(stage3_rows)} accuracy={accuracy:.6f} cached_lda_source={CACHED['lda_source']}")
print("[frozen_check] classify_fields_match_frozen=True compared=n_events,times_s,true_labels,pred_labels,accuracy,features,scores")"""
    code("teaching", stage3)
    frozen_check_cell = """\
# Frozen-expectation consistency checks (single-volume payload; separate from cross-volume assertions).
e1 = EXPECTED["chain_denoise"]
e2 = EXPECTED["chain_detect"]
e3 = EXPECTED["chain_classify"]
assert e1["method"] == "savgol"
assert e1["config"]["savgol_window"] == 15 and e1["config"]["savgol_polyorder"] == 3
assert len(e1["config"]) >= 1 and isinstance(e1["snr_noisy_db"], float)
assert e2["tier"] == "T2" and e2["threshold_source"] == "full-record tier T2 adaptive threshold"
assert e2["n_truth"] == len(e2["truth_s"]) == e2["tp"] + e2["fn"] == 2
assert e2["n_detected"] == len(e2["detected_s"]) == e2["tp"] + e2["fp"] == 2
assert len(e2["errors_s"]) == e2["tp"] == 2 and all(0.0 <= err <= S["tolerance_s"] for err in e2["errors_s"])
assert len(e2["errors_s"]) == len(live_errors) == 2
assert_close_sequence(e2["errors_s"], live_errors, atol=1e-9, label="frozen.errors_s")
assert e3["n_events"] == len(e3["times_s"]) == len(e3["true_labels"]) == len(e3["pred_labels"]) == len(e3["scores"]) == len(e3["features"]) == len(e3["events"]) == 2
assert all(len(row) == 3 for row in e3["features"])
assert all(len(ev["features"]) == 3 for ev in e3["events"])
assert len(e3["true_labels"]) == len(e3["pred_labels"])
assert CACHED["threshold_full_t2"] == e2["threshold"]
assert len(CACHED["lda_weights"]) == len(EXPECTED["lda_model"]["weights"]) == len(e3["lda_weights"]) == 3, "chain.lda_weights_length"
assert_close_sequence(CACHED["lda_weights"], EXPECTED["lda_model"]["weights"], atol=1e-12, label="cached.lda_weights")
assert_close_sequence(e3["lda_weights"], EXPECTED["lda_model"]["weights"], atol=1e-12, label="chain.lda_weights_copy")
assert abs(CACHED["lda_intercept"] - EXPECTED["lda_model"]["intercept"]) < 1e-12, "cached.lda_intercept"
assert abs(float(e3["lda_intercept"]) - float(EXPECTED["lda_model"]["intercept"])) < 1e-12, "chain.lda_intercept_copy"
assert abs(accuracy - sum(1 for a, b in zip(e3["true_labels"], e3["pred_labels"]) if a == b) / e3["n_events"]) < 1e-9
assert len(e3["scores"]) == len(live_scores) == 2
assert_close_sequence(e3["scores"], live_scores, atol=1e-9, label="frozen.scores")
assert len(e3["features"]) == len(live_features) == 2
for exp_row, got_row in zip(e3["features"], live_features):
    assert len(exp_row) == len(got_row) == 3
    assert_close_sequence(exp_row, got_row, atol=1e-12, label="frozen.features")
assert len(e3["scores"]) == len(e3["events"]) == 2
for exp_top, exp_ev in zip(e3["scores"], e3["events"]):
    assert abs(float(exp_top) - exp_ev["score"]) < 1e-9
assert len(e3["features"]) == len(e3["events"]) == 2
for exp_top, exp_ev in zip(e3["features"], e3["events"]):
    assert len(exp_top) == len(exp_ev["features"]) == 3
    assert_close_sequence(exp_top, exp_ev["features"], atol=1e-12, label="frozen.features.events")
print("[frozen_check] frozen_expectations_consistent=True checked=lengths,dimensions,count_sums,cached_artifacts,elementwise_errors_features_scores")"""
    code("teaching", frozen_check_cell)
    cross_volume_cell = """\
# Cross-volume chain assertions against the explicit CHAIN field lists of Volumes 01-03.
VOLUME_01_FIELDS = ["window", "n_samples", "method", "snr_noisy_db", "snr_denoised_db", "snr_improvement_db"]
VOLUME_02_FIELDS = ["window", "tier", "threshold_source", "threshold", "n_truth", "n_detected", "tp", "fp", "fn", "precision", "recall", "f1", "detections_s", "truth_s"]
VOLUME_03_FIELDS = ["window", "n_events", "times_s", "true_labels", "pred_labels", "accuracy"]
assert float(CW["start_s"]) == 7.0 and float(CW["end_s"]) == 9.0
assert CW["i0"] == 7000 and CW["i1"] == 9000 and CW["n_samples"] == 2000
assert CW["i0"] == int(round(float(CW["start_s"]) * FS_HZ))
assert CW["i1"] == int(round(float(CW["end_s"]) * FS_HZ))
assert CW["n_samples"] == CW["i1"] - CW["i0"]
assert (float(CW["end_s"]) - float(CW["start_s"])) * FS_HZ == float(CW["n_samples"])
window_str = f"[{CW['start_s']:.1f},{CW['end_s']:.1f})s"
assert window_str == "[7.0,9.0)s"
actual_01 = {
    "window": window_str,
    "n_samples": str(CW["n_samples"]),
    "method": "savgol(15,3)",
    "snr_noisy_db": f"{snr_before:.6f}",
    "snr_denoised_db": f"{snr_after:.6f}",
    "snr_improvement_db": f"{snr_imp:.6f}",
}
actual_02 = {
    "window": window_str,
    "tier": "T2",
    "threshold_source": CACHED["threshold_source"],
    "threshold": f"{threshold_w:.6f}",
    "n_truth": str(det_info["n_truth"]),
    "n_detected": str(det_info["n_detected"]),
    "tp": str(det_info["tp"]),
    "fp": str(det_info["fp"]),
    "fn": str(det_info["fn"]),
    "precision": f"{det_info['precision']:.6f}",
    "recall": f"{det_info['recall']:.6f}",
    "f1": f"{det_info['f1']:.6f}",
    "detections_s": f"[{det_times[0]:.6f}, {det_times[1]:.6f}]",
    "truth_s": f"[{truth_times[0]:.2f}, {truth_times[1]:.2f}]",
}
actual_03 = {
    "window": window_str,
    "n_events": str(len(stage3_rows)),
    "times_s": f"[{stage3_rows[0]['time_s']:.6f}, {stage3_rows[1]['time_s']:.6f}]",
    "true_labels": str([row["truth_cls"] for row in stage3_rows]),
    "pred_labels": str([row["pred_cls"] for row in stage3_rows]),
    "accuracy": f"{accuracy:.6f}",
}
assert list(actual_01) == VOLUME_01_FIELDS
assert list(actual_02) == VOLUME_02_FIELDS
assert list(actual_03) == VOLUME_03_FIELDS
expected_01 = {
    "window": window_str, "n_samples": "2000", "method": "savgol(15,3)",
    "snr_noisy_db": f"{e1['snr_noisy_db']:.6f}",
    "snr_denoised_db": f"{e1['snr_denoised_db']:.6f}",
    "snr_improvement_db": f"{e1['snr_improvement_db']:.6f}",
}
expected_02 = {
    "window": window_str, "tier": "T2", "threshold_source": "full_record_T2",
    "threshold": f"{e2['threshold']:.6f}", "n_truth": str(e2["n_truth"]),
    "n_detected": str(e2["n_detected"]), "tp": str(e2["tp"]), "fp": str(e2["fp"]),
    "fn": str(e2["fn"]), "precision": f"{e2['precision']:.6f}",
    "recall": f"{e2['recall']:.6f}", "f1": f"{e2['f1']:.6f}",
    "detections_s": f"[{e2['detected_s'][0]:.6f}, {e2['detected_s'][1]:.6f}]",
    "truth_s": f"[{e2['truth_s'][0]:.2f}, {e2['truth_s'][1]:.2f}]",
}
expected_03 = {
    "window": window_str, "n_events": str(e3["n_events"]),
    "times_s": f"[{e3['times_s'][0]:.6f}, {e3['times_s'][1]:.6f}]",
    "true_labels": str(e3["true_labels"]), "pred_labels": str(e3["pred_labels"]),
    "accuracy": f"{e3['accuracy']:.6f}",
}
for name, fields, actual, expected in (
    ("01", VOLUME_01_FIELDS, actual_01, expected_01),
    ("02", VOLUME_02_FIELDS, actual_02, expected_02),
    ("03", VOLUME_03_FIELDS, actual_03, expected_03),
):
    assert len(fields) == len(actual) == len(expected)
    for field in fields:
        assert actual[field] == expected[field], (name, field, actual[field], expected[field])
assert actual_01["window"] == actual_02["window"] == actual_03["window"] == "[7.0,9.0)s"
assert actual_02["detections_s"] == actual_03["times_s"]
assert actual_02["n_detected"] == actual_03["n_events"] == "2"
assert actual_03["true_labels"] == "['B', 'A']" and actual_03["pred_labels"] == "['B', 'A']"
print("[cross_volume] compared_fields_01=" + ",".join(VOLUME_01_FIELDS))
print("[cross_volume] compared_fields_02=" + ",".join(VOLUME_02_FIELDS))
print("[cross_volume] compared_fields_03=" + ",".join(VOLUME_03_FIELDS))
print("[cross_volume] common_window=[7.0,9.0)s cross_volume_chain_match=True")
print(f"CHAIN 00 chain: window={window_str} n_samples={CW['n_samples']} method=savgol(15,3) snr_noisy_db={snr_before:.6f} snr_denoised_db={snr_after:.6f} snr_improvement_db={snr_imp:.6f} tier=T2 threshold_source=full_record_T2 threshold={threshold_w:.6f} n_truth={det_info['n_truth']} n_detected={det_info['n_detected']} n_events={len(stage3_rows)} tp={det_info['tp']} fp={det_info['fp']} fn={det_info['fn']} precision={det_info['precision']:.6f} recall={det_info['recall']:.6f} f1={det_info['f1']:.6f} detections_s=[{det_times[0]:.6f}, {det_times[1]:.6f}] truth_s=[{truth_times[0]:.2f}, {truth_times[1]:.2f}] times_s=[{stage3_rows[0]['time_s']:.6f}, {stage3_rows[1]['time_s']:.6f}] true_labels={[row['truth_cls'] for row in stage3_rows]} pred_labels={[row['pred_cls'] for row in stage3_rows]} accuracy={accuracy:.6f}")"""
    code("teaching", cross_volume_cell)
    md("""The chain cells print `[stage 1]`, `[stage 2]`, and `[stage 3]` contract lines showing shapes, thresholds, times, features, scores, and labels. A dedicated `[frozen_check]` cell verifies single-volume frozen-payload consistency (lengths, feature dimensions, count sums, and cached-artifact agreement), and a separate `[cross_volume]` cell compares the chain outputs with the exact `CHAIN` field lists of Volumes 01–03, prints the common-window check, and emits the standardized `CHAIN 00` line (including `n_events` and the shared window `[7.0,9.0)s`). The repository-side checker `examples/check_chain.py` independently parses the saved `CHAIN` lines from all four volumes and compares the common window and every shared field; Figure 2.1 plots the same excerpt with the live detections and predicted labels.""")

    chain_fig = """\
# Figure 2.1: chain excerpt signals, truth events, detections, and predicted labels.
t_w = CW["start_s"] + np.arange(CW["n_samples"]) / FS_HZ
y_abs = float(max(np.max(np.abs(RAW_W)), np.max(np.abs(CLEAN_W)), np.max(np.abs(den_w)))) * 1.06
fig, ax = plt.subplots(figsize=(9.0, 4.1))
ax.plot(t_w, RAW_W, color=SEMANTIC_COLORS["noisy"], linestyle=":", linewidth=0.9, label="Noisy excerpt")
ax.plot(t_w, CLEAN_W, color=SEMANTIC_COLORS["clean"], linestyle="-", linewidth=1.0, label="Clean reference")
ax.plot(t_w, den_w, color=SEMANTIC_COLORS["savgol"], linestyle="-", linewidth=1.6, label="Denoised (live, SavGol 15/3)")
det_idx = np.round((np.asarray(det_times) - CW["start_s"]) * FS_HZ).astype(int)
ax.plot(det_times, den_w[det_idx], linestyle="none", marker="o", markersize=7.5, markerfacecolor=SEMANTIC_COLORS["true_positive"], markeredgecolor="#000000", label="Live T2 detections", zorder=4)
for event in WINDOW_EVENTS:
    ax.axvline(event["time_s"], color=SEMANTIC_COLORS["truth"], linestyle="--", linewidth=1.0)
    ax.text(event["time_s"] + 0.025, 0.88 * y_abs, f"truth {event['cls']} ({event['time_s']:.2f} s)", fontsize=8, va="top")
for row in stage3_rows:
    ax.text(row["time_s"] - 0.07, -0.86 * y_abs, f"det {row['time_s']:.3f} s\\npred {row['pred_cls']}", fontsize=8, ha="right", va="bottom")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (a.u.)")
ax.set_xlim(CW["start_s"], CW["end_s"])
ax.set_ylim(-y_abs, y_abs)
finish_ax(ax, grid_axis="both")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, frameon=False, fontsize=8)
assert_no_glyph_warnings(fig)
show_fig(fig)"""
    code("teaching", chain_fig)
    md("""**Figure 2.1.** End-to-end chain replay on the `[7.0, 9.0)` s excerpt. Gray dotted line: embedded raw excerpt; black solid line: clean reference; blue solid line: live window-local Savitzky–Golay output; blue circles: live detections from the RMS envelope with the archived T2 threshold; black dashed vertical lines and top text: true events B (7.35 s) and A (8.25 s); bottom annotations: detected times and live predicted labels. Reading: the live denoised signal drives both detection and feature extraction, and both detections match truth and receive the correct class.""")

    # ---------------- Section 3 ------------------------------------------
    md(f"""## 3 Experimental Setup

### 3.1 Data and provenance

All volumes share one frozen synthetic record: 12 s at 1 kHz (seed `{sig['seed']}`), four low-frequency baseline tones, additive white Gaussian noise (σ = {sig['noise_sigma']:.2f}), and 16 Gaussian-envelope burst events (8 train events below 6.0 s, 8 test events from 6.0 s onward). This overview embeds only the `[7.0, 9.0)` excerpt (samples 7000:9000, 2000 samples; two events: 7.35 s class B and 8.25 s class A) from `frozen_signal.npz` (npz SHA-256 `{frozen['npz_sha256']}`); raw excerpt SHA-256 `{cw['raw_sha256']}`, clean excerpt SHA-256 `{cw['clean_sha256']}`. The full pipeline lives in `toyreg`; this suite is an offline replay of frozen data and deterministic code. Evidence tier: exploratory synthetic; no external weight files or GPU are involved — the LDA parameters in `cached_artifacts` are embedded and were fitted on the Volume 03 T2 training split.

### 3.2 Replay protocol

- **Chain excerpt**: `[7.0, 9.0)` s (samples 7000:9000), 2000 samples, two events; window-local denoising (local Savitzky–Golay) and live envelope/peak picking with the archived full-record T2 threshold (record-level statistic); live features and predictions with embedded T2 LDA parameters. Chain numbers are a distinct protocol from the full-record tables of Volumes 01–03 and are never merged with them.
- **Compact tier matrix**: taken from the frozen full-record results of Volumes 01–03 (`frozen_results.json`): detection metrics over all 16 events at ±{tolerance:.2f} s tolerance; classification test accuracy conditional on each tier's matched detections with per-tier test counts 8, 7, and 8 (T1 misses one test event). These are separate protocols and are not pooled.
- **Verified equality scope**: `[frozen_check]` verifies single-volume lengths, dimensions, count sums, and cached-artifact agreement; `[cross_volume]` compares the explicit field lists (`VOLUME_01_FIELDS`, `VOLUME_02_FIELDS`, `VOLUME_03_FIELDS`) and common window against the shared frozen expectations, not whole objects. Frozen inputs are strictly hash-checked; recomputed metrics are asserted with numerical tolerances, and recomputed array hashes are used only within the same run.
- **Build order**: this volume is built last and extracts its function slices from the finalized module notebooks by function content; re-extraction and rebuild are required whenever a module volume changes.

### 3.3 Hyperparameters and configuration layers

**Table 3.1.** Five configuration layers relevant to the overview chain: function default parameters, library default execution path, research execution path, controlled variants / cached artifacts, and diagnostic experiments. The opt-in experimental denoiser (`config.py:76-81`, wavelet + cycle spinning with 8 shifts) and the window-local threshold re-estimation are distinct items: the former is a controlled experimental variant, while the latter is a diagnostic experiment not used by the chain.

| Layer | Relevant settings | Description | Evidence |
|---|---|---|---|
| Function default parameters | `moving_average` W=5; `savgol_denoise` W=11, p=2; `fixed_threshold_detect` threshold 0.9; `adaptive_threshold_detect` mad_k=1.5; `extract_event_features` half_window_s=0.10 s; `build_event_dataset` half_window_s=0.12 s | direct calls without overrides | `denoise.py:6,27`; `detect.py:32-33,50-51`; `classify.py:10-11,97-99` |
| Library default execution path (`LIBRARY_DEFAULT_CONFIG`) | denoise `moving_average` W=5; detect `fixed` 0.9; classify half-window 0.10 s | ordinary user default configuration | `config.py:28-50` |
| Research execution path (`RESEARCH_CONFIG`) | denoise `savgol` W=15, p=3; detect `adaptive` k=1.5; classify half-window 0.12 s | configuration used for frozen results and tier T2 | `config.py:52-74` |
| Controlled variants / cached artifacts | T0 raw + fixed; T1 SavGol + fixed; T2 SavGol + adaptive; controlled raw + adaptive variant; opt-in experimental wavelet + cycle spinning (8 shifts, `config.py:76-81`); embedded chain artifacts: archived full-record T2 threshold τ = {f6(threshold_w)} and T2 LDA weights w = [{f6(lda_model['weights'][0])}, {f6(lda_model['weights'][1])}, {f6(lda_model['weights'][2])}], b = {f6(lda_model['intercept'])} | historical tiers, controlled ablations, and embedded replay artifacts; experimental variant belongs to no default or research execution path | `config.py:76-81,83-122`; `frozen_results.json` |
| Diagnostic experiments | window-local threshold re-estimation on the 2 s excerpt: τ = {f6(chain_detect['window_local_threshold_diagnostic']['threshold'])}, 4 detections, 2 false positives, F1 {f6(chain_detect['window_local_threshold_diagnostic']['f1'])} | diagnostic only; not used by the chain and not part of any configuration | `frozen_results.json::chain.detect` |

### 3.4 Environment, cross-platform, and Colab instructions

- **Dependency matrix (tested versions)**: Python 3.11.15; NumPy 2.2.6; SciPy 1.17.1; Matplotlib 3.11.2; nbformat 5.11.1; nbclient 0.11.0; ipykernel 7.4.0. Minimum requirements: Python ≥ 3.10, NumPy ≥ 1.26, SciPy ≥ 1.11, Matplotlib ≥ 3.8; no extra pip dependencies.
- **macOS**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; CPU default.
- **Windows**: `py -3.11 -m venv .venv`, activate, then `pip install numpy scipy matplotlib` (PyPI prebuilt CPU wheels; CUDA not required).
- **Linux**: `python3 -m venv .venv && source .venv/bin/activate && pip install numpy scipy matplotlib`; if CJK fonts are needed by the shared style helper, run `sudo apt-get install fonts-noto-cjk` (or install `fonts-wqy-microhei`).
- **Colab**: the first code cell is a guard that installs `fonts-noto-cjk` only when `google.colab` is present; no extra Python packages are required; runs stay offline.
- **Verification boundaries**: fully rebuilt and re-run on macOS (Python 3.11.15, CPU); Windows/Linux/Colab are guaranteed by static audit (`scripts/audit_notebook.py`, 0 hits), portable patterns, and the instructions above, not by on-device testing.""")

    # ---------------- Section 4 ------------------------------------------
    best_precision = max(tier_summary[t]["detection"]["precision"] for t in ("T0", "T1", "T2"))
    best_recall = max(tier_summary[t]["detection"]["recall"] for t in ("T0", "T1", "T2"))
    best_f1 = max(tier_summary[t]["detection"]["f1"] for t in ("T0", "T1", "T2"))
    best_acc = max(tier_summary[t]["classify"]["test_accuracy"] for t in ("T0", "T1", "T2"))

    def mark(value: float, best: float) -> str:
        text = f6(value)
        return f"**{text}**" if abs(value - best) < 1e-12 else text

    def matrix_row(tier: str, denoise: str, rule: str, note: str) -> str:
        d = tier_summary[tier]["detection"]
        c = tier_summary[tier]["classify"]
        return (f"| {tier} | {denoise} | {rule} | {f6(tier_summary[tier]['threshold'])} | "
                f"{mark(d['precision'], best_precision)} | {mark(d['recall'], best_recall)} | "
                f"{mark(d['f1'], best_f1)} | {mark(c['test_accuracy'], best_acc)} "
                f"(n={c['test_count']}) | {note} |")

    matrix_rows = "\n".join([
        matrix_row("T0", "none (raw)", "fixed 0.9",
                   "raw direct detection; 3 unmatched FPs excluded from classification"),
        matrix_row("T1", "SavGol 15/3", "fixed 0.9",
                   "denoised, fixed threshold; one test event missed"),
        matrix_row("T2", "SavGol 15/3", "adaptive k=1.5",
                   "recommended tier; all 16 events matched"),
    ])
    md(f"""## 4 Results

### 4.1 Compact historical-tier matrix (T0–T2)

Table 4.1 summarizes the frozen full-record results across tiers. Detection columns use 16 ground-truth events at ±{tolerance:.2f} s tolerance; the classification column is **conditional** on each tier's matched detections and shows the per-tier test count, because the matched test subsets differ (T0: 8 matched test events plus 3 unmatched false positives excluded; T1: 7 matched test events because one is missed; T2: 8 matched test events). The last row is the recommended tier.

**Table 4.1.** Compact T0–T2 matrix from frozen full-record results (Volumes 01–03). Detection metrics: 16 events, ±{tolerance:.2f} s tolerance. Classification: conditional on each tier's matched detections, separate protocols, never pooled. Bold marks the best value per metric column (higher is better; ties bolded).

| Tier | Denoise front-end | Detection rule | $\\tau$ | Detect precision | Detect recall | Detect F1 | Conditional test accuracy (n) | Note |
|---|---|---|---|---|---|---|---|---|
{matrix_rows}""")
    matrix_cell = """\
# Verify compact tier matrix invariants and per-value agreement with the recomputed reference.
tiers = EXPECTED["tier_summary"]
tier_ref = EXPECTED["tier_matrix_reference"]
assert abs(tiers["T0"]["denoise_imp_db"] - 0.0) < 1e-12
assert abs(tiers["T1"]["denoise_imp_db"] - tiers["T2"]["denoise_imp_db"]) < 1e-12
assert tiers["T0"]["detection"]["f1"] < tiers["T1"]["detection"]["f1"] < tiers["T2"]["detection"]["f1"]
assert tiers["T1"]["classify"]["test_count"] == 7
assert tiers["T0"]["classify"]["test_count"] == 8 and tiers["T2"]["classify"]["test_count"] == 8
assert tiers["T0"]["detection"]["n_truth"] == tiers["T1"]["detection"]["n_truth"] == tiers["T2"]["detection"]["n_truth"] == 16
for tier in ("T0", "T1", "T2"):
    ts = tiers[tier]
    tr = tier_ref[tier]
    assert ts["denoise"] == tr["denoise"] and ts["detect"] == tr["detect"]
    assert abs(ts["threshold"] - tr["threshold"]) < 1e-12, (tier, "threshold")
    assert abs(ts["denoise_imp_db"] - tr["denoise_imp_db"]) < 1e-12, (tier, "denoise_imp_db")
    d = ts["detection"]
    rd = tr["detection"]
    for key in ("n_detected", "n_truth", "tp", "fp", "fn"):
        assert d[key] == rd[key], (tier, key, d[key], rd[key])
    for key in ("precision", "recall", "f1"):
        assert abs(d[key] - rd[key]) < 1e-12, (tier, key, d[key], rd[key])
    c = ts["classify"]
    rc = tr["classify"]
    for key in ("train_count", "test_count"):
        assert c[key] == rc[key], (tier, key, c[key], rc[key])
    for key in ("test_accuracy", "majority_baseline_test_accuracy"):
        assert abs(c[key] - rc[key]) < 1e-12, (tier, key, c[key], rc[key])
for tier in ("T0", "T1", "T2"):
    d = tiers[tier]["detection"]
    c = tiers[tier]["classify"]
    print(f"[matrix] tier={tier} threshold={tiers[tier]['threshold']:.6f} denoise_imp_db={tiers[tier]['denoise_imp_db']:.6f} precision={d['precision']:.6f} recall={d['recall']:.6f} f1={d['f1']:.6f} classify_test_accuracy={c['test_accuracy']:.6f} classify_test_n={c['test_count']} classify_majority={c['majority_baseline_test_accuracy']:.6f}")
print("[frozen_check] table_4_1_compact_matrix_consistent=True per_value_matches_reference=True separate_conditional_protocols_not_pooled=True")"""
    code("teaching", matrix_cell)
    md(f"""Table 4.1 shows the full-record progression: detection F1 rises from {f6(tier_summary['T0']['detection']['f1'])} (T0, raw + fixed) to {f6(tier_summary['T1']['detection']['f1'])} (T1, denoised + fixed) and {f6(tier_summary['T2']['detection']['f1'])} (T2, denoised + adaptive), with precision moving from {f6(tier_summary['T0']['detection']['precision'])} to 1.000000 and recall from {f6(tier_summary['T1']['detection']['recall'])} back to 1.000000. Conditional classification accuracy is {f6(tier_summary['T2']['classify']['test_accuracy'])} on T2's 8 matched test events, with majority baselines {f6(tier_summary['T0']['classify']['majority_baseline_test_accuracy'])}/{f6(tier_summary['T1']['classify']['majority_baseline_test_accuracy'])}/{f6(tier_summary['T2']['classify']['majority_baseline_test_accuracy'])}; the 7-event T1 test subset is different and is not pooled with the 8-event sets. Full tables, ablations, and figures for each module are in Volume 01 §4–5, Volume 02 §4–5, and Volume 03 §4–5.""")

    md(f"""### 4.2 Chain results and cross-volume hand-offs

Table 4.2 summarizes the chain hand-offs with the module-volume provenance. The overview's `CHAIN 00` line and the module volumes' `CHAIN 01`, `CHAIN 02`, and `CHAIN 03` lines share the same formatted values for the excerpt (including the common window `[7.0,9.0)s`); `examples/check_chain.py` parses the saved notebook outputs and asserts the common-window match and equality field by field.

**Table 4.2.** Chain replay results on the `[7.0, 9.0)` s excerpt and the module volume each hand-off is verified against. All fields listed in the last column are present in the `CHAIN 00` line printed by the `[cross_volume]` cell and are compared by `examples/check_chain.py`.

| Stage | Key outputs | Matches volume | Verified fields (compared with `CHAIN 00`) |
|---|---|---|---|
| Denoise | SNR {f6(chain_denoise['snr_noisy_db'])} → {f6(chain_denoise['snr_denoised_db'])} dB; ΔSNR {f6(chain_denoise['snr_improvement_db'])} dB | 01 (both locales) | `window`, `n_samples`, `method`, `snr_noisy_db`, `snr_denoised_db`, `snr_improvement_db` |
| Detect | τ {f6(chain_detect['threshold'])}; detections `[{chain_detect['detected_s'][0]:.6f}, {chain_detect['detected_s'][1]:.6f}]` s; truth `[7.35, 8.25]` s; TP 2, FP 0, FN 0; P/R/F1 {f6(chain_detect['f1'])}; `n_detected=2`, `n_truth=2` | 02 | `window`, `tier`, `threshold_source`, `threshold`, `n_truth`, `n_detected`, `tp`, `fp`, `fn`, `precision`, `recall`, `f1`, `detections_s`, `truth_s` |
| Classify | times `[{chain_classify['times_s'][0]:.6f}, {chain_classify['times_s'][1]:.6f}]` s; true labels `{chain_classify['true_labels']}`; predicted labels `{chain_classify['pred_labels']}`; accuracy {f6(chain_classify['accuracy'])}; `n_events=2` | 03 | `window`, `n_events`, `times_s`, `true_labels`, `pred_labels`, `accuracy` |

Two protocol notes apply. First, the excerpt SNR improvement {f6(chain_denoise['snr_improvement_db'])} dB differs from the full-record research-execution Savitzky–Golay improvement {f6(res['denoise']['full']['savgol_research']['snr_improvement_db'])} dB because the excerpt has its own noise realization and sample length; both are reported with their protocols in Volume 01. Second, the detection threshold is the archived full-record T2 value; the window-local diagnostic in Volume 02 yields two false positives and is not used in the chain.""")

    # ---------------- Section 5 ------------------------------------------
    md(f"""## 5 Ablation and Historical Evolution

Historical tiers are defined by `TIER_METADATA` in `toyreg/config.py` and compared by metadata diff rather than recall. T0→T1 changes only denoising (`none` → `savgol` W=15, p=3; detection stays fixed at 0.9); T1→T2 changes only detection (`fixed` 0.9 → `adaptive` with `mad_k=1.5`); the denoised output is bitwise identical between T1 and T2 within the same run (`{frontend['T1'][:16]}…` frozen-snapshot hash prefix; same-run equality asserted in Volumes 01/02), proving that the T1→T2 F1 change ({f6(tier_summary['T1']['detection']['f1'])} → {f6(tier_summary['T2']['detection']['f1'])}) is not caused by a changed front-end. The opt-in experimental cycle-spinning denoiser reaches the highest full-record SNR improvement ({f6(res['denoise']['full']['wavelet_soft_cycle_spinning_experimental']['snr_improvement_db'])} dB vs {f6(res['denoise']['full']['savgol_research']['snr_improvement_db'])} dB for research-execution Savitzky–Golay) but belongs to no default or research execution path and no tier. Per-tier classification rows are separate conditional protocols over different matched subsets and are not merged into a single accuracy (Volume 03 §5.1). Detailed ablations live in Volume 01 §5 (denoise configuration layers, front-end hash), Volume 02 §5 (metadata diff and controlled 2×2 detection ablation), and Volume 03 §5 (per-tier conditional classification and detection-centre attribution).""")
    tier_diff_cell = """\
# Metadata diff and front-end hash invariants for the compact historical matrix.
tier_meta = EXPECTED["tier_metadata"]
diff01 = EXPECTED["metadata_diff"]["T0_to_T1"]
diff12 = EXPECTED["metadata_diff"]["T1_to_T2"]
assert [c["path"] for c in diff01] == ["denoise.method", "denoise.savgol_polyorder", "denoise.savgol_window", "description"]
assert [c["path"] for c in diff12] == ["description", "detect.fixed_threshold", "detect.mad_k", "detect.mode"]
assert EXPECTED["frontend_hash"]["T1_equals_T2"] is True
assert EXPECTED["frontend_hash"]["T1"] == EXPECTED["frontend_hash"]["T2"]
assert EXPECTED["frontend_hash"]["T0"] != EXPECTED["frontend_hash"]["T1"]
print("[tiers] T0->T1 paths=" + ",".join(c["path"] for c in diff01))
print("[tiers] T1->T2 paths=" + ",".join(c["path"] for c in diff12))
print("[frozen_check] frontend_hash_T1_equals_T2=True T0_differs=True separate_conditional_test_n=8,7,8")"""
    code("teaching", tier_diff_cell)

    # ---------------- Section 6, 7, references, appendix ----------------
    md(f"""## 6 Discussion and Limitations

1. **Replay versus full inference**: this volume is an offline cached replay on synthetic data. It does not run the full 12 s pipeline, does not load external weight files or run GPU code, and its two-event chain excerpt is a consistency demonstration, not a benchmark. The LDA parameters are embedded in the payload and were fitted on the Volume 03 T2 training split; the full-record metrics in Table 4.1 are frozen results recomputed and asserted by the module volumes, not recomputed from 12 s data in this notebook.
2. **Cached artifacts and equality scope**: the chain reuses the full-record T2 threshold scalar (record-level median/MAD statistic; re-estimating it on the 2 s excerpt gives τ = {f6(chain_detect['window_local_threshold_diagnostic']['threshold'])} and two false positives, F1 {f6(chain_detect['window_local_threshold_diagnostic']['f1'])}) and the LDA weights/intercept fitted on the Volume 03 training split; both are stored separately under `cached_artifacts` and cross-checked against the expected fields. Equality claims compare the named fields (times, metrics, features with dimension 3, scores, labels, accuracy) against shared frozen expectations; they are not whole-object equality claims, and unpopulated fields such as class probabilities do not enter the computation.
3. **Window-local versus full-record protocols**: the excerpt's SNR improvement ({f6(chain_denoise['snr_improvement_db'])} dB) differs from the full-record research-execution Savitzky–Golay improvement ({f6(res['denoise']['full']['savgol_research']['snr_improvement_db'])} dB); window-local and full-record denoised interiors agree (Volume 01 asserts equality on interior samples and reports 14 boundary samples with maximum absolute difference 0.285224), but the protocols are reported separately and never merged.
4. **Upstream errors propagate and conditional metrics are not end-to-end**: detection decides which events reach classification; false negatives remove events and false positives are unmatched. The classification accuracies in Table 4.1 are conditional on each tier's matched detections, with different test counts (8, 7, 8), and must not be pooled or presented as end-to-end accuracy.
5. **Synthetic exploratory evidence**: all data come from one seed (`{sig['seed']}`), one 12 s synthetic record with 16 designed events and two separable classes. No multi-seed replication, tolerance sweep, or confidence interval is reported; claims are limited to this demonstration record.
6. **Documentation erratum**: the adaptive-threshold docstring in Volume 02 is stale relative to its code (median + scaled MAD); the slice is preserved verbatim and the erratum is stated in prose, with code as the source of truth.""")

    md(f"""## 7 Conclusion

This overview connects the three module volumes on the frozen `[7.0, 9.0)` s excerpt: live window-local Savitzky–Golay denoising improves excerpt SNR by {f6(chain_denoise['snr_improvement_db'])} dB, live RMS-envelope peak picking with the archived full-record T2 threshold detects both events with F1 {f6(chain_detect['f1'])}, and live feature extraction with embedded T2 LDA parameters predicts labels `{chain_classify['pred_labels']}` matching truth (accuracy {f6(chain_classify['accuracy'])}). Across the full frozen record, detection F1 progresses from {f6(tier_summary['T0']['detection']['f1'])} (T0) to {f6(tier_summary['T1']['detection']['f1'])} (T1) to {f6(tier_summary['T2']['detection']['f1'])} (T2), with conditional classification accuracy {f6(tier_summary['T2']['classify']['test_accuracy'])} on 8 matched test events. Future work includes replaying the full record end to end, evaluating streaming threshold warm-up, and extending the suite to non-synthetic recordings.""")

    refs = """\
1. Savitzky, A., & Golay, M. J. E. (1964). Smoothing and Differentiation of Data by Simplified Least Squares Procedures. *Analytical Chemistry*, 36(8), 1627–1639. DOI: [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047).
2. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188. DOI: [10.1111/j.1469-1809.1936.tb02137.x](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x).
3. Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. DOI: [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
4. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. DOI: [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)."""
    md(f"## References\n\nAll references were verified against Crossref DOI records on 2026-12-19 for title, venue, volume/issue, pages, and year.\n\n{refs}")

    prov_lines = [
        "| Extracted from | Function | Repository file | Lines | Notebook slice SHA-256 (prefix) | Repo file SHA-256 (prefix) |",
        "|---|---|---|---|---|---|",
    ]
    for func_name in [spec[1] for spec in slice_specs]:
        info = slices[func_name]
        prov_lines.append(
            f"| `{info['source_notebook']}` (cell {info['notebook_cell_index']}) | "
            f"`{info['function']}` | `{info['file']}` | "
            f"{info['line_start']}–{info['line_end']} | "
            f"`{info['notebook_source_sha256'][:16]}` | "
            f"`{info['file_sha256'][:16]}` |")
    prov_table = "\n".join(prov_lines)
    md(f"""## Appendix: Reproducibility

- **Environment and seed**: fixed data seed `{sig['seed']}`; verification environment Python 3.11.15, NumPy 2.2.6, SciPy 1.17.1, Matplotlib 3.11.2 (CPU default path). Frozen inputs and payloads are strictly hash-checked; recomputed metrics are asserted with numerical tolerances; recomputed array hashes are used only within the same run.
- **Embedded payload hashes**: overview expectation payload SHA-256 `{payload_sha}` (includes `cached_artifacts` with the archived threshold and embedded LDA parameters); frozen signal npz SHA-256 `{frozen['npz_sha256']}`; excerpt raw array `{cw['raw_sha256']}`; excerpt clean array `{cw['clean_sha256']}`; frozen-snapshot chain denoised output `{chain_denoise['denoised_sha256']}` (provenance only; runtime prints the same-run hash).
- **Slice provenance (extracted from finalized module notebooks by function content at build time; verified identical to repository source)**:

**Table A.1.** Overview source-slice provenance mapping (source notebook, function, repository file, line range, slice source SHA-256 prefix, and repository file SHA-256 prefix).

{prov_table}

- **Rebuild rule**: `examples/builders/build_00_overview.py` is run after Volumes 01–03 are finalized; it re-extracts slices from those notebooks, verifies their `CHAIN` lines against frozen expectations, and embeds payload hashes. Rebuild the overview whenever a module volume changes.
- **Build and verification**: automated build-time assertions recompute the full chain on the embedded excerpt and cross-check the module notebooks' saved `CHAIN` lines; runtime cells re-assert every printed chain value and separate `[frozen_check]` from `[cross_volume]`; `examples/check_chain.py` and `examples/check_parity.py` independently verify chain consistency (including the common window) and bilingual parity from the saved notebooks. Figures were inspected manually, references were verified manually against Crossref DOI records, and the independent Phase 5 review record is summarized in `examples/README.md`.
- **Verification boundaries**: fully rebuilt and re-run on macOS (Python 3.11.15, CPU); Windows/Linux/Colab are guaranteed by static audit (`scripts/audit_notebook.py`, 0 hits), portable patterns, and the install instructions of Section 3.4, not by on-device testing.""")
    code("env", """\
# Deterministic environment and payload hash report.
import platform
import scipy
import matplotlib
print(f"[env] python={platform.python_version()} numpy={np.__version__} scipy={scipy.__version__} matplotlib={matplotlib.__version__} platform={platform.system()}")
print(f"[hashes] payload_sha256={PAYLOAD_SHA256} window_raw_sha256={CW['raw_sha256']} window_clean_sha256={CW['clean_sha256']} frozen_snapshot_denoised_sha256={EXPECTED['chain_denoise']['denoised_sha256']}")""")

    table_reg = VerifiedValueRegistry(["Table 2.1", "Table 4.1", "Table 4.2"])
    table_reg.bind_header("Table 2.1", [
        "Stage", "Input contract", "Output contract", "Runtime assertion",
    ])
    table_reg.bind_header("Table 4.1", [
        "Tier", "Denoise front-end", "Detection rule", r"$\tau$",
        "Detect precision", "Detect recall", "Detect F1",
        "Conditional test accuracy (n)", "Note",
    ])
    table_reg.bind_header("Table 4.2", [
        "Stage", "Key outputs", "Matches volume",
        "Verified fields (compared with `CHAIN 00`)",
    ])
    _s21 = expected_table21_snapshot
    _scw = _s21["cw"]
    table_reg.bind_row("Table 2.1", "Denoise", [
        None,
        [_scw["start_s"], _scw["end_s"], _scw["i0"], _scw["i1"],
         _scw["n_samples"]],
        [_scw["n_samples"], _s21["snr_before"], _s21["snr_after"],
         _s21["snr_imp"]],
        [1e-9],
    ], exact_cols=(1, 3),
        unit_positions={(2, 2): "dB", (2, 3): "dB"})
    _s21d = _s21["det_times"]
    _s21t = _s21["truth_times"]
    _s21m = _s21["det_metrics"]
    _s21e = _s21["live_errors"]
    table_reg.bind_row("Table 2.1", "Detect", [
        None,
        [0.05, 0.25],
        [_scw["n_samples"], _s21d[0], _s21d[1], _s21t[0], _s21t[1],
         _s21m["tp"], _s21m["fp"], _s21m["fn"], _s21m["f1"],
         _s21m["n_truth"], _s21m["n_detected"], _s21e[0], _s21e[1]],
        [1e-12, 1e-9, 1e-9, 1e-12],
    ], exact_cols=(1, 3),
        unit_positions={(1, 0): "s", (1, 1): "s", (3, 3): "s",
                        (2, 1): "s", (2, 2): "s", (2, 3): "s",
                        (2, 4): "s", (2, 8): "", (2, 11): "s",
                        (2, 12): "s"})
    table_reg.bind_row("Table 2.1", "Classify", [
        None,
        None,
        [_s21["rows_len"], 3, _s21["live_t2_scores"][0],
         _s21["live_t2_scores"][1], _s21["accuracy"]],
        [1e-12, 1e-9],
    ], exact_cols=(3,), unit_positions={(2, 4): ""})
    _t0 = expected_tier_reference_snapshot["T0"]
    _t1 = expected_tier_reference_snapshot["T1"]
    _t2 = expected_tier_reference_snapshot["T2"]
    table_reg.bind_row("Table 4.1", "T0", [
        None, None, 0.9, _t0["threshold"], _t0["detection"]["precision"],
        _t0["detection"]["recall"], _t0["detection"]["f1"],
        [_t0["classify"]["test_accuracy"], _t0["classify"]["test_count"]],
        _t0["detection"]["fp"],
    ], exact_cols=(2, 3),
        unit_positions={(4, 0): "", (5, 0): "", (6, 0): "",
                        (7, 0): ""})
    table_reg.bind_row("Table 4.1", "T1", [
        None, [15, 3], 0.9, _t1["threshold"], _t1["detection"]["precision"],
        _t1["detection"]["recall"], _t1["detection"]["f1"],
        [_t1["classify"]["test_accuracy"], _t1["classify"]["test_count"]],
        None,
    ], exact_cols=(1, 2, 3),
        unit_positions={(4, 0): "", (5, 0): "", (6, 0): "",
                        (7, 0): ""})
    table_reg.bind_row("Table 4.1", "T2", [
        None, [15, 3], 1.5, _t2["threshold"], _t2["detection"]["precision"],
        _t2["detection"]["recall"], _t2["detection"]["f1"],
        [_t2["classify"]["test_accuracy"], _t2["classify"]["test_count"]],
        _t2["detection"]["n_detected"],
    ], exact_cols=(1, 2, 3), exact_positions={(3, 0): 6},
        unit_positions={(4, 0): "", (5, 0): "", (6, 0): "",
                        (7, 0): ""})
    _s42 = expected_table42_snapshot
    table_reg.bind_row("Table 4.2", "Denoise", [
        None, list(_s42["denoise"]), 1, None,
    ], exact_cols=(2,), unit_positions={(1, 1): "dB", (1, 2): "dB"})
    table_reg.bind_row("Table 4.2", "Detect", [
        None, list(_s42["detect"]), 2, None,
    ], exact_cols=(2,), exact_positions={(1, 0): 6},
        unit_positions={(1, 1): "s", (1, 2): "s", (1, 3): "s",
                        (1, 4): "s", (1, 8): ""})
    table_reg.bind_row("Table 4.2", "Classify", [
        None, list(_s42["classify"]), 3, None,
    ], exact_cols=(2,), unit_positions={(1, 0): "s", (1, 1): "s",
                                        (1, 2): ""})
    _tc = table_reg.verify(cells)
    print("[table_check] verified_tables=" + ",".join(
        f"{k}:{_tc[k]}rows" for k in sorted(_tc)))
    out_path = NB_DIR / FILENAME
    execute_and_save(cells, out_path)
    print("[done] Volume 00 overview built")


if __name__ == "__main__":
    build()
