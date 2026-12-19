# toyreg Demonstration Suite — Fact Baseline

- **Suite**: `examples/` demonstration suite for the `repo-to-notebooks` skill
  (volumes `00_overview`, `01_denoise.zh` / `01_denoise.en`, `02_detect`,
  `03_classify`).
- **Repository snapshot**: `examples/toyrepo/` (toyreg), a fully synthetic,
  anonymous Python package. The directory is not yet git-committed at baseline
  time (git operations are reserved to the maintainer); the authoritative
  version record is the SHA-256 manifest in
  `toyrepo/experiments/frozen_manifest.json` and §E below.
- **Source-slice version note**: builders load `frozen_manifest.json` and
  verify every listed file on disk (including `toyreg/*.py` and
  `run_frozen.py`) by SHA-256 before slicing source or reading data; they
  extract function slices by AST from the listed files. Any source change
  fails the build until the manifest, frozen artifacts, and this baseline are
  regenerated. `baseline.md` is a human-maintained fact record and is **not**
  itself hash-verified by the builders.
- **Frozen results**: `toyrepo/experiments/frozen_results.json`
  (SHA-256 `f6836d10f1043b719409a7520f9cdb3488facb59434a7708c5f0d736e6aa55fd`),
  produced by `toyrepo/experiments/run_frozen.py`
  (SHA-256 `ff3a8d5457782a4b139750c25f8e81f7d1b82556541d02f5baf58361fc028673`)
  from the frozen signal `toyrepo/experiments/frozen_signal.npz`
  (SHA-256 `5d4371a2432198f331dc0e61129ff99a726d3bad8263327f7013a1ff76bb20d1`).

## Scope and materials discipline

- All volumes use the **same synthetic 12 s signal** (1 kHz, seed `20261219`,
  16 events: 8 train with centre time < 6.0 s, 8 test from 6.0 s onward).
  No external data or external weight files are involved; the LDA parameters
  used by the chain replay are fitted on the Volume 03 T2 training split and
  embedded in the notebooks. Notebook runs are offline (no network access);
  the Colab guard installs CJK fonts only when running in Colab.
- The chain excerpt is the half-open interval `[7.0, 9.0)` s (samples
  7000:9000, 2000 samples), a slice of the same signal containing exactly two
  events (7.35 s class B, 8.25 s class A). It is replayed window-locally in
  Volumes 00–03 with the full-record T2 adaptive threshold reused (see §C);
  chain-window SNR numbers and full-record SNR numbers are **different
  protocols** and are never merged.
- **Conditional task**: classification accuracy is conditional on each tier's
  detection output and one-to-one ground-truth matching within 0.10 s. The
  T0/T1/T2 matched test sets contain 8, 7, and 8 events respectively; these
  are separate protocols and are never pooled into a single accuracy.
- **Evidence tier**: exploratory synthetic (self-labeled). All numbers are
  exploratory demonstration values, not headline-grade evidence.
- **Five configuration layers** are labeled explicitly wherever parameters
  appear: (1) function default parameters (signature defaults; two functions
  may differ, e.g., `extract_event_features` 0.10 s vs `build_event_dataset`
  0.12 s), (2) library default execution path (`LIBRARY_DEFAULT_CONFIG`),
  (3) research execution path (`RESEARCH_CONFIG`), (4) controlled variants
  (historical tiers and opt-in experimental variants), and (5) diagnostic
  experiments. A function default is never presented as the library default
  execution path, and a diagnostic or experimental variant is never presented
  as a default or tier.
- **Hash versus tolerance policy**: frozen inputs, frozen payloads, and
  manifest-listed files are checked strictly by SHA-256; recomputed metrics
  and arrays are asserted with numerical tolerances (1e-9 or 1e-12); byte-level
  hashes of recomputed outputs are used only for same-run front-end equality
  (e.g., T1 vs T2), never compared across environments with frozen recomputed
  output hashes. Tables label frozen hash prefixes as frozen-snapshot
  provenance.

## A. Per-module fact baseline

### A.1 Module 01 — Denoising (`toyreg/denoise.py`)

| function | file:lines | key defaults / behavior |
|---|---|---|
| `moving_average` | `toyreg/denoise.py:6-24` | signature `(x, window=5)` at line 6; centered kernel, reflect padding, requires odd window |
| `savgol_denoise` | `toyreg/denoise.py:27-40` | signature `(x, window=11, polyorder=2)` at line 27; wraps `scipy.signal.savgol_filter(mode="interp")` |
| `_haar_forward` | `toyreg/denoise.py:43-53` | orthonormal Haar DWT (pairs normalized by √2) |
| `_haar_inverse` | `toyreg/denoise.py:56-66` | exact inverse of `_haar_forward` |
| `_wavelet_soft_core` | `toyreg/denoise.py:69-83` | zero-centred noise scale `sigma_hat = median(|d_1|)/0.6744897501960817` (line 79); `threshold = threshold_scale * sigma_hat * sqrt(2 ln N)` (line 80); soft shrinkage (line 81) |
| `wavelet_soft_threshold` | `toyreg/denoise.py:86-115` | signature `(x, level=3, threshold_scale=0.5, experimental_cycle_spinning=False)` at lines 86–87; when opt-in switch is `True`, averages 8 circular shifts (`shifts = 8` at line 109; loop lines 110–115) |

**Noise-scale note (constant and naming)**: line 79 uses the exact constant
`0.6744897501960817`; the function docstring prints the rounded `0.6745` as a
display approximation (lines 90–93), and the code constant is authoritative.
The numerator is `median(|d_1|)`, i.e. a zero-centred median absolute value of
the finest detail coefficients, **not** the MAD about the median
`median(|d_1 - median(d_1)|)`. On the frozen record,
`median(|d_1|) = 0.372550`, whereas `MAD = 0.371178`; Volume 01 §2.4 states
both values and verifies them in a runtime cell.

**Five configuration layers — denoise (Volume 01)**

| Layer | Settings | Evidence |
|---|---|---|
| Function default parameters | `moving_average` window=5; `savgol_denoise` window=11, polyorder=2; `wavelet_soft_threshold` level=3, threshold_scale=0.5, experimental_cycle_spinning=False | `denoise.py:6,27,86-87` |
| Library default execution path (`LIBRARY_DEFAULT_CONFIG`) | method `moving_average`, `ma_window` 5, savgol 11/2, wavelet 3/0.5, cycle spinning False | `config.py:28-50` |
| Research execution path (`RESEARCH_CONFIG`) | method `savgol`, `savgol_window` 15, `savgol_polyorder` 3, `ma_window` 5 retained, wavelet 3/0.5, cycle spinning False | `config.py:52-74` |
| Controlled variants | Function-default SavGol call (W=11, p=2); wavelet soft-thresholding with research parameters (method switch, not on library or research path); opt-in experimental wavelet + cycle spinning (8 shifts, `config.py:76-81`); historical tiers T0/T1/T2 (`config.py:83-122`) | `denoise.py:27,86-115`; `config.py:76-122` |
| Diagnostic experiments | Window-local versus full-record slice comparison (14 boundary samples, maximum absolute difference 0.285224; full-slice excerpt ΔSNR 7.988310 dB versus window-local 7.961184 dB); reported as a protocol-boundary check, not a chain protocol | Volume 01 §4.2 |

Savitzky–Golay W=11, p=2 is the **function default** of `savgol_denoise`,
not the library default execution path (which selects `moving_average` W=5);
in Volume 01 it appears as a controlled variant calling the function with its
defaults. The wavelet row is likewise a controlled explicit method switch.

**Opt-in experimental feature (declared)**: translation-invariant
cycle-spinning (`experimental_cycle_spinning=True`) is evaluated only as a
controlled ablation row in Volume 01 (`frozen_results.json::denoise.full.
wavelet_soft_cycle_spinning_experimental`). It belongs to neither the library
default nor the research execution path and to no tier.

**Frozen denoise results** (full 12 s record, clean reference; base noisy SNR
= −0.934320 dB):

| key | configuration layer | SNR denoised (dB) | SNR improvement (dB) |
|---|---|---|---|
| `moving_average_default` | library default execution path (W=5) | 5.888126 | 6.822446 |
| `savgol_default` | controlled variant: function-default parameters (W=11, p=2) | 5.715627 | 6.649947 |
| `savgol_research` | research execution path (W=15, p=3) | 7.082524 | 8.016844 |
| `wavelet_soft_research` | controlled variant: wavelet method switch with research parameters (L=3, c=0.5) | 6.245034 | 7.179355 |
| `wavelet_soft_cycle_spinning_experimental` | controlled opt-in experimental variant (L=3, c=0.5, 8 shifts) | 8.904204 | 9.838524 |

All values are the recomputed fields of `frozen_results.json::denoise.full`
(full precision: base SNR −0.934320 dB; experimental denoised SNR
8.904203836724232 dB, improvement 9.838523987600048 dB). No stale docstrings
in this module; the only documentation imprecision is the rounded `0.6745` in
the docstring versus the exact code constant noted above.

**Historical naming note (frozen artifact).** In `run_frozen.py` and the
frozen `frozen_results.json` the `savgol_default` row carries the legacy
`caliber: "library_default"` label (e.g., `frozen_results.json` around
lines 1213–1216). This is historical naming only: semantically that row is
the controlled variant calling `savgol_denoise` with its function-default
parameters (W=11, p=2), whereas the library default execution path is
`moving_average` (W=5). The frozen strings are not edited because the frozen
hashes are immutable; this baseline and Volume 01 prose/tables use the
semantic configuration-layer labels.

### A.2 Module 02 — Event detection (`toyreg/detect.py`, `toyreg/evaluate.py`)

| function | file:lines | key defaults / behavior |
|---|---|---|
| `rms_envelope` | `toyreg/detect.py:6-22` | signature `(x, fs_hz=1000.0, smooth_s=0.05)` at line 6; centered moving RMS with reflect padding |
| `_peaks_above` | `toyreg/detect.py:25-29` | `scipy.signal.find_peaks(height=threshold, distance=round(fs*min_distance_s))`; returns times in seconds |
| `fixed_threshold_detect` | `toyreg/detect.py:32-47` | signature `(x, fs_hz=1000.0, threshold=0.9, smooth_s=0.05, min_distance_s=0.25)` at lines 32–33 |
| `adaptive_threshold_detect` | `toyreg/detect.py:50-73` | signature `(x, fs_hz=1000.0, mad_k=1.5, smooth_s=0.05, min_distance_s=0.25)` at lines 50–51; implementation lines 69–71: `threshold = median + mad_k * 1.4826 * MAD` |
| `match_detections` | `toyreg/evaluate.py:38-77` | greedy one-to-one matching; candidates sorted by `(abs error, detection index, truth index)`; tolerance 0.10 s |
| `detection_metrics` | `toyreg/evaluate.py:80-106` | precision, recall, F1 with zero-division guards |

**Stale docstring (erratum — code is truth)**: `adaptive_threshold_detect`
docstring at `toyreg/detect.py:54-55` says *"The threshold is the envelope
mean plus `mad_k` standard deviations, computed over the full record."* The
implementation at lines 69–71 uses the **median plus `mad_k · 1.4826 · MAD`**.
Code wins; the slice is embedded verbatim in Volume 02 and the erratum is
stated in Volume 02 §2.3 (cross-referenced by Volumes 00 and 03). The source is
never silently edited.

**Five configuration layers — detect (Volume 02)**

| Layer | Settings | Evidence |
|---|---|---|
| Function default parameters | `rms_envelope` smooth_s=0.05; `fixed_threshold_detect` threshold=0.9, smooth_s=0.05, min_distance_s=0.25; `adaptive_threshold_detect` mad_k=1.5, smooth_s=0.05, min_distance_s=0.25 | `detect.py:6,32-33,50-51` |
| Library default execution path (`LIBRARY_DEFAULT_CONFIG`) | mode `fixed`, `fixed_threshold` 0.9, `mad_k` 1.5 retained, smooth/min distance 0.05/0.25 s | `config.py:38-44` |
| Research execution path (`RESEARCH_CONFIG`) | mode `adaptive`, `mad_k` 1.5, `fixed_threshold` 0.9 retained (unused in adaptive mode), smooth/min distance 0.05/0.25 s | `config.py:62-68` |
| Controlled variants | Historical tiers T0/T1/T2 (`config.py:83-122`); controlled 2×2 ablation raw+adaptive (`raw_adaptive`), not a tier | `config.py:83-122`; `frozen_results.json::detect.ablation_2x2` |
| Diagnostic experiments | Window-local threshold re-estimation on the `[7.0, 9.0)` s excerpt: τ = 0.629438, 4 detections, 2 false positives, F1 0.666667; diagnostic only, not used by the chain | `frozen_results.json::chain.detect.window_local_threshold_diagnostic` |

**Frozen detection results** (16 ground-truth events, tolerance 0.10 s,
one-to-one greedy matching; stage counts labeled per tier):

| tier | denoise | threshold rule | threshold | n_detected | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| T0 | none (raw) | fixed 0.9 | 0.900000 | 19 | 16 | 3 | 0 | 0.842105 | 1.000000 | 0.914286 |
| T1 | SavGol 15/3 | fixed 0.9 | 0.900000 | 15 | 15 | 0 | 1 | 1.000000 | 0.937500 | 0.967742 |
| T2 | SavGol 15/3 | adaptive k=1.5 | 0.804650 | 16 | 16 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 |

Controlled 2×2 ablation (raw/denoised × fixed/adaptive; `raw_adaptive` is a
controlled variant, **not** a frozen tier):

| variant | n_detected | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| raw + fixed (T0) | 19 | 16 | 3 | 0 | 0.842105 | 1.000000 | 0.914286 |
| raw + adaptive (controlled) | 18 | 16 | 2 | 0 | 0.888889 | 1.000000 | 0.941176 |
| denoised + fixed (T1) | 15 | 15 | 0 | 1 | 1.000000 | 0.937500 | 0.967742 |
| denoised + adaptive (T2) | 16 | 16 | 0 | 0 | 1.000000 | 1.000000 | 1.000000 |

False-positive reconciliation from matching: raw + fixed false positives occur
at `[0.017, 5.966, 8.693]` s; raw + adaptive false positives occur at
`[0.017, 5.966]` s, so switching threshold removes only the 8.693 s false
positive (1 of 3) while 2 remain. T1's single false negative is the event at
10.85 s: its denoised envelope peak is 0.840496, below the fixed threshold
0.900000 yet above the T2 adaptive threshold 0.804650, so T2 recovers it.

Front-end hash compare: T1 denoised SHA-256 =
`15e93f4b55cfbde82b53ccbe7e6bcc5f5894262c97595ddee6b7b07c4b9a0a82` =
T2 denoised SHA-256 (frozen-snapshot provenance; the same-run equality is
asserted in Volumes 01/02); T0 differs
(`6558d5cb9788b02776f487f5bed2dad4e2a6424d2d6f20b81855ac30d1b19a41`).
T1→T2 changes the detector only.

### A.3 Module 03 — Event classification (`toyreg/classify.py`)

| function | file:lines | key defaults / behavior |
|---|---|---|
| `FEATURE_NAMES` | `toyreg/classify.py:6-7` | `("peak_amplitude", "dominant_frequency_hz", "high_band_energy_ratio")` |
| `extract_event_features` | `toyreg/classify.py:10-50` | signature `(x, time_s, fs_hz=1000.0, half_window_s=0.10, band_hz=(5.0, 80.0), high_cutoff_hz=30.0)` at lines 10–11; Hann-tapered rFFT ratio with zero-energy guard only on the ratio (`total_energy == 0` → ratio 0.0) |
| `fit_lda` | `toyreg/classify.py:53-78` | closed-form two-class Fisher LDA: pooled covariance, `solve(pooled, mean1-mean0)`, intercept `-w·(mean1+mean0)/2` |
| `predict_lda` | `toyreg/classify.py:81-94` | predicts class 1 when `X @ w + b > 0` |
| `build_event_dataset` | `toyreg/classify.py:97-142` | signature at lines 97–99 defaults to `half_window_s=0.12`, band 5–80 Hz, cutoff 30 Hz; matches detections to truth; class A → label 0, B → label 1; split inherited from event centre time |
| `evaluate_classification` | `toyreg/classify.py:145-187` | fits LDA on train split, evaluates test split, 2×2 confusion matrix, majority baseline |

**Five configuration layers — classify (Volume 03)**

| Layer | Settings | Evidence |
|---|---|---|
| Function default parameters | `extract_event_features`: half_window_s=0.10 s, band 5–80 Hz, cutoff 30 Hz; `build_event_dataset`: half_window_s=0.12 s, band 5–80 Hz, cutoff 30 Hz; `fit_lda` has no tuning parameters | `classify.py:10-11,97-99` |
| Library default execution path (`LIBRARY_DEFAULT_CONFIG`) | `feature_half_window_s` 0.10 s, band 5–80 Hz, cutoff 30 Hz, closed-form LDA | `config.py:45-49` |
| Research execution path (`RESEARCH_CONFIG`) | `feature_half_window_s` 0.12 s, band 5–80 Hz, cutoff 30 Hz, closed-form LDA; passed explicitly to `build_event_dataset` through `run_tier_classification` | `config.py:69-73`; `pipeline.py:125-130` |
| Controlled variants | Per-tier conditional classification over T0/T1/T2 upstream matched sets (classification configuration fixed at the research path); historical tiers defined in `config.py:83-122` | `classify.tiers`; `config.py:83-122` |
| Diagnostic experiments | Detection-centre shift attribution T0 vs T2 (7 of 8 training centres shifted, maximum 0.06 s; event at 5.40 s detected at 5.410 s under T0 vs 5.350 s under T2); signed LDA contribution decomposition `w_j(μ_B − μ_A) = [+0.100972, −2.583807, +19.508168]`, sum `+17.025333` | Volume 03 §4.2, §5.1; runtime cells `[tier_shifts]`, `[lda_contrib]` |

Note the two function defaults differ (`extract_event_features` 0.10 s vs
`build_event_dataset` 0.12 s); the library default execution path uses
0.10 s and the research execution path uses 0.12 s, which on the 1 kHz signal
is `h = round(fs · H) = 120` samples and a 241-sample window.

**Frozen classification results** (conditional on each tier's matched
detections; train = event time < 6.0 s, test = event time ≥ 6.0 s; features
from the tier's denoised signal; all with research classify config):

| tier | train matched | test matched | test accuracy | majority baseline | confusion matrix (rows=true A,B; cols=pred A,B) |
|---|---|---|---|---|---|
| T0 | 8 | 8 | 1.000000 | 0.500000 | `[[4, 0], [0, 4]]` |
| T1 | 8 | 7 | 1.000000 | 0.571429 | `[[4, 0], [0, 3]]` |
| T2 (headline) | 8 | 8 | 1.000000 | 0.500000 | `[[4, 0], [0, 4]]` |

Headline LDA parameters (tier T2): weights
`[-5.036646, 0.311349, -33.740057]`, intercept `12.257293`.
Train-split feature statistics (`classify.train_feature_stats`): class A mean
`[1.823469, 33.195021, 0.649703]`; class B mean
`[1.803421, 24.896266, 0.071513]`. No stale docstrings in this module.
The signed contribution decomposition on these train means has terms
`+0.100972` (peak amplitude), `−2.583807` (dominant frequency), and
`+19.508168` (high-band energy ratio), summing to `+17.025333`; the
high-band ratio dominates the fitted direction. On an all-zero input, the
extractor returns `[0.0, 8.2987551867, 0.0]` (peak amplitude and high-band
ratio are 0; dominant frequency is the first in-band rFFT bin, 8.2987551867
Hz, because the guard applies only to the ratio).

**Frozen chain replay values** (half-open `[7.0, 9.0)` s, samples 7000:9000,
window-local denoise + detect + classify with archived full-record threshold
and cached LDA weights):

- Denoise: SNR noisy −1.708911 dB → denoised 6.252272 dB, improvement
  7.961184 dB (`savgol`, W=15, p=3; window-local).
- Detect: threshold 0.804650 (full-record T2), detections `[7.334, 8.264] s`,
  truth `[7.35, 8.25] s`, errors `[0.016, 0.014] s` (7.334 → 7.35 is 0.016 s;
  8.264 → 8.25 is 0.014 s), TP=2 FP=0 FN=0, precision = recall = F1 = 1.000000.
- Classify: features `[[1.851855, 20.746888, 0.035606], [1.743513,
  33.195021, 0.604402]]`, scores `[8.188329, −6.581508]`, labels
  `['B', 'A']` = truth, accuracy 1.000000.
- Cross-checks: window-local T2 detections equal the full-record T2
  detections inside `[7.0, 9.0)` s (exact); chain features equal the headline
  T2 dataset features (exact within 1e-12).

## B. Historical variants and ablation tiers

Tier matrix built from `config.py:83-122` (`TIER_METADATA`) via
`pipeline.tier_metadata_diff()` (`pipeline.py:159-165`), not from memory.

| feature | T0 | T1 | T2 |
|---|---|---|---|
| denoise method | `none` | `savgol` | `savgol` |
| `savgol_window` / `savgol_polyorder` | — | 15 / 3 | 15 / 3 |
| detect mode | `fixed` | `fixed` | `adaptive` |
| `fixed_threshold` | 0.9 | 0.9 | — |
| `mad_k` | — | — | 1.5 |
| smooth / min distance | 0.05 / 0.25 s | 0.05 / 0.25 s | 0.05 / 0.25 s |
| detection F1 (16 events, ±0.10 s) | 0.914286 | 0.967742 | 1.000000 |
| classify test accuracy (conditional; n_test) | 1.000000 (n=8) | 1.000000 (n=7) | 1.000000 (n=8) |

Metadata diffs (`frozen_results.json::metadata_diff`):

- **T0 → T1**: `denoise.method` none→savgol; `denoise.savgol_window` null→15;
  `denoise.savgol_polyorder` null→3; description changed. Detector config is
  identical.
- **T1 → T2**: `detect.mode` fixed→adaptive; `detect.fixed_threshold` 0.9→null;
  `detect.mad_k` null→1.5; description changed. Denoise config identical and
  the denoised output hash is equal within the same run (front-end untouched).
- **T0 → T2**: union of the above.

Module-touch summary: Volume 01 tests denoise variants on the same full
record; T1/T2 share the denoised front-end (hash-equal), so T1→T2 isolates
the detector. Volume 02 isolates detector/threshold effects (2×2 controlled
ablation and explicit FP-time reconciliation). Volume 03 holds the classifier
fixed and reports conditional accuracy on each tier's matched detections —
the matched sets differ, so the three accuracies are not merged and do not
form an end-to-end accuracy.

**Recommended tier**: T2 (highest detection F1 on the frozen record; same
denoise front-end as T1; classification accuracy conditional on 8 matched
test events). T0 is raw direct detection; T1 is denoised with fixed threshold.
Controlled variants and the opt-in experimental denoiser remain ablation rows,
not tier definitions.

## C. Per-volume discrepancy list

| # | volume | planned claim / issue | problem | correction | evidence |
|---|---|---|---|---|---|
| 1 | 02 | `adaptive_threshold_detect` docstring says mean + k·std | stale docstring; code uses median + k·1.4826·MAD | Prose erratum in 02 §2.3 ("docstring says X; code does Y; code wins"); slice stays verbatim | `detect.py:54-55` vs `69-71` |
| 2 | 00, 02 | chain excerpt detection on `[7.0, 9.0)` s | window-local adaptive threshold re-estimated on 2 s gives τ=0.629438 and 4 detections (2 FP, F1 0.666667) | Chain keeps archived full-record T2 threshold τ=0.804650 (record-level statistic) while envelope/peak picking execute live; diagnostic number reported and labeled separately | `frozen_results.json::chain.detect` |
| 3 | 01, 00 | chain SNR improvement 7.961184 dB vs full-record 8.016844 dB | different evaluation windows/protocols | Report both with protocol labels; never merge | `chain.denoise` vs `denoise.full.savgol_research` |
| 4 | 01 | experimental cycle-spinning SNR improvement 9.838524 dB exceeds research SavGol 8.016844 dB | could be misread as the recommended default or research path | Label row "controlled opt-in experimental variant, not a library or research path"; explain 8-shift cost and non-adoption | `denoise.full`; `config.py:76-81` |
| 5 | 03 | 1.000000 test accuracy | small synthetic test set (n=8 T2; n=7 T1); conditional on T2 detections; classes separable by design | Label conditional task + exploratory synthetic evidence tier everywhere; report n and confusion matrix; no pooled cross-tier accuracy | `classify.tiers`, `classify.protocol` |
| 6 | 00–03 | all numeric claims | must not drift from frozen snapshot | Builders verify `frozen_manifest.json` files strictly and recompute metrics against `frozen_results.json` with numerical tolerances; notebooks assert runtime values and print `CHAIN` lines checked by `examples/check_chain.py` (common window and explicit field lists). `baseline.md` is not hash-verified | `frozen_results.json`; builders; `check_chain.py` |
| 7 | all | register/readability | skeleton, headings, citations, figures fixed before prose | Style contract in `examples/style-contract.md`; bilingual parity gates in §2 there | `style-contract.md` |
| 8 | 02 | raw + adaptive false-positive count | raw+fixed FPs occur at `[0.017, 5.966, 8.693]` s; raw+adaptive FPs at `[0.017, 5.966]` s; only 8.693 s is removed (1 of 3), not all | Prose and caption use the exact per-time reconciliation; Fig 4.1 caption notes event 10.85 s peak 0.840496 lies between fixed 0.900000 and adaptive 0.804650 | `frozen_results.json::detect.ablation_2x2`; Volume 02 matching cell |
| 9 | 01–03 | formula/constant details | 01: Eq. (8) exact constant 0.6744897501960817 and zero-centred naming; Fig. 4.1 uses window-local denoising with 14 boundary samples; 02: window cross-correlation `l=floor((W-1)/2)`, sum `-l..W-1-l` (W=50 → l=24, 25 right-hand samples), flat-plateau peak rule; 03: `H=0.12` s, `h=round(fs·H)=120` samples, 241-sample window, Eq. (1) `j=-h..h`, signed contributions | Text and equations derived from code/matching and verified in runtime sanity cells | builders 01–03 |
| 10 | all | hash determinism and freeze policy | `run_frozen.py` writes the npz with fixed zip timestamps and hashes the written npz file; JSON results and manifest are serialised to explicit UTF-8 bytes with LF newlines and written with `write_bytes`, with the results hash computed from those same in-memory bytes (not re-read from disk); rerun is byte-identical (manifest `run_frozen.py` hash `ff3a8d5…`) | Frozen input/manifest hashes strict; recomputed metrics/arrays tolerance-checked; same-run front-end hash equality only; frozen-snapshot hash prefixes labeled provenance | `run_frozen.py`; `_common.py::load_frozen` |
| 11 | README / baseline | verification status wording | automated gates, manual checks, and independent review must be distinguished; sixteen independent Codex review rounds completed with findings fixed (final post-round-16 fixes applied and re-verified: Chinese-bracket explicit path assignments and fullwidth vertical-bar font terminator; scoped coverage and known limitations recorded) | README states the three verification kinds separately, scopes anonymity/unit checks to targeted listed mutation categories, records known limitations, and records the honest Phase 5 status; baseline notes it is not hash-verified | `examples/README.md`; this file |
| 12 | 01 | §2.4 claimed both library default and research paths call Savitzky–Golay | contradicts §2.3 and `config.py`; library default is `moving_average` W=5, research is `savgol` 15/3 | §2.4 corrected to name moving average for the library default and Savitzky–Golay for the research path; Table 3.1 captions in 01/02/03 state that the research path is the configuration used by the volume's frozen results/replay, not a library default | `config.py:28-31,52-57`; builders 01–03 |
| 13 | 00 | chain assertions missed window endpoint 9.000→9.001, reversed `errors_s`, changed `features[0][0]`, and `scores[1]` shift | window was formatted to one decimal before checking; summary arrays were only range/length/dimension checked; Table 2.1 read unverified summary scores | Build-time and runtime cells assert raw window endpoints, sample indices, and `(end-start)*fs == n_samples` exactly; `errors_s` (detection order), top-level `features` and `scores` are compared elementwise with per-event live recomputation (≤1e-9/≤1e-12); Table 2.1 renders the verified computed scores | `build_00_overview.py`; mutation tests |
| 14 | 03 / checkers | duplicate CHAIN keys, silent missing wordlist, overbroad badge exemption, invalid-escape syntax warnings | repeated `key=` overwrote by last value; explicit nonexistent `ANONYMITY_WORDS_FILE` passed with zero entries; badge regex exempted any owner/`.ipynb` filename; non-raw f-string contained `\mu` | `parse_chain`/`parse_chain_line` raise on duplicate keys; missing explicit wordlist exits 1; badge allowlist requires exact owner + registered filenames and flags other complete badge links; Table 4.2 block is a raw f-string; builders compile clean under `python -W error` | `check_chain.py`; `_common.py`; `check_anonymity.py`; `build_03_classify.py` |
| 15 | 01/00/03 | figure text overlaps | 01 Fig 4.1 upper legend covered a data point; 00 Fig 1.1 lower `\hat{x}_e` label overlapped the denoise box edge; 03 Fig 4.1 inset y-tick labels were crossed by the main y-axis | 01 legend moved outside above axes; 00 label moved down; 03 inset shifted right; figure cells assert legend/title/box/tick bounding boxes with printed boundary clearances; all figures inspected visually and measured | builders 00/01/03; figure boundary measurements |
| 16 | 01 / frozen artifact | legacy `library_default` label on `savgol_default`; cycle-spinning evaluation scope | frozen `run_frozen.py`/`frozen_results.json` labels `savgol_default` as `library_default` (historical naming); §2.4 said cycle spinning was only evaluated in §5 while §4 already displays it | Baseline and 01 zh/en add an explicit historical-naming note (semantic layer = controlled variant at function defaults W=11/p=2; library default path = moving average W=5); §2.4 wording now states §4 displays the controlled experimental result and §5 summarizes the ablation; frozen strings untouched | `run_frozen.py:84-95`; `frozen_results.json`; builders 01 |


## D. Terminology and notation

### D.1 Bilingual terminology table (drives both locales of Volume 01)

| English term | unified Chinese term | notes |
|---|---|---|
| denoising | 去噪 | module 01 |
| moving average | 移动平均 | not "滑动平均" in headings |
| Savitzky–Golay filter | Savitzky–Golay 滤波器 | proper name retained |
| wavelet soft thresholding | 小波软阈值 | shrinkage operator |
| signal-to-noise ratio (SNR) | 信噪比（SNR） | first use with abbreviation |
| SNR improvement | 信噪比提升 | ΔSNR in dB |
| Haar transform | Haar 变换 | orthonormal DWT |
| cycle spinning | 循环平移 | opt-in experimental |
| translational invariance | 平移不变性 | |
| burst event | 猝发事件 | transient bursts |
| RMS envelope | 均方根包络 | detection statistic |
| fixed threshold | 固定阈值 | |
| adaptive threshold | 自适应阈值 | median + k·1.4826·MAD |
| median absolute deviation (MAD) | 中位绝对偏差（MAD） | about the median; zero-centred scale uses median(\|d_1\|) |
| peak detection | 峰值检测 | |
| precision | 精确率 | |
| recall | 召回率 | |
| F1 score | F1 分数 | |
| event classification | 事件分类 | module 03 |
| feature extraction | 特征提取 | |
| linear discriminant analysis (LDA) | 线性判别分析（LDA） | |
| closed-form solution | 闭式解 | |
| function default parameters | 函数默认参数 | layer 1 |
| library default execution path | 库默认执行路径 | layer 2 |
| research execution path | 研究执行路径 | layer 3 |
| controlled variant | 受控变体 | layer 4 |
| opt-in experimental feature | 需显式开启的实验特性 | declared, never default |
| diagnostic experiment | 诊断实验 | layer 5 |
| historical tier | 历史层级 | T0/T1/T2 |
| chain excerpt | 链式片段 | half-open `[7.0, 9.0)` s replay |
| replay boundary | 重放边界 | overview table |
| evidence tier | 证据层级 | exploratory synthetic |

### D.2 Suite-wide symbol table

| symbol | meaning | code variable |
|---|---|---|
| $x[n]$ | noisy input signal | `noisy`, `x` |
| $s[n]$ | clean reference signal | `clean`, `reference` |
| $\varepsilon[n]$ | additive noise | `noisy - clean` |
| $d[n]$ | denoised signal | `denoised`, `den_w` |
| $x_e[n]$ | frozen chain excerpt (length $N_w=2000$) | `raw_w`, `RAW_W` |
| $\hat{x}_e[n]$ | window-local denoised excerpt | `den_w` |
| $f_s$ | sampling rate (1000 Hz) | `fs_hz` |
| $W$ | smoothing window length (samples) | `window`, `ma_window` |
| $L$ | Haar decomposition levels | `level` |
| $c$ | threshold scale multiplier | `threshold_scale` |
| $\hat{\sigma}$ | noise-scale estimate from finest Haar detail | `sigma_hat` |
| $\lambda$ | soft-threshold level | `threshold` |
| $E[n]$ | RMS envelope | `env` |
| $\tau_{\mathrm{fix}},\ \tau_{\mathrm{adpt}}$ | fixed / adaptive threshold | `threshold`, `fixed_threshold` |
| $k$ | MAD multiplier | `mad_k` |
| $\mathrm{tol}$ | matching tolerance (0.10 s) | `tolerance_s` |
| $t_k,\ \hat{t}_k$ | true / detected event times | `time_s`, `det_times` |
| $T_0,T_1,T_2$ | historical tiers | `tier` |
| $\mathbf{x}_k$ (Vol. 00) / $\mathbf{x}_w$ (Vol. 03) | event feature vector at event $k$ / for window $w$ | `features`, `feats` |
| $H$ | feature half-window (s); research path 0.12 s, library path 0.10 s | `half_window_s` |
| $\mu_c$ | class-$c$ feature mean | `mean0`, `mean1` |
| $\mathbf{S}_W$ | pooled within-class covariance | `pooled` |
| $\mathbf{w}, b$ | LDA weight vector and intercept | `weights`, `intercept` |
| $z$ | LDA decision score $\mathbf{w}^\top\mathbf{x}_k+b$ | `score` |
| $\hat{y}_k$ | predicted binary label (A=0, B=1) | `pred_label` |

## E. Evidence appendix

### E.1 Recomputation log

Command (run from the repository root with the project environment first on
`PATH`, `OMP_NUM_THREADS=2`):

```bash
python examples/toyrepo/experiments/run_frozen.py
```

Output (abridged): noisy SNR −0.934320 dB; denoise SNR improvements
6.822446 (moving average W=5, library default path), 6.649947 (controlled
variant: function-default SavGol 11/2), 8.016844 (research path: SavGol 15/3),
7.179355 (controlled variant: wavelet L=3 c=0.5), 9.838524 (controlled
opt-in experimental: wavelet + cycle spinning); detection F1 T0=0.914286,
T1=0.967742, T2=1.000000; conditional test accuracy T0=T1=T2=1.000000
(n=8/7/8); chain SNR improvement 7.961184 dB, detections `[7.334, 8.264] s`,
errors `[0.016, 0.014] s`, labels `['B', 'A']`, accuracy 1.000000; chain
detections match the full-record T2 subset (exact within 1e-12 s); chain
features match the headline T2 dataset (within 1e-12). Re-running `run_frozen.py`
with unchanged sources reproduces byte-identical frozen files: the npz uses
fixed zip timestamps and is hashed from the written npz file; JSON
results/manifest are serialised as explicit UTF-8 bytes with LF newlines and
written with `write_bytes`, and the results hash is computed from those same
in-memory bytes (not re-read from disk).

Environment used for the frozen run and notebook builds: Python 3.11.15,
NumPy 2.2.6, SciPy 1.17.1, Matplotlib 3.11.2, nbformat 5.11.1, nbclient 0.11.0,
ipykernel 7.4.0.

### E.2 Hash manifest (`toyrepo/experiments/frozen_manifest.json`)

| file (relative to `examples/`) | SHA-256 |
|---|---|
| `toyrepo/experiments/frozen_results.json` | `f6836d10f1043b719409a7520f9cdb3488facb59434a7708c5f0d736e6aa55fd` |
| `toyrepo/experiments/frozen_signal.npz` | `5d4371a2432198f331dc0e61129ff99a726d3bad8263327f7013a1ff76bb20d1` |
| `toyrepo/experiments/run_frozen.py` | `ff3a8d5457782a4b139750c25f8e81f7d1b82556541d02f5baf58361fc028673` |
| `toyrepo/toyreg/__init__.py` | `7018ad2cf435f61a62f7e1d3989739f82de9e59f88f8c660819d015a813f7772` |
| `toyrepo/toyreg/classify.py` | `31b0e49f96c568f09a10b26b9476dd87f120e48c05ab2bc3fec104d555b42954` |
| `toyrepo/toyreg/config.py` | `b6d06d87f78bb9c4d3f67c43a9af3560c8c3ea0d098f5f9000c8d66affcd1b5b` |
| `toyrepo/toyreg/denoise.py` | `f8a9bfb5a131e5b8bbce0e5157878cdf1941e291de2e0420dd9d85f7919c15b2` |
| `toyrepo/toyreg/detect.py` | `93cc244f012bbb1dc39d0028b6f551e7bc156acbaac3fb74f20378b95ffe1a48` |
| `toyrepo/toyreg/evaluate.py` | `24d75f2228ac87340bd9b5c7613ff34530b2344059390695e609943fbae01604` |
| `toyrepo/toyreg/pipeline.py` | `9ac8fe14a427d9d2fc41cb2dd84a85cba37d64e32315d67a6dcf48edf9e293ec` |
| `toyrepo/toyreg/signals.py` | `a3eda7b1d227bd7eba08b865fa3a3ade854d3c5d692b466c63a80d3b78b1d4e2` |

### E.3 Builder assertions (planned and enforced)

- Every builder loads `frozen_manifest.json` and verifies every file listed
  there against disk by SHA-256 before slicing source or loading data. The
  builders do **not** verify a hash of `baseline.md`; this file is a
  human-maintained record.
- Build-time recomputation (via `toyreg` functions on `frozen_signal.npz`)
  must equal the corresponding `frozen_results.json` values within 1e-9 or
  1e-12; every headline number rendered in markdown tables comes from the
  frozen results or from build-time values asserted against them.
- Frozen inputs, frozen payloads, and manifest-listed files use strict SHA-256
  checks. Recomputed metrics and arrays use numerical tolerances. Byte-level
  hashes of recomputed outputs are used only for same-run front-end equality
  (e.g., T1 vs T2); recomputed output hashes are never compared across
  environments with frozen snapshots.
- Notebook runtime cells re-assert the same numbers from the embedded payloads
  (with length/dimension/count-sum checks where applicable, exact raw window
  endpoint/sample-index/sampling-rate relations, and elementwise comparisons
  of summary `errors_s`, `features`, and `scores` against per-event
  recomputation) and print standardized `CHAIN 0N ...` lines with the common
  window `[7.0,9.0)s`; `examples/check_chain.py` parses the saved lines,
  rejects duplicate keys, and compares the common window and every field of
  the explicit module field lists; `examples/check_parity.py` enforces the
  bilingual gates of `style-contract.md` §2. `examples/check_anonymity.py`
  fails on an explicitly specified missing wordlist file and exempts only
  complete Colab badge links with the exact owner and registered notebook
  filenames.
- Source slices are verbatim (AST-extracted function text); the overview
  extracts function slices from the finalized module notebooks by function
  content and records their hashes in its appendix.
