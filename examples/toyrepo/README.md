# toyreg — a synthetic signal-processing toy repository

`toyreg` is the fully synthetic, anonymous demonstration repository used by the
`repo-to-notebooks` example suite under `examples/`. It exists to show every
workflow phase of the skill: fact baseline, style contract, builder-generated
notebooks with verbatim source slices, embedded frozen data, five-layer
configuration discipline, historical tier metadata, stale-docstring errata,
bilingual parity, and an end-to-end overview chain.

## Contents

```
toyreg/
  config.py     # configuration layers (function defaults / library / research / experimental), tier metadata
  signals.py    # deterministic synthetic generator (multi-sine + noise + burst events)
  denoise.py    # moving average, Savitzky-Golay, Haar wavelet soft thresholding
  detect.py     # RMS envelope, fixed and adaptive (median/MAD) threshold detection
  classify.py   # event features, closed-form Fisher LDA, conditional evaluation
  evaluate.py   # SNR, matching, precision/recall/F1
  pipeline.py   # tiered pipeline T0/T1/T2, metadata diff, hashing
experiments/
  run_frozen.py       # regenerates the frozen artifacts below
  frozen_signal.npz   # deterministic noisy/clean arrays (allow_pickle=False)
  frozen_results.json # frozen metrics, tier metadata, chain replay values
  frozen_manifest.json# SHA-256 manifest of artifacts and source files
```

## Data

All data are synthetic and generated from a single fixed seed (`20261219`):
12 s at 1 kHz, four low-frequency baseline tones, additive white Gaussian
noise (`sigma = 0.55`), and sixteen transient burst events (two classes, A and
B; eight training events before 6 s and eight test events from 6 s onward).
No external data or external weight files are involved; notebook runs are offline (no network access).

## Configuration layers and opt-in experimental features

- **Function default parameters**: the signature defaults of individual
  functions (for example, `savgol_denoise` defaults to window 11 / order 2,
  and `extract_event_features` to a 0.10 s half-window while
  `build_event_dataset` defaults to 0.12 s).
- **Library default execution path** (`LIBRARY_DEFAULT_CONFIG`): the
  configuration a library user gets by default (moving-average denoising
  with window 5, fixed-threshold detection at 0.9, 0.10 s feature
  half-window).
- **Research execution path** (`RESEARCH_CONFIG`): the configuration used by
  the frozen results and tier T2 (Savitzky-Golay window 15 / order 3,
  adaptive threshold with `mad_k = 1.5`, 0.12 s feature half-window).
- **Controlled variants**: historical tiers T0/T1/T2, the function-default
  SavGol call, wavelet soft-thresholding with research parameters, and the
  opt-in experimental switch `experimental_cycle_spinning=True` in
  `wavelet_soft_threshold` (evaluated only in the Volume 01 ablation; not a
  default or tier).
- **Diagnostic experiments**: the window-local threshold re-estimation on
  the 2 s chain excerpt (reported in Volume 02, not used by the chain).

## Historical tiers

Tier metadata lives in `config.py::TIER_METADATA` and is diffed by
`pipeline.tier_metadata_diff()`:

| tier | denoise | detection |
|---|---|---|
| T0 | none (raw signal) | fixed threshold 0.9 |
| T1 | Savitzky-Golay 15 / 3 | fixed threshold 0.9 |
| T2 | Savitzky-Golay 15 / 3 | adaptive median/MAD, k = 1.5 |

## Known documentation issue

`detect.adaptive_threshold_detect` has a stale docstring: it says the threshold
is the envelope mean plus `mad_k` standard deviations, while the implementation
uses `median + mad_k * 1.4826 * MAD`. The code is authoritative; the notebooks
carry an explicit erratum instead of editing the source slice.

## Regenerating frozen artifacts

```bash
python examples/toyrepo/experiments/run_frozen.py
```

The npz writer uses fixed zip timestamps, so regenerate-and-compare hashes are
stable for unchanged source and environment.
