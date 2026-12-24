# repo-to-notebooks — synthetic demonstration suite (toyreg)

This directory contains a complete, fully synthetic and anonymous demo of the
`repo-to-notebooks` workflow (phases 0–6; phase 7 packaging is represented by
this README plus the saved notebooks and verification scripts). The toy
repository `toyreg` processes a deterministic 12 s synthetic signal (1 kHz,
multi-sine baseline + Gaussian noise + 16 burst events) with pure
NumPy/SciPy/Matplotlib.

> **数据范围警告 / Data-scope warning.** All data are synthetic and generated
> from one fixed seed (`20261219`); all numbers are exploratory synthetic
> evidence, not measurements on real recordings. Full-record metrics and
> chain-excerpt `[7.0, 9.0)` s metrics are separate protocols and must never be
> merged. Classification accuracy is conditional on each tier's matched
> detections and is not an end-to-end accuracy.

## What is demonstrated

| Skill phase | Artifact |
|---|---|
| 0 Decomposition | suite plan in [`style-contract.md`](style-contract.md) §1 (overview + 3 module volumes, 01 bilingual) |
| 1 Fact baseline | [`baseline.md`](baseline.md) with file:line evidence, five configuration layers, opt-in feature, stale-docstring erratum, tier metadata matrix, hashes |
| 2 Style contract | [`style-contract.md`](style-contract.md) (academic register, numbering, Okabe–Ito palette, verified references, bilingual parity gates) |
| 3 Build volumes | [`builders/build_01_denoise.py`](builders/build_01_denoise.py), [`builders/build_02_detect.py`](builders/build_02_detect.py), [`builders/build_03_classify.py`](builders/build_03_classify.py) |
| 4 Overview | [`builders/build_00_overview.py`](builders/build_00_overview.py) — extracts slices from finalized module notebooks, live chain with contracts and assertions |
| 5 Rigor review | three kinds of verification are kept distinct. **Automated gates**: build-time recomputation and assertion, runtime assertions, mutation tests of key assertion classes, `audit_notebook.py`, `check_parity.py`, `check_chain.py`, `check_anonymity.py` (generic checks plus a locally injected private word list; an explicitly named missing wordlist fails). **Manual checks**: visual inspection plus text-boundary measurement of every figure and verification of references against Crossref DOI records. **Independent review**: sixteen independent Codex review rounds have been completed (C1–C4 were confirmed closed in round two; later rounds raised and led to fixes for table rendering, per-volume assertions, scanner boundaries, figure boundaries, cell-bound registries, independent recomputation, render-time snapshot isolation, table parsing, sign normalisation, and query/unit boundary semantics); the final post-round-16 fixes (explicit path-assignment fields following Chinese brackets and the fullwidth vertical-bar terminator in the system-font whitelist) are applied and re-verified. Stale docstring handled as prose erratum in Volume 02 §2.3 (cross-referenced in 00/03) |
| 6 Platform + Colab | Colab guard cell, GitHub-Colab badges, CPU default, CJK font chain, static audit 0 FAIL, saved outputs |

## Contents

```
baseline.md                 fact baseline (phase 1)
style-contract.md           style contract (phase 2)
.gitignore                  ignores local private word list and caches
toyrepo/
  README.md                 toy repository overview and design notes
  toyreg/                   synthetic signal-processing package (7 modules)
  experiments/
    run_frozen.py           regenerates frozen artifacts + SHA-256 manifest
    frozen_signal.npz       deterministic data-only npz (noisy, clean)
    frozen_results.json     frozen metrics, metadata diffs, chain values
    frozen_manifest.json    SHA-256 manifest of artifacts and sources
builders/
  _common.py                shared slice/payload/execution/parity helpers
  build_01_denoise.py       builds 01_denoise.zh.ipynb + 01_denoise.en.ipynb
  build_02_detect.py        builds 02_detect.ipynb
  build_03_classify.py      builds 03_classify.ipynb
  build_00_overview.py      builds 00_overview.ipynb (run last)
notebooks/
  00_overview.ipynb         overview + live end-to-end chain + T0–T2 matrix
  01_denoise.zh.ipynb       bilingual pair: Chinese
  01_denoise.en.ipynb       bilingual pair: English
  02_detect.ipynb           event detection (fixed vs adaptive threshold)
  03_classify.ipynb         event classification (features + closed-form LDA)
check_parity.py             bilingual parity gates (structure / slices / AST / numbers)
check_chain.py              chain-line consistency across 00/01/02/03 (common window and explicit field lists)
check_anonymity.py          generic path/email scan plus locally injected private word list (missing explicit wordlist fails; badge allowlist is exact owner + registered notebook filenames)
```

## Regenerating the suite

Tested environment: Python 3.11.15, NumPy 2.2.6, SciPy 1.17.1, Matplotlib
3.11.2, nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.4.0 (macOS CPU).

```bash
export PATH=/path/to/venv/bin:$PATH
export OMP_NUM_THREADS=2
python examples/toyrepo/experiments/run_frozen.py
python examples/builders/build_01_denoise.py
python examples/builders/build_02_detect.py
python examples/builders/build_03_classify.py
python examples/builders/build_00_overview.py   # must run last
```

`build_00_overview.py` extracts its function slices from the finalized module
notebooks by function content (AST), verifies them against the toyreg source,
and cross-checks the module notebooks' saved `CHAIN` lines; re-run it whenever
a module volume is rebuilt. Generated notebooks are never hand-edited.

The Colab badges in the notebooks are complete markdown links to the public
repository path `examples/notebooks/<file>` using the standard Colab GitHub
URL; runs are offline otherwise (no network or external files).

## Verification

From the repository root, run `python scripts/check_examples.py` with `nbformat`
installed. It checks for all five named notebooks, audits the saved cells and
outputs, and runs the three checks below. A missing notebook or a failed check
returns a nonzero status. It leaves the notebook files untouched and uses the
existing anonymity settings. With no local word list or environment override,
the privacy scan runs its generic checks only.

Run `python -m unittest discover -s tests -v` for the audit regression tests.
For individual diagnostics, use the following commands.

```bash
python scripts/audit_notebook.py examples/notebooks/*.ipynb
python examples/check_parity.py
python examples/check_chain.py
python examples/check_anonymity.py   # generic checks only
# Private word list injected locally, never committed:
# ANONYMITY_WORDS_FILE=/path/to/private_words.txt python examples/check_anonymity.py
# (or ANONYMITY_EXTRA_WORDS="word1,word2", or the git-ignored
#  examples/.anonymity_words.local, which is picked up automatically if present)
```

Expected: audit 0 FAIL on all five notebooks; parity PASS (identical cells,
slices, teaching AST, numbering, numeric outputs, `CHAIN 01` line); chain PASS
(`00` equals `01`/`02`/`03` on the common window `[7.0,9.0)s`, duplicate keys
are rejected, and every shared field of the explicit field lists matches);
anonymity PASS (no private vocabulary is stored in the public package; the
GitHub owner string is allowed only inside complete Colab badge links whose
filename is in the explicit whitelist; an explicitly specified nonexistent
wordlist file exits with failure).

## Verification boundaries

- **Automated gates**: all five notebooks were fully rebuilt and re-run on
  macOS (Python 3.11.15, CPU). Build-time assertions verify the frozen
  manifest/inputs and recompute:
  - Volume 01: full-record denoise rows (live recomputed values stored by
    method key for registry use), chain SNR values, raw window
    endpoints/sample indices/fs relation, raw/clean excerpt SHA-256 digests,
    and an immutable method-key label catalog kept separate from the rendered
    label list; the Table 5.2 relative-value baseline is frozen from the
    research-method snapshot rather than read from the render variable
    `ref_imp`;
  - Volume 02: tier detection metrics; all four controlled 2×2 ablation rows
    independently recomputed (detected times, counts, precision/recall/F1);
    window-local diagnostic fully recomputed (threshold, detected times,
    counts, precision/recall/F1); chain detections/`errors_s`; raw window
    endpoints/indices/fs relation; deep-copied render views and expected
    snapshots frozen before rendering;
  - Volume 03: upstream detection counts/detected times for T0–T2 reconciled
    independently against the frozen detect tiers; per-tier classification
    metrics/LDA fits/feature statistics, chain features/scores/`times_s`/
    labels/`errors_s`, chain LDA weight/intercept copies against the live T2
    model, raw window endpoints/indices/fs relation, and deep-copied expected
    snapshots frozen before rendering;
  - Volume 00: chain stage values; LDA copies (`lda_model`, `chain.lda_weights`,
    `chain.lda_intercept`), per-event scores, and summary scores reconciled
    directly against the recomputed T2 model; per-value recomputation of the
    T0–T2 tier matrix against frozen results; and frozen snapshots for Tables
    2.1, 4.1, and 4.2 (Table 2.1 scores use the live-T2 score snapshot rather
    than the mutable render variable).

  **Rendered-table registry**: each builder freezes an independent deep-copied
  snapshot of expected values before rendering and binds an expected header
  sequence and row cells by `(table, row key, column index, numeric
  position)`; the registry reads only the frozen snapshot, not mutable render
  objects. Before execution it parses the generated markdown for the listed
  result tables — 00 Tables 2.1, 4.1, 4.2; 01 Tables 4.1, 4.2, 5.1, 5.2
  (separate zh/en); 02 Tables 4.1, 4.2, 5.1, 5.2; 03 Tables 4.1, 4.2, 4.3,
  5.1. Expected values come from independently recomputed / frozen-verified
  snapshots (for 01, bound by method key with an independent label catalog,
  explicit render-label order check, and a relative-value baseline derived
  from the frozen research-method snapshot rather than the mutable `ref_imp`;
  for 00/02/03 from live recomputation or verified tier/model snapshots). The markdown parser removes exactly one
  outer pipe per line end, preserving any interior empty cell, and enforces
  equal column counts across header, separator, and every data row. Required
  headers are compared in order, row keys must match exactly (no
  missing/extra/duplicate rows), and each cell in a listed result table must
  contain exactly its bound numeric tokens in order within display-precision
  tolerance. Computed values retain the display-precision tolerance; cells
  bound as contract constants use bind-time precision metadata rather than
  tolerance derived from the rendered text. Canonical contract values
  (`exact_cols`, 94 values across the result tables) require exact decimal
  equality; 8 computed threshold positions (including the Table 4.2 Detect
  threshold added in this round) use explicit six-decimal `exact_positions`
  precision metadata stored at binding time, and
  rendered tokens can only tighten this tolerance through extra displayed
  digits, never relax it. Mixed cells bind exact rules per numeric position
  (for example the Table 4.2 Detect threshold position is exact to six
  decimals while the remaining positions keep computed tolerance). Thus
  `1e-12` accepts `1e-12` and `0.0000000000010` but rejects `0.000000`,
  `0.0`, `0e-11`, `0`, `0.0000000000020`, and `2e-12`; `0.05s` rejects `0.1s`
  and `0.10s`; and threshold `0.804650` accepts the rounded display and the
  correctly rounded twelve-digit control `0.804649513932` while rejecting the
  truncated `0.804649513931` and the last-digit change `0.804651`. In addition,
  `unit_positions` binds expected unit semantics per numeric position,
  including bracket-array suffix units (`[...] s` for detection/truth/error/
  classification time arrays) and explicit empty-unit/proportion positions
  (accuracy, precision, recall, and F1). Explicit units are compared
  case-sensitively (`0.05s` rejects `0.05ms`; `dB` rejects `db`), and literal
  unit positions also reject non-terminator local suffixes. Explicit-unit
  positions require the complete unit token to end at a legal terminator
  (end-of-string, whitespace, sentence punctuation followed by a non-word
  character/end, or a structural delimiter); a direct continuation stays
  attached to the unit token and fails, so `0.05 s/sample`, `7.961184 dB/Hz`,
  and array `[...] s/sample` are rejected while correct `0.05 s`,
  `7.961184 dB`, and `[...] s` pass. All 21 explicit-unit positions (9
  single-value plus 6 two-element arrays = 12 array positions) were covered.
  Unit validation is a targeted check for these listed unit/suffix categories,
  not a claim of exhaustive parsing for arbitrary natural-language or unit
  constructs. At empty-unit
  bound positions the numeric core may not be followed by any non-terminator
  suffix regardless of whether the suffix is in a known unit list: adjacent
  or space-separated letters, CJK, or unit words (`bps`, `bp`,
  `basis points`, `万`, `per cent`, `ppm`, `‰`, `％`, `%`, and similar)
  all fail, while end-of-string, trailing whitespace, sentence punctuation
  followed by a non-alphanumeric or string end (`.`/`。`), and structural
  delimiters (comma, semicolon, brackets, table pipe, backticks) terminate
  the token. Numeric core matching is atomic, so unrecognized adjacent
  suffixes such as `k`/`bps` fail by token-count mismatch rather than
  backtracking to a numeric prefix. Thus `2.5k`, `1.5bps`,
  `1.000000 bps`, `1.000000 bp`, `1.000000 basis points`, `2万`,
  `1.000000 per cent`, double-space `%`/`ppm`/`‰`/`％` forms,
  `1.000000%`, `1.000000%.`, `1.000000‰`, and `1.000000％` fail while `2`,
  `1.000000`, `1.000000.`, and `1e-12 s.` pass; positions without unit
  metadata retain the prior count/precision behaviour (for example an unbound
  `TP 2 ppm` still passes). All 58 current empty-unit bound positions
  (56 earlier plus two new P/R/F1 positions) reject `‰`/`％` and double-space/
  ratio suffixes (116 and 406 direct mutation checks respectively) and reject
  arbitrary non-terminator suffixes such as `bps`/`bp`/`basis points`/`万`
  (232 specified checks; 290 including both spaced and unspaced `万`), and all
  79 unit-bound positions pass normal rendering (including the 65 earlier
  correct-unit positions).
  Computed-value tolerance now uses one unified rule for decimal and scientific
  displays — half a unit in the last mantissa digit scaled by the exponent
  (with the shared 1e-6 cap and additive tick) — so equivalent forms such as
  `0.914286` / `9.14286e-01`, `7.961184` / `7.961184e+00`, and `0.666667` /
  `6.66667e-01` share tolerance; 156 six-decimal computed values converted to
  scientific form pass, all 312 precision-increase controls obtained by
  re-rounding the true value to the target precision pass, while among 312
  direct zero-padding controls 119 remain within target precision and pass
  and 193 exceed tolerance and are correctly rejected, and 504 last-digit
  mutations are rejected. Before comparison, the actual token value, expected
  value, and token tolerance must each satisfy `math.isfinite`; non-finite
  values (for example `1e309` or `-1e309`) fail immediately. Before extraction, HTML
  entities are decoded, U+2212 and U+FF0D are mapped to ASCII `-` (en-dash is
  not a sign), and markdown emphasis markers (`*`/`**`/`_`/`__`) are removed
  so a sign separated from its digits is still parsed; unit-adjacent tokens
  such as `0.75s` are extracted, while hex-hash tokens and `SHA-256`
  identifiers are excluded. All 36 numbered tables across the five notebooks
  are parsed structurally by this parser; notation/configuration/provenance
  tables (Tables 1.1, 1.2, 3.1, A.1) and Volume 03 Table 2.1 (feature
  definitions) are not bound by the numeric-value registry and are covered
  only by structural and parity checks.

  **Known limitation (declared boundaries)**: the following are explicit
  natural-language/formatting boundaries rather than unstated guarantees:
  (1) a minus sign separated from digits by whitespace inside emphasis markers
  (for example `− **1.000000**` or `&minus;&nbsp;**…**`) may be read as a
  positive token; (2) a Windows drive-letter path immediately preceded by CJK
  body text (no whitespace or punctuation boundary before the drive letter,
  e.g. a CJK sentence directly followed by `在C:\...`) is missed by the
  word-boundary rule; (3) field splitting resets quote/bracket nesting at
  line boundaries, so arbitrary multi-line quoted CSV fields or deeply nested
  structural encodings are not claimed; (4) Chinese-bracket path detection
  covers explicit `label=path` / `label:path` assignments (ASCII or fullwidth
  colon, optional whitespace) immediately following a Chinese opening or
  closing bracket when the value is a local absolute path or `file:` URI, so
  bare local paths, labels separated by other natural-language punctuation or
  prose after Chinese brackets, and other paraphrase forms remain outside
  this declared boundary and may still be read as part of a URL path; and
  (5) explicit-unit validation treats whitespace after the unit token as a
  legal terminator, so direct continuations such as `/sample` or `/Hz` are
  rejected while continuation-like text separated by whitespace is treated as
  trailing prose.

  **Length-first comparison helpers**: `assert_same_shape`,
  `assert_close_sequence`, and `assert_equal_sequence` are provided by
  `_common.py` (and in each notebook's setup cell); all elementwise builder
  and runtime comparisons use them so length/shape is asserted before
  comparison, with count fields cross-checked against array lengths. Remaining
  `zip` loops in 01 Table 5.2 and 03 figure code have explicit row/array length
  assertions and `strict=True`. Runtime cells assert the printed metrics and
  chain hand-offs listed in each volume's tables; this covers the stated
  fields, verified result tables, and chain contracts, not an unstated
  whole-object equality claim for every metadata or prose field. `audit_notebook.py`
  reports 0 FAIL; `check_parity.py`, `check_chain.py`, and
  `check_anonymity.py` pass. The mutation evidence is a **targeted mutation
  set** covering the listed assertion classes and reviewer-reported
  regressions (plus selected self-designed cases), not a proof of robustness
  against arbitrary malicious tampering or every possible encoding/formatting
  variation; the repository does not claim exhaustive adversarial completeness.

  **Anonymity scan**: `check_anonymity.py` recursively traverses all raw
  string values in the decoded `.ipynb` JSON (notebook/cell metadata, authors,
  attachments, dictionary keys, and all MIME output payloads including
  `text/html`, `text/markdown`, `image/svg+xml`, and nested
  `application/json`) without reserialising non-string JSON values. Joining
  string arrays is decided by the **full notebook JSON path**: only
  `cells[].source`, `cells[].outputs[].text`,
  `cells[].outputs[].data[<text MIME>]` (for `text/*`, `image/svg+xml`, etc.),
  and `cells[].attachments[<name>][<text MIME>]` are joined as one logical
  field so a legal badge split across source strings is recognised. Any
  same-named array nested inside `application/json` or metadata (for example
  nested `text`, `source`, `files`, or `tags`) is scanned element by element
  with its own boundaries intact. URL/owner checks unescape HTML entities, restore
  JSON unicode/slash escapes, fold case, collapse repeated slashes, and
  normalise the Colab host by stripping trailing root dots and ports before
  matching; legal complete badges are stripped after the same normalisation.
  A raw-JSON escape-token pass supplements the decoded scan only for escaped
  literals not already present verbatim in a decoded field, preserving the
  same field-level badge exemption. Absolute-path checks first run on the
  already JSON-decoded text without a second literal `\uXXXX` unescape pass
  (preserving legal Windows directory segments that literally start with
  backslash-u), then supplement with the fully normalised text and merge the
  results. Windows drive-letter matching accepts both forward and backslash
  separators (including mixed separators), with an explicit whitelist for
  Windows system font directory paths used by `assets/plot_style.py`; the
  whitelist normalises doubled backslashes, allows spaces and CJK characters in
  font filenames, and requires the font extension to end at a string/quote/
  whitespace/delimiter/sentence-punctuation boundary including ASCII `! ? : ; ,`,
  Chinese comma, and table pipe while still rejecting `.ttc.bak`,
  `.ttc.备份`, and non-system font directories (dot-terminated extensions
  check Unicode word characters after the dot). Linux user-home and `/users`
  prefix matching requires an absolute-start boundary (not preceded by
  Unicode word characters including CJK, or path/URL characters), rejects lone
  punctuation/whitespace prose, and exempts `http`/`https` network URLs.
  Path scanning first splits text at top-level CSV/list delimiters (comma,
  semicolon, table `|`, and fullwidth equivalents) outside quotes, brackets,
  and URL query content, then classifies each field independently: a network
  URL field is exempt (with IPv6 hosts such as `[::1]` supported), a `file:`
  URI field is reduced to its local path and checked (empty host, `localhost`,
  and UNC server forms), a local absolute-path field is checked, and other
  fields receive the regular URL/query mask scan. A query comma followed by a
  new field-like token (a `file:` URI, network URL, absolute path, or
  label-prefixed path) splits at the field boundary instead of swallowing the
  next field; valid query comma forms such as
  `[link](https://example.org/search?fields=id,name&next=/users/42)` and a
  second CSV IPv6 URL field remain inside their URL fields and pass. Chinese
  brackets can appear legitimately inside URL paths (a parenthetical note in a
  URL slug); rather than treating all Chinese brackets as URL terminators,
  an explicit `label=path` / `label:path` assignment immediately following a
  Chinese opening or closing bracket is split into its own field for
  independent checking when its value starts with a local absolute path or
  `file:` URI. The system-font whitelist extension boundary also includes the
  fullwidth vertical bar `｜` alongside ASCII `|`. `file:` URIs are
  treated as local paths to check including UNC `file://server/...` forms
  while anchoring the `file:` protocol with hyphen/dot exclusions so
  `OutputFile:`/`input_file:`/`LogFile:`/`output-file:`/`log.file:` are not
  rewritten into relative paths, and `/home` is still checked after
  PATH-style colon/semicolon separators and label prefixes such as `Output:`.
  Therefore relative links, CJK directory prefixes, URL paths, and bare prose
  mentions are not false positives while underscore/digit/CJK user directories
  and `/users` absolute paths remain detected. Tested negative cases include metadata
  author name/email, cell-metadata absolute path, SVG output email,
  `application/json` newline + Windows path, forward-slash/mixed Windows drive
  paths (with legal system-font paths whitelisted), Linux user-home prefixes
  starting with underscore/digits/CJK and legal Windows backslash-u directory
  paths across multiple serializations, PATH/list/label and `file:` URI path
  contexts, anchored file-label and UNC `file://server` forms, table-adjacent
  URL/path and semicolon/fullwidth-punctuation-separated URL/path cases,
  CSV query-tail fields (bare path, `output-file:` label, and `file:` URIs
  with empty host, `localhost`, and UNC server forms), Chinese-bracket path
  assignments (round/square brackets, inside/after bracket, with/without
  query, `=`/`:` separators, local/Windows/`file:` paths), fullwidth
  vertical-bar font boundaries and real paths after `｜`, second-URL IPv6 and
  valid query-comma URL controls, CJK-prefixed relative/URL `/home` and
  `/users` controls across multiple serializations, font raw/escaped/
  space-name/CJK/sentence-punctuation/Chinese-comma/table-pipe/ASCII-punctuation/
  bad-extension cases, independent `tags`/`files` and nested
  `application/json` `text`/`source` arrays across multiple serializations,
  HTML-entity owner, trailing-root-dot domain, root-dot+port, uppercase
  domain, `:443`, `\u0054` owner escape, `\/` bare URL, other-owner variants,
  standalone owner string, and non-whitelisted filename badges; plaintext and
  escaped-equivalent objects were checked to produce identical outputs. Tested
  positive cases include legal badges (inline, split-source, split after
  `:443`, escaped slash/owner first-letter/HTML-entity/root-dot variants),
  Chinese-bracket URL slugs such as `https://example.org/报告（新版）/users/42`,
  fullwidth-pipe font strings, genuine continuous-text cells/outputs/attachments across
  seven field scenarios, non-string JSON outputs, clean copies, and
  public/private-wordlist scans; an exhaustive split-position sample covered
  1,222 legal badge split cases, 12 independent-array contexts and the new
  path cases were tested across multiple equivalent serializations with
  identical outputs, 17 sign/scientific-notation controls were checked, a
  204-mutation exact-contract last-digit regression sample was rejected, and
  the computed-value scientific equivalence/504 last-digit regression controls
  were checked. The scan
  is pattern-based: the anonymity scan and unit validation are exemplary
  targeted tools checked against the listed mutation categories; no
  adversarial completeness is claimed for arbitrary natural-language
  phrasing, CSV/URL structures, bracket/quoting nesting, encodings or
  obfuscations, or rendering contexts. Mutation tests for pre-render snapshot
  isolation, label/key separation, relative-baseline freeze, table parser
  boundaries, exact contract-constant tolerance checks, bold/entity minus signs,
  non-finite numeric tokens, Unicode-minus signs, simulated re-freezing,
  residual zip/length cases, chain LDA copies,
  upstream detection counts, first-use terminology, and figure-boundary cases
  are all caught.
- **Manual checks**: figures were inspected visually (font size ≥ 8 pt,
  legend/label placement, insets), with text-boundary measurements confirming
  no legend/label/inset-tick overlap, and references were checked against
  Crossref DOI records.
- **Independent review**: sixteen independent Codex review rounds are complete
  (C1–C4 verified closed in the second round); the final post-round-16 fixes
  (Chinese-bracket explicit path-assignment fields and the fullwidth
  vertical-bar font terminator) are applied and re-verified against the
  listed positive/negative controls, four serializations each, with full
  regression green. These checks are scoped to the recorded categories and
  known limitations, not an adversarial-completeness guarantee.
- **Platform boundary**: Windows/Linux/Colab are covered by a static audit with
  0 hits, portable patterns, and explicit per-OS install instructions in each
  volume's §3.4, not by on-device testing.
