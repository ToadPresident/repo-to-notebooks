# toyreg Demonstration Suite — Style Contract

Fixed before any notebook prose is written. Applies to all five generated
notebooks; violations are defects.

## 1. Suite decomposition (Phase 0)

| vol | module | research question | materials | language | key experiments |
|---|---|---|---|---|---|
| `00_overview.ipynb` | integration | How do the toyreg stages compose on a short excerpt, and what historical tiers exist? | `[7.0, 9.0) s` excerpt of frozen signal; frozen T0–T2 results; LDA weights from 03 | `en` | pipeline figure; live denoise→detect→classify chain with contracts and assertions; compact tier matrix |
| `01_denoise` | `toyreg/denoise.py`, `evaluate.py::snr_*` | How much SNR improvement do moving average, Savitzky–Golay, and wavelet soft thresholding achieve, and under which configuration layer? | full 12 s frozen signal + clean reference; chain excerpt | **`both`** (`01_denoise.zh.ipynb`, `01_denoise.en.ipynb`) | 5-method SNR table (default vs research vs opt-in experimental); chain-window SNR; tier/front-end hash ablation |
| `02_detect` | `toyreg/detect.py`, `evaluate.py::match_*` | How do fixed and adaptive thresholds compare for burst-event detection? | full frozen signal; event truth; chain excerpt | `en` | T0/T1/T2 detection metrics; 2×2 controlled ablation; metadata diff + front-end hash; chain detections |
| `03_classify` | `toyreg/classify.py` | How accurately does closed-form LDA classify events from extracted features, conditional on T2 detections? | full frozen signal; T2 detections; truth labels + event splits | `en` | feature summaries; LDA fit/eval; `1.0` test accuracy on n=8 conditional events; per-tier conditional sets; chain labels |

Each volume is independently runnable from embedded data and embedded source
slices; volumes share no mutable files. `00` is built **last**, after the
module volumes, and extracts its slices from the finalized module notebooks.
Reading order: `00` as entry point, then topic-first routes `01` → `02` → `03`
(or `02` → `03` → `01` for detection-first readers).

## 2. Language mode

- `00`, `02`, `03`: English.
- `01`: **bilingual pair** (`zh` + `en`) rendered by one builder from a shared
  cell specification: markdown via localized pairs, repo slices byte-identical,
  teaching code AST-equal (differs only in comments; localized figure labels
  and strings come from a `LABELS` catalog cell with identical keys), shared
  data/assertions/plot geometry.
- Chinese version uses native academic Chinese and the unified terminology of
  `baseline.md` §D.1, giving an English pair at first use of each core term
  (e.g., 信噪比（SNR）、移动平均（moving average）、小波软阈值（wavelet soft-thresholding）、函数默认参数（function-default parameters）、历史层级（historical tiers）、需显式开启的实验特性（opt-in experimental features）);
  English version uses English academic register. Neither is a literal
  translation of the other.
- Parity gates (enforced by the builder and `examples/check_parity.py`):
  1. identical cell count and cell-type sequence; identical code-cell role
     metadata sequence;
  2. repo slices, guard, setup, style, palette, and data cells byte-identical;
  3. teaching code cells `ast.dump`-equal (comments ignored);
  4. `LABELS` catalog key structure identical (string values localized);
  5. identical section / subsection / figure / table / equation numbering;
  6. identical numeric tokens in printed outputs (lines tagged `[env]`
     excluded; no wall-clock values printed in code outputs);
  7. identical `CHAIN 01 ...` line; both versions pass `audit_notebook.py`
     with zero FAIL and zero glyph/findfont warnings.
- Per-locale reviewers: a Chinese-proficient reviewer checks `zh` register and
  terminology; an English-proficient reviewer checks `en`.

## 3. Register (academic, applied consistently)

- Formal written language in both locales. Forbidden: rhetorical-question
  titles, suspense openings, second person ("you"/"你"), colloquial metaphors.
- Subjects: "this volume / this section / the module / results" or impersonal
  constructions; "we" is used sparingly and consistently (method statements).
- Tense (English): present for definitions/method, past for performed
  experiments. Chinese: formal academic prose without translationese.
- Claims quantified and scope-limited with units and protocol labels:
  "On the 12 s synthetic record (16 events, ±0.10 s tolerance), T2 detection
  F1 is 1.000000 (TP=16, FP=0, FN=0)." No extrapolation beyond the tested
  record; differences in percentage points, not `%`.
- Every method section follows: motivation → numbered equation → code →
  design notes → sanity check where applicable.
- Numbers always carry protocol/evidence labels: synthetic exploratory tier;
  full-record vs chain-excerpt; conditional classification; and the
  five configuration layers (function default parameters, library default
  execution path, research execution path, controlled variants including
  opt-in experimental, and diagnostic experiments).
- Stale docstrings: slices untouched; prose erratum explicitly states
  "docstring says X; code does Y; code wins."

## 4. Skeleton and numbering

Every volume uses the academic skeleton with continuous numbering:

```
# 0N <noun-phrase title>   (01 zh: Chinese noun-phrase title)
Abstract (3–5 sentences, key numbers, scope)
Volume roadmap + environment quick view
## 1 Introduction and problem definition   (## 1 引言与问题定义 in zh)
### 1.1 Formal task   1.2 Notation   1.3 Relation to prior methods   1.4 Contributions
## 2 Method
### 2.1 … 2.k (motivation → equation → code → notes → sanity check)
## 3 Experimental setup
### 3.1 Data and provenance  3.2 Evaluation protocol  3.3 Hyperparameters and configuration layers
### 3.4 Environment, cross-platform, and Colab instructions
## 4 Results
## 5 Ablation and historical evolution
## 6 Discussion and limitations
## 7 Conclusion
## References
## Appendix: reproducibility
```

- Headings are noun phrases; numbering continuous.
- Equations are numbered `(1), (2), …` with `\tag{n}`; referenced in text as
  "Eq. (n)"; numbering identical across the bilingual pair.
- Figures numbered `Figure N.k` (zh: `图 N.k`); captions below the figure.
  Tables numbered `Table N.k` (zh: `表 N.k`); captions above the table; appendix source-mapping tables are numbered `Table A.1`. Every figure and table is referenced in the text with a one-sentence takeaway.
- In comparison tables, bold the best value per metric column according to its direction (higher-is-better metrics bold the maximum; ties bolded); state the rule in the caption.
- Figures and tables are generated from builder data; headline numbers in
  markdown come from `frozen_results.json`; runtime cells re-assert them.
- **Five configuration layers** are labeled explicitly wherever parameters appear: (1) function default parameters (signature defaults; note when two functions differ, e.g., `extract_event_features` 0.10 s vs `build_event_dataset` 0.12 s), (2) library default execution path (`LIBRARY_DEFAULT_CONFIG`), (3) research execution path (`RESEARCH_CONFIG`), (4) controlled variants (including historical tiers and opt-in experimental variants), and (5) diagnostic experiments. Never present a function default as the library default execution path, or a diagnostic/experimental variant as a default or tier.

## 5. Notation and code rules

- Suite-wide symbol table: `baseline.md` §D.2. Symbols defined at first use in
  each volume; code comments map variables to symbols and equations.
- Inline `$...$`, display `$$...$$`; no CJK inside math.
- Repo slices: verbatim AST-extracted function text, preceded by provenance
  (file, function, lines, file SHA-256). Inserted teaching comments only
  between slice cells, never inside a slice.
- Teaching cells: purpose comments only; one cell per equation/step; long data
  payload cells collapsed (`jupyter.source_hidden=True` plus metadata role).
- Printed experiment output uses labeled `key=value` lines with units; no bare
  objects. Standardized chain summary lines:
  `CHAIN 01 denoise: ...`, `CHAIN 02 detect: ...`, `CHAIN 03 classify: ...`,
  `CHAIN 00 chain: ...`. CHAIN parsers reject duplicate keys instead of
  overwriting, and the overview asserts raw window endpoints, sample indices,
  and `(end - start) * fs == n_samples` exactly.

## 6. Figures and tables (publication spec)

- Shared helper `assets/plot_style.py` embedded verbatim and identically in
  every volume; `pub_style()` called; `show_fig(fig, dpi=200)` embedding;
  `assert_no_glyph_warnings(fig)` before display; `constrained_layout`.
- Okabe–Ito colorblind-safe palette; semantic colors fixed suite-wide:

| role | color | non-color redundancy |
|---|---|---|
| clean / truth reference | `#000000` black | thin solid or dashed vertical line + text label |
| noisy raw signal | `#999999` gray | dotted/thin line + legend label |
| moving average | `#E69F00` orange | bar hatch `/` / distinct label |
| Savitzky–Golay | `#0072B2` blue | solid line; bar hatch `\\` |
| wavelet soft threshold | `#009E73` green | dashed line; bar hatch `xx` |
| wavelet + cycle spinning (experimental) | `#CC79A7` mauve | dash-dot line; bar hatch `..` + "(experimental)" label |
| class A event | `#D55E00` vermillion | circle marker `o`; filled train / open test |
| class B event | `#56B4E9` sky blue | square marker `s`; filled train / open test |
| adaptive threshold | `#D55E00` vermillion | dash-dot horizontal line + direct label |
| fixed threshold | `#0072B2` blue | dashed horizontal line + direct label |
| true positive detection | `#0072B2` blue | filled circle marker + direct label |
| false positive detection | `#000000` black | `×` marker + label |
| misclassification | `#000000` black | `×` marker |

- All figure text (tick labels, legends, annotations, inset text) is at least 8 pt. Legends are frameless and never cover data or intersect reference/truth lines; prefer legends above the axes or outside the data region. Dense overlapping markers are resolved with a zoom inset or faceted panel. Figure cells assert text/legend/inset bounding boxes do not overlap other text or cover data (and print measured boundary clearances where applicable). Plotted data must use the same processing order as the table/CHAIN protocol it illustrates, or the caption must disclose the difference explicitly.
- Axes carry units; titles left-aligned; grid light below data; top/right spines off.
- Figures: time-domain comparisons, method bar charts with value annotations,
  envelope/threshold diagnostics, feature-plane scatter + decision-score panel.
  No 3D, no pie charts, no decoration.
- 01: Figure 4.1 (time-domain chain excerpt), Figure 4.2 (SNR improvement bars).
- 02: Figure 4.1 (full-record envelopes and thresholds), Figure 4.2 (chain
  excerpt detection zoom).
- 03: Figure 4.1 (two-panel feature plane + decision score).
- 00: Figure 1.1 (pipeline graph), Figure 2.1 (chain excerpt with detections
  and predicted labels).
- Tables: 01 Tables 1.1 (notation), 3.1, 4.1, 4.2, 5.1, 5.2; 02 Tables 1.1
  (notation), 3.1, 4.1, 4.2, 5.1, 5.2; 03 Tables 1.1 (notation), 2.1 (feature
  definitions), 3.1, 4.1, 4.2, 4.3, 5.1; 00 Tables 1.1, 1.2, 2.1, 3.1, 4.1,
  4.2 (navigation, replay boundary, chain contracts, configuration layers, tier
  matrix, chain hand-offs); every appendix carries Table A.1 (source-slice
  provenance mapping).

## 7. Citation integrity protocol

Never cite from memory. All references below were verified against Crossref
metadata (DOI records) on 2026-12-19; title + venue + volume/issue + pages +
year + DOI checked as a set. Reviewer re-verifies independently in Phase 5.

Verified references:

1. Savitzky, A., & Golay, M. J. E. (1964). Smoothing and Differentiation of
   Data by Simplified Least Squares Procedures. *Analytical Chemistry*, 36(8),
   1627–1639. DOI: [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047).
2. Donoho, D. L., & Johnstone, I. M. (1994). Ideal spatial adaptation by
   wavelet shrinkage. *Biometrika*, 81(3), 425–455. DOI:
   [10.1093/biomet/81.3.425](https://doi.org/10.1093/biomet/81.3.425).
3. Donoho, D. L. (1995). De-noising by soft-thresholding. *IEEE Transactions
   on Information Theory*, 41(3), 613–627. DOI:
   [10.1109/18.382009](https://doi.org/10.1109/18.382009).
4. Coifman, R. R., & Donoho, D. L. (1995). Translation-Invariant De-Noising.
   In *Wavelets and Statistics* (Lecture Notes in Statistics), Springer,
   125–150. DOI:
   [10.1007/978-1-4612-2544-7_9](https://doi.org/10.1007/978-1-4612-2544-7_9).
5. Fisher, R. A. (1936). The use of multiple measurements in taxonomic
   problems. *Annals of Eugenics*, 7(2), 179–188. DOI:
   [10.1111/j.1469-1809.1936.tb02137.x](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x).
6. Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for
   scientific computing in Python. *Nature Methods*, 17(3), 261–272. DOI:
   [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
7. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*,
   585(7825), 357–362. DOI:
   [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).

Citations appear in markdown as author–year references with DOI links
(runtime stays offline). Methods without an external paper (e.g., the greedy
matching rule) are described as project-internal without citation. Only
works actually cited in a volume are listed in its References section.

## 8. Platform, Colab, and reproducibility contract

- First code cell of every volume is the guarded Colab setup:
  `if "google.colab" in sys.modules:` installs `fonts-noto-cjk` via
  `subprocess.run` and registers the Noto CJK font; no extra Python packages
  are required beyond the preinstalled Colab stack. Local runs skip the guard
  entirely (offline property unchanged). This is the only permitted subprocess
  usage.
- Header badge format: a complete markdown image-link badge whose image is the
  standard Colab badge at `colab.research.google.com/assets/colab-badge.svg` and
  whose target is the standard Colab GitHub notebook URL (host
  `colab.research.google.com`, path `/github/<owner>/<repo>/blob/main/examples/notebooks/<file>`),
  with `<owner>/<repo>` the public repository path and `<file>` the actual notebook file name. The repository owner string is permitted only inside these complete badge URLs; all other occurrences are removed before publication.
- Window endpoints are half-open: the chain excerpt is `[7.0, 9.0)` s (samples 7000:9000, 2000 samples), and every `CHAIN` line prints `window=[7.0,9.0)s`.
- Hash and tolerance policy: frozen inputs, frozen payloads, and manifest-listed files are checked strictly by SHA-256; recomputed metrics and arrays are asserted with numerical tolerances (1e-9 or 1e-12); byte-level hashes of recomputed outputs are used only for same-run front-end equality (e.g., T1 vs T2), never compared across environments with frozen recomputed-output hashes.
- Anonymity gate: `examples/check_anonymity.py` performs generic checks (absolute paths, emails, any remaining Colab GitHub URL outside a legal complete badge, and any occurrence of the repository owner string outside a legal complete badge) and accepts a locally injected private word list through `ANONYMITY_WORDS_FILE` or `ANONYMITY_EXTRA_WORDS` (or the git-ignored `examples/.anonymity_words.local`); no private vocabulary is stored in the public package. An explicitly specified nonexistent `ANONYMITY_WORDS_FILE` is a hard failure (never a silent zero-entry pass). The GitHub owner exception applies only to complete Colab badge URLs with the exact repository owner and a notebook filename registered in `ALLOWED_BADGE_FILENAMES`; other owners/filenames, bare URLs, and owner strings outside badges fail. Future notebooks must be registered explicitly.
- CPU default; fixed seed (`20261219`) for data; no accelerator code, no
  device literals, no absolute local paths, no runtime file/network access;
  `encoding="utf-8"` in all builder file I/O; no `matplotlib.use("Agg")`.
- Every volume includes a dependency matrix and per-OS install instructions in
  §3.4, and a verification-boundary statement: built and re-run on macOS
  (Python 3.11.15, CPU); Windows/Linux/Colab guaranteed by static audit
  (`scripts/audit_notebook.py`, 0 hits) + portable patterns + install
  instructions, not by on-device testing.
- Saved outputs must be complete (figures, tables, printed metrics) so each
  notebook reads without running; execution counts present; 0 error outputs;
  0 Glyph/findfont warnings.

## 9. Acceptance checklist (Phase 5/6 gates)

- [ ] Skeleton order and continuous numbering per §4; noun-phrase headings
- [ ] No rhetorical titles / second person / colloquial metaphors; terminology
      matches `baseline.md` §D.1
- [ ] Every method section: motivation → numbered equation → verbatim slice →
      notes; symbols mapped in comments
- [ ] All claims quantified, scope-limited, protocol-labeled, supported by body
      tables/figures; five configuration layers labeled; opt-in experimental declared; best values bolded per metric column; figure text boundaries measured with no overlaps
- [ ] Stale docstring erratum present in 02 §2.3 (and cross-referenced)
- [ ] Every figure/table numbered, captioned, referenced (including Table A.1 in appendices); figures inspected manually at >= 8 pt with no overlaps
- [ ] References verified manually against primary sources; volume lists match in-text citations
- [ ] Bilingual parity gates of §2 pass (`examples/check_parity.py`)
- [ ] Chain lines agree across 00/01/02/03 including common window `[7.0,9.0)s` and explicit field lists, with duplicate keys rejected (`examples/check_chain.py`); summary arrays are compared elementwise with per-event recomputation
- [ ] `scripts/audit_notebook.py` reports 0 FAIL on all five notebooks
- [ ] Anonymity scan passes (`examples/check_anonymity.py`) with a locally injected private word list; no private vocabulary in public files; each notebook < 1.5 MB; each volume executes in seconds on CPU
- [ ] Automated gates, manual checks (figure inspection, Crossref DOI verification), and independent Phase 5 review are distinguished, with review status recorded in `examples/README.md`
