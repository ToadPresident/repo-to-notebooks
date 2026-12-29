# Cross-Platform & Colab Adaptation

Goal: every volume runs top-to-bottom on **macOS / Windows (incl. CUDA) / Linux / Colab** with results checked against declared tolerances on CPU, while staying offline and self-contained.

## 1. Static platform audit (every code cell + builder)

| Check | Why |
|---|---|
| POSIX-only imports: `fcntl, pwd, grp, resource, termios, tty, posix` | absent on Windows |
| Shell magics: lines starting `!`, `%%bash`, `%%sh` | not portable, often network/install side effects |
| `os.fork`, `multiprocessing` fork usage | Windows uses spawn; fork semantics break |
| `subprocess` / `os.system` | only under the first cell’s positive `if "google.colab" in sys.modules:` branch |
| Hardcoded absolute paths (`/Users/…`, `/home/…`, `C:\…`) | machine-specific; embed data instead |
| Device hardcoding: `.cuda(`, `device="cuda"/"mps"` literals | CPU default must work everywhere |
| `open()` / `read_text()` without `encoding="utf-8"` | Windows defaults to GBK/cp1252 → corrupts UTF-8 sources |
| Runtime file/network access | volumes must be self-contained; data embedded |
| Version-sensitive APIs | numpy 2 removed aliases; pydantic v1 API; torch/matplotlib deprecations |
| `matplotlib.use("Agg")` in notebooks | breaks inline backend; Agg only for headless tests |

Run `scripts/audit_notebook.py <notebooks…>`; fix all hits before delivery. Builders need the encoding fixes too (maintainer-side portability).

## 2. Device & numerical reproducibility

- **CPU default** everywhere: small models run in seconds; numbers identical across OSes.
- Framework setup cell: `torch.set_num_threads(1)` (eliminates BLAS thread-reduction ordering differences) + fixed seeds (`torch.manual_seed`, `np.random.seed` where used).
- **Optional accelerator toggle**: a separate cell, `ENABLE_ACCELERATOR = False`; when enabled, move model/tensors to CUDA/MPS; prose notes "floating-point results may differ slightly from CPU; all published numbers use the CPU path".
- Device-agnostic tensor code (`device=x.device`) instead of literals.

## 3. Cross-platform CJK font chain (for zh versions / CJK labels)

Candidate order (runtime picks the first registered):

```
PingFang SC, Heiti SC, Hiragino Sans GB, STHeiti            # macOS
Microsoft YaHei, SimHei                                     # Windows
Noto Sans CJK SC, Noto Sans SC, Source Han Sans SC, WenQuanYi Micro Hei, WenQuanYi Zen Hei  # Linux
Arial Unicode MS                                            # broad fallback
DejaVu Sans                                                 # last resort (CJK will fail → quality gate fires)
```

- If no candidate is registered, try platform font-file paths via `font_manager.addfont` (macOS `/System/Library/Fonts/PingFang.ttc`; Windows `C:/Windows/Fonts/msyh.ttc`, `simhei.ttf`, `simsun.ttc`; Linux `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`, `/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc`, wqy paths).
- If still none: emit a **per-OS install hint** (warning) and let `assert_no_glyph_warnings(fig)` fail the **figure cell** during builds — no silent tofu boxes. Readers on bare headless machines without CJK fonts can set `R2N_ALLOW_MISSING_CJK=1` (or `strict=False`) to degrade to a warning.
- **Never put a top-level font/glyph `assert` or `raise` before core computation cells** — importing or running algorithm functions must not crash just because a plotting font is absent.
- **Always declare the system CJK font prerequisite in Markdown** (e.g., macOS/Windows built-in CJK fonts; `sudo apt-get install fonts-noto-cjk` on Linux) whenever a CJK notebook enforces a glyph/font gate — `scripts/audit_notebook.py` fails otherwise.
- `axes.unicode_minus = False` (CJK fonts often lack U+2212).
- Colab installs `fonts-noto-cjk` in the guard cell, then `addfont`.
- Use `assets/plot_style.py` as the shared helper; embed it identically in every volume.

## 4. Publication figure spec

- Colorblind-safe palette (Okabe–Ito); **consistent semantic colors across all volumes** (define once in the style contract, e.g., per role/category).
- dpi ≥ 150, recommend 200; `constrained_layout`; single-column ≤ 7 in, double ≤ 10 in.
- Axis labels with units; frameless legends that never cover data; top/right spines off; light grid below data.
- Key numbers annotated directly (≥ 8 pt); titles left-aligned 11–12 pt.
- **Non-color redundancy & honest comparison scales**: every color encoding pairs with markers/hatch/direct labels (removed/negative items use black ×/hatch, not color alone); when comparing shapes or scales across panels, match axis limits (or annotate explicit scales) and verify caption/legend wording against the actual `color`/`linestyle` arguments.
- Embed via `fig.savefig(BytesIO, format="png", dpi=200)` + `display(Image(...))` — backend-independent, uniform dpi.
- Quality gate: `assert_no_glyph_warnings(fig)` before display; zero Glyph/findfont warnings in the whole run.

## 4b. Venue style layer (optional, for paper export)

When figures will also go into a manuscript, add a venue-size layer on top of the notebook display style:

- **tueplots** (recommended): pure rcParams dictionaries, no internal state, no LaTeX dependency; bundles for NeurIPS/ICML/ICLR/CVPR/AAAI/ECCV/AISTATS/JMLR/TMLR. `assets/plot_style.py` embeds a verified subset (`venue_style(venue, column)`) so notebooks stay self-contained.
- **SciencePlots**: `plt.style.use(['science', 'ieee'/'nature', 'no-latex'])` — the default style requires a LaTeX installation; use `no-latex` for portability. Its CJK support is deprecated — use **mplfonts** for CJK instead of relying on it.
- **Display vs export discipline**: venue bundles target the paper (captions can be 7–8 pt); notebook DISPLAY keeps the ≥8 pt readability floor (`pub_style()`). Apply `venue_style()` only when exporting final paper figures, and say which style produced which artifact.
- Complementary skill: `figures4papers` (`npx skills add chenliu-1996/figures4papers --skill scientific-figure-making`) for multi-panel house-style conventions and vector export.

## 5. Colab integration

First code cell of every volume (before data/contract cells):

```python
# === Optional: Colab environment setup (skipped automatically in local offline runs) ===
import sys
if "google.colab" in sys.modules:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "<missing-deps>"], check=False)
    subprocess.run(["apt-get", "-y", "-q", "install", "fonts-noto-cjk"], check=False)  # zh versions
    from matplotlib import font_manager
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
```

- This is the **only** permitted subprocess/shell usage, always inside the guard; local runs skip it entirely — offline property unchanged.
- Install only what Colab lacks (check: torch/numpy/matplotlib/pydantic preinstalled; e.g., mir_eval typically missing).
- Header badge placeholder: `[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](COLAB_URL_PLACEHOLDER)` — backfill after publishing (Drive file ID → `https://colab.research.google.com/drive/<ID>`; GitHub path → `.../github/<org>/<repo>/blob/<branch>/<path>`).
- Saved outputs must be complete: opening in Colab shows all figures/tables/audio without running.
- Runtime limits: keep full Run-All within minutes (CPU) so free-tier sessions suffice.

## 6. Dependency matrix & per-OS instructions (in each volume's setup section)

Record **tested versions** (Python, numpy, framework, plotting, domain libs, nbformat/nbclient/ipykernel) and minimum requirements. Instructions are markdown only — no runtime auto-install outside the Colab guard.

- macOS: venv + pip (framework default CPU/MPS).
- Windows: `py -3.11 -m venv`; CPU wheel `--index-url https://download.pytorch.org/whl/cpu`; CUDA wheel `.../whl/cu126` (choose per driver); rest via pip.
- Linux: as Windows; headless Agg for tests only.
- Colab: preinstalled stack + guard cell for the rest.

## 7. Verification boundaries (state honestly in every volume)

List each tested OS, kernel and dependency set with its actual result. List untested platforms separately. A static check does not establish cross-platform execution or numerical identity.

Run one clean-cache build and one repeat run. Use the [shared verifier](verification.md) to check the delivered files. The only ignorable first-use stderr message is the exact Matplotlib font cache status recognized by `font_notice()`. Preserve other diagnostics and fail on missing glyphs and font fallback warnings.
