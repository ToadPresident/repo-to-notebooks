# Verifying and packaging a notebook suite

Use Python 3.11+ with `nbformat`, `nbclient`, `ipykernel`, and the suite's pinned dependencies. Make sure the Jupyter kernel named `python3` points at that environment. Only replay trusted code. Static checks do not execute cells. Replay uses an empty temporary working directory, clears PYTHONPATH and installs a Python audit hook for common socket events. This is a reproducibility check, not a security sandbox.

## Delivery sequence

Run from the skill root. Replace the sample paths with the explicit list of files selected for delivery. On shells without wildcard expansion, list the files individually.

```bash
python scripts/audit_notebook.py notebooks/*.ipynb
python scripts/verify_notebooks.py --cold --strict-images notebooks/*.ipynb
python scripts/verify_notebooks.py --root . --bundle release-01.zip README.md notebooks/*.ipynb
```

1. Static checks cover Python syntax, execution markers, saved errors, unexpected `stderr` warnings (other than the exact Matplotlib first-use font-cache notice), glyph warnings, top-level pre-plot font assertions, undeclared CJK font prerequisites, prose-vs-code optional dependency contradictions, and common platform risks. Put setup calls directly under the true branch of `if "google.colab" in sys.modules:` in the first code cell. The AST checker tracks import aliases (`import subprocess as sp`, `import sys as s`) and variable rebindings (`go = sp.run`) across cells and branches; dynamic `eval`/`__import__` still needs manual review. Missing badges and absent setup blocks are advisory notes to resolve before publication.
2. Replay starts a separate kernel for each volume with outputs and counts cleared. `--cold` gives each kernel a new Matplotlib cache directory. Use `font_notice(output)` to omit only the exact first-use cache notice on stderr. Never hide all stderr or all font warnings.
3. Comparison matches cells in order and reports the cell index and ID. Adjacent chunks of the same stream are merged within a cell. Saved streams, text, Markdown, HTML, and other rich data are compared; volatile runtime IDs that change across kernels (Astropy HTML `<table id="table...">`, DOM UUIDs, and Python ` at 0x...` object memory addresses) are normalized by default without masking numeric values—pass `--exact-volatile` to disable normalization. PNG and JPEG are checked by presence and MIME type unless `--strict-images` or `--bundle` is used, which checks encoded image bytes. Execution counts, display metadata, and widget state are outside this comparison.
4. Run the suite's domain checks, source comparison, link checks and human review. For bilingual volumes, supply both files in the same invocation. See [bilingual rules](bilingual.md). Keep cross-volume assertions on shared input IDs, parameters and actual downstream results. A consistent run can still implement an incorrect method.
5. With `--bundle`, the tool verifies in-memory snapshots of the selected notebooks and includes only those exact bytes and explicitly listed companion files, plus SHA256SUMS. Companions are hashed, not executed. Paths are relative to `--root` or the common parent. A failure leaves no new archive. A previous archive cannot be overwritten. Choose a new filename on the same filesystem as its temporary staging directory, with hard links supported.

For existing extracted deliveries, check the original SHA256SUMS before any rebuild. Paths are relative to the manifest directory unless `--root` is supplied.

```bash
python scripts/verify_notebooks.py --manifest extracted/SHA256SUMS --strict-images
```

This reads the exact file list from the manifest, verifies its hashes before execution and leaves the delivery unchanged. Unlisted files are excluded. Do not regenerate checksums to make a failed delivery pass. Return a nonzero exit on any failed stage, and report which subsequent checks did not run.

## Computed Markdown, exercise mutations, and source grounding

- **Source scouting & citation grounding (`scripts/scout.py`, `scripts/check_sources.py`)**: run `python scripts/scout.py <repo> --symbol ...` (or `--module <pkg>`) before writing to capture exact `file:start-end` ranges, verbatim defaults (querying a class automatically includes `__init__`), and upstream tests. Pass `--repo <path>` or `--module <pkg>` (plus `--require-sources` to fail when zero citations match) to `verify_notebooks.py` to check every explicit `.py:line`, full-containment `.py:start-end`, `.py:symbol`, and exact `Class.method` qualname against the real AST.
- **Automated exercise mutation testing**: mark interactive reader exercises with `exercise(source, try_values=[{"param": alt_value}, ...])` (from `scripts/claims.py`) or `metadata.r2n = {"role": "exercise", "try": [...]}`. `verify_notebooks.py` replaces the declared top-level assignments via AST and re-executes the **full notebook** in a clean kernel—catching hardcoded default-value assertions in either the exercise cell or downstream cells. Pass `--require-exercises` to require at least one mutation-tested exercise cell.
- **Dependency & font disclosure check**: `audit_notebook.py` reports all unconditional third-party imports, rejects unexpected `stderr` warnings (such as `DeprecationWarning`), flags Markdown claiming an unconditionally imported package is optional/skippable, blocks top-level pre-plot font assertions, and requires CJK notebooks enforcing a font/glyph gate to document the system CJK font prerequisite in Markdown. When a notebook sets `metadata.r2n_deps = {"required": [...], "optional": [...]}` or you pass `--declared-deps`, any unconditional import missing from `required` or contradictorily listed under `optional` also fails the audit.
- **Computed Markdown (optional add-on for maintained & bilingual suites)**: for Quick one-off lessons, ordinary Markdown + `verify_notebooks.py --cold` is enough. When maintaining a lesson over time, synchronizing bilingual pairs, or cutting a verified ZIP bundle, bind result summaries and tables to executed values via `scripts/claims.py` (see [assets/lesson.py](../assets/lesson.py) and [gallery/build.py](../gallery/build.py)).
- `scripts/lesson.py` accepts either a `.py` builder (with or without `claim`/`evidence` cells) or an existing `.ipynb` to execute cleanly. Pass `--force` while iterating; omit `--force` to prevent accidental overwrites.
- Pass `--dump-images <dir>` to `verify_notebooks.py` to extract all verified PNG/JPEG outputs for quick visual inspection.

- Use `claim("Kept {count} rows.")` and `evidence("dict(count=len(kept))")` from `scripts.claims`. Supply a Python expression as a string. Evidence uses named, finite JSON scalars. Convert NumPy values to built-in types. Compute them from the actual experiment and test them against an independent answer.
- Template fields support simple names, formats like `{rate:.1%}` and `{loss:.6f}`, and comparisons like `{loss:vs:limit}`. A comparison selects “less than”, “equal to” or “greater than” from the numeric values. Use `lang="zh"` for “低于”, “等于” or “高于”. Compare at the precision appropriate to the claim. Escape literal braces by doubling them.
- The builder calls `render_claims(executed)` once, after execution. The verifier only reads. It checks the registered locations and compares the entire saved Markdown of each bound cell with a fresh rendering. Both languages must use the same fields, formats, and evidence. Ordinary Markdown, manually written wording in the template, conclusions from faulty code and altered templates with matching re-rendered text require source and editorial review.
- A read-only replay accepts legacy unbound books and reports that prose was unchecked. Use `--require-claims` to require bindings. New ZIPs require them by default. To archive a deliberately unbound legacy suite, explicitly supply `--allow-unbound` and document the omission. Existing bindings are always checked. To migrate, make the changes in the original builder and generate into a new directory.

## Intentional variation

Keep elapsed time in builder logs. For an existing notebook that prints a separate timing line, use e.g. `--timing-line 'Elapsed {seconds} s'`. Only the decimal value on that exact stdout line may vary. All surrounding output remains checked. Do not use this option for scientific measurements.

Exact replay targets the original build environment. Fonts, versions and floating-point libraries can change layout diagnostics, array hashes and image bytes. Restore the recorded environment or rebuild in a separate directory and review differences. Keep the original until the new version is accepted. Cross-platform tests should report assertion outcomes and platform-specific differences separately.

## Regression tests

```bash
python -m unittest discover -s tests -v
python -m tests.real_projects upstream
```

The first command covers false guards, image and table changes, partial streams, cold fonts, bilingual configuration, invalid manifests, stale outputs and failed packaging. The second reads the three pinned Git checkouts under `upstream/{A,B,C}/source` as configured in [CI](../.github/workflows/verify.yml). It creates small in-memory notebooks from the real implementations of micrograd, ruptures and packaging and compares their outputs to known answers. These are focused regression cases. They do not regenerate a full teaching suite or assess writing quality.
