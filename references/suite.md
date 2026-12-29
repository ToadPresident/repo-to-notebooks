# Full suite workflow

Use this workflow for multi-volume courses, connected pipelines, or paper companions. For a single lesson or walkthrough, stay in [Quick mode](../SKILL.md) to avoid unnecessary ceremony.

## Workflow — phases 0–7

| Phase | Deliverable | Gate to pass |
|---|---|---|
| 0 Decomposition | notebook plan table | each volume independently runnable, one research question each |
| 1 Fact baseline | compact `baseline.md` (or evidence table) | key defaults and behaviors cite `file:line`; key numbers recomputed |
| 2 Style contract | register (`tutorial` or `academic`) + notation | language mode, register, notation, and citation rules fixed before writing |
| 3 Build volumes | builders or clean notebooks | independent assertions pass; avoid giant source walls before first result |
| 4 Overview | `00` volume | chain truly consumes upstream outputs (not copied constants); claims ≤ evidence |
| 5 Rigor review | review report | **independent pass** (when publishing): numbers, claims, citations, figures; finite battery, ≤3 rounds |
| 6 Platform + Colab | audit + replay report | static audit, cold replay, and saved-output comparison pass |
| 7 Package | share bundle (when requested) | README + verified snapshot + hash manifest + publishing channel |

Phases are sequential for a single executor. Phase 3 volumes are independent — build them in any order. **Scale scaffolding to the suite size**: for a small single-language course (2–4 volumes), use **one lightweight script (or direct notebook authoring + `scripts/lesson.py`)** and keep the fact baseline as a concise in-context table — do **not** split into 4–5 builder modules (`common.py`, `builder_00..02.py`, `build_all.py`) or create standalone `baseline.md` / scratch dump files. Reserve per-volume builders, standalone `baseline.md`, and computed Markdown (`claims.py`) for large (5+ volumes), maintained, or bilingual paper companions.

---

### Phase 0 — Decide the suite (how many notebooks)

Inventory the repo's method modules. Split into volumes by **coherent method + independent runnability**, not by file count:

1. One volume per module that has its own research question, inputs, and experiments (typical suite: 3–7 volumes).
2. One overview volume (`00`) — thin, integrative, built **last** from the finalized volumes.
3. Each volume must run standalone: embedded data, embedded code slices, no cross-volume imports.
4. Volumes must not share mutable files; use **one combined script or direct authoring** for 2–4 single-language volumes, and separate per-volume builders only for large/bilingual maintained suites.
5. Design the reading order: entry point (00) vs deep dives; note which volumes use which materials.

Deliverable — plan table:

```
| vol | module | research question | materials | key experiments |
```

**Materials discipline**: if volumes use different datasets/cohorts/stages, record it now and repeat the warning in every volume — numbers from different sources must never be merged into a single accuracy.

→ Template and baseline method: `baseline-template.md`

### Phase 1 — Fact baseline before prose

Establish an authoritative fact baseline **from the repo, not from memory**:

- Per module: current best approach + recommended defaults, each with `file:line` evidence.
- **Two calibers**: library/factory defaults vs the research/experimental configuration actually used in the experiments. Label both everywhere; never present one as the other.
- Frozen experimental results: locate snapshots, **recompute key numbers**, record provenance + hashes.
- Historical variants / ablation tiers: build a tier × feature matrix by diffing run metadata — not from recall. Note which tiers do **not** touch which modules (hash-compare frozen front-ends if available).
- Stale docstrings/comments: code is truth. List errata; plan markdown notes, never silent source edits.
- Per-volume discrepancy list: current notebook claims vs baseline, with evidence.
- Unified terminology + notation table for the whole suite.

Gate: no fact without evidence; no number without recomputation or a frozen-snapshot citation.

→ `baseline-template.md`

### Phase 2 — Style contract (readability)

Fix the narrative contract before writing:

- **Language mode**: `zh` / `en` / `both`. In `both` mode, plan the string-catalog builder and parity gates up front (`bilingual.md`) — retrofitting bilingualism after writing is expensive.
- **Register**: choose **tutorial** (approachable, question-driven, interactive exercises — best for teaching codebases and open-source galleries) or **academic** (formal written prose, noun-phrase headings, 10-section paper skeleton — best for paper companions). Apply the chosen register consistently.
- **Notation**: one symbol table across the suite; equations numbered where used; code comments map variables to symbols.
- **Figures/tables**: numbered or clearly captioned, localized to the notebook language, no overlapping labels; publication style (`assets/plot_style.py`).
- **Citations**: only real, verifiable works; verify title/venue/pages/DOI against primary sources before inclusion.

→ Full academic register rules and checklist: `style-guide.md`

### Phase 3 — Builder pattern (rigor by construction)

For maintained or bilingual suites, use the [claim helpers](verification.md#computed-markdown) to bind opening summaries, quantitative claims, and result tables to executed values (optional for one-off prototypes). Each volume is generated by a builder script (or executed cleanly via `scripts/lesson.py`) that:

1. embeds **source slices** from the repo — verbatim line ranges (cite file/function/lines/commit SHA) or AST extraction with a logic-equivalence check; stale docstrings get markdown errata, slices stay untouched;
2. embeds **data** (base64/zlib JSON, npz) from frozen sources, with a hash manifest;
3. adds **build-time assertions**: key numbers must equal frozen results — drift fails the build;
4. executes all cells in a fresh kernel, saves outputs, validates (nbformat), checks errors and glyph warnings. Use the shared `font_notice()` to omit only the exact first-use Matplotlib font cache notice. Test a build without an existing cache;
5. writes the notebook. **Never hand-edit a generated notebook**; any manual addition must be synced back into the builder first, or regeneration loses it.

Keep volumes shareable (~2–5 MB): embed excerpt/window subsets for demos, full data only where needed. In bilingual mode, one builder renders both locales from a shared string catalog; slices stay untranslated and teaching code must be AST-equal across locales. Use one literal `LANG` cell via `locale_cell()` or a literal `LABELS` catalog. Never infer locale from comments, filenames, or kernel messages. Assert actual chart labels and table headers before display. Mark shared metric cells with `metadata.r2n.role = "result"` for cross-language output checks.

→ Code skeleton, slice-check snippets, assertion patterns: `builder-pattern.md`
→ Bilingual catalog pattern and parity gates: `bilingual.md`

### Phase 4 — Overview that tells the full story

The `00` volume is a thin integration layer built from the **finalized** volumes:

- project map + pipeline figure — **verify the real stage order against pipeline source code**; do not assume a serial order that the code does not have;
- navigation table to all volumes (relative links + Colab badge placeholders);
- an end-to-end chain demo on a short excerpt: each stage's output is **actually consumed** by the next (assert equality with archives first if needed). Where a stage legitimately needs full-context inputs (e.g., corpus-level feature normalization), keep the archived context and **explain the design choice** — do not fake a window-only chain;
- chain assertions cross-check the module volumes' numbers on the same excerpt;
- distinguish **full pipeline** (needs weights/GPU, stays in the repo) from **cached replay** (this suite, offline);
- every equality/attribution claim must match what the assertions actually compare (name the fields; "inferred from processing order" ≠ "measured");
- different-source materials stay labeled and unmerged.

→ Design rules and failure lessons: `overview-notebook.md`

### Phase 5 — Rigor gates (independent review)

A separate pass (fresh context / another person / another session) audits:

1. **Numbers**: recompute key results from embedded data; cohort/tolerance/scoring-protocol labels present; no cross-source merging; conditional tasks labeled.
2. **Claim–evidence audit**: every "equals / consistent with / caused by" matches the assertion's actual scope; inference vs measurement wording; summary arrows match real data flow.
3. **Citations**: each reference verified against primary sources (publisher/DBLP/author page); hallucinated titles are a known failure mode — check, don't trust.
4. **Equations vs code**: recompute from embedded weights/data; a wrong formula can leave labels unchanged while probabilities are wrong.
5. **Figures**: render and inspect (overlaps, font sizes, caption/color mismatches).
6. **Regression**: after fixes, rebuild and re-verify all key numbers.

Findings are fixed by the author, then re-checked by the reviewer. In bilingual mode, each version is reviewed by a reviewer competent in that language, plus the cross-locale parity gates.

**Bounded review — mandatory stopping discipline (a real cost lesson):**

- **Define a finite acceptance battery BEFORE reviewing.** "Done" = passes a fixed, enumerated set of checks/mutations agreed up front — NOT "the reviewer can no longer find anything new." Open-ended review against an unbounded space (e.g. arbitrary natural-language/encoding robustness) never terminates.
- **Hard cap: at most 3 review rounds.** Round 1 finds issues; round 2 verifies fixes + regression; round 3 is a final confirmation only. If round 3 still raises *new* items beyond the acceptance battery, STOP — do not open round 4.
- **Use a light review effort, not maximum/persistent reasoning.** Review is bounded check-list verification, not open-ended research; heavy reasoning modes multiply cost without improving a finite battery. Reserve deep reasoning for genuinely hard derivation/debugging, not routine audit.
- **Triage findings into two classes:** (a) **core correctness** — wrong numbers, privacy leaks, broken execution, claims contradicted by evidence → MUST fix; (b) **declared-scope edges** — exotic inputs outside the agreed acceptance battery → record as honest known limitations, do NOT chase.
- **Write claims from verified scope, not aspiration.** State coverage that matches what the battery actually verifies; never write a broad claim and then chase the implementation to match it. When stopping with class-(b) edges open, narrow the README claims to the verified scope and list the limitations explicitly.

Record the verdict and the acceptance battery. Diminishing returns are real: rounds spent on increasingly exotic edges past the battery burn cost for near-zero value.

→ Full checklist: `rigor-checklist.md`

### Phase 6 — Cross-platform + Colab

- **Static audit** of every code cell: POSIX-only imports, shell magics, fork, subprocess outside a Colab guard, hardcoded paths, device hardcoding, `open()`/`read_text()` without `encoding='utf-8'` (Windows GBK breaks UTF-8 sources), version-sensitive APIs.
- **CPU default** with explicit numeric tolerances; optional accelerator toggle (CUDA/MPS) with a float-tolerance note; single-thread + fixed seeds for reproducibility.
- **Cross-platform CJK font chain** with runtime selection, per-OS install hints, and glyph assertion inside figure rendering (never as a top-level assertion before core computation cells; declare the system CJK font prerequisite in Markdown whenever a CJK glyph gate is enforced).
- **Publication figures**: colorblind-safe palette, consistent semantic colors across volumes, units on axes, dpi ≥ 150 (200 recommended), non-color redundancy, numbered captions.
- **Colab**: first code cell is a guarded setup (`if "google.colab" in sys.modules`: pip missing deps, install CJK fonts); badge placeholder in header; saved outputs readable on open; runtime otherwise offline.
- **Dependency matrix** + per-OS install instructions (incl. CUDA wheels) in each volume's experimental-setup section.
- **Verification boundaries stated honestly**: what was actually run where; static audit + portable patterns for untested platforms.

→ Audit checklist, font chain, Colab template: `cross-platform.md`
Use the shared tools from this skill. Embed `assets/plot_style.py` as the figure helper.

1. Run `python scripts/audit_notebook.py <notebooks...>` for static checks. Only the true branch of an explicit `if "google.colab" in sys.modules:` in the first code cell may launch setup processes.
2. For trusted notebooks run `python scripts/verify_notebooks.py --cold --strict-images --require-claims <notebooks...>` in the build environment. Include both locales together. The verifier clears outputs, runs each book in a fresh kernel and empty directory, and compares each cell's saved streams and rich results. Investigate differences before delivery. Keep project-specific assertions and cross-volume checks.
3. Test a changed saved number and stale code on disposable copies. Each must fail verification. Record static, execution and comparison outcomes separately, including unrun checks. See [verification commands](verification.md).

### Phase 7 — Package & publish

- README: reading order, environment, **data-scope warning**, source-version note (bilingual if mode `both`).
- Run the shared verifier with `--bundle NEW.zip` and all volumes, README and upload instructions. It checks and archives the same bytes with SHA256SUMS. Use `--manifest` to verify existing deliveries before any regeneration. Verification alone must never rewrite a manifest or package. Keep the previous archive if any gate fails.
- Only publish with explicit authorization. Options include Google Drive (simplest), git-tracked path (GitHub-Colab badges), or public gist. Backfill Colab badges/links after upload (file IDs needed).
- **Book/site option**: for a public documentation site or PDF, build the finalized volumes with **Jupyter Book** (notebook-native, citations/cross-refs/numbered equations) or **Quarto** (multi-language, Typst/LaTeX PDF, freeze/cache). The suite's saved outputs and assertions make these builds cheap; keep the builders as source of truth.
- Keep originals backed up (with hashes) until the suite is accepted; keep the baseline and style contract for future maintenance.
- Ecosystem composition (figure skills, paper-check skills, CI tooling, discovery indexes): `interop.md`.

---

## Hard rules (distilled from real failures)

1. **Claims ≤ evidence scope.** "Field-by-field equal" must name the compared fields; if an assertion compares 6 fields, do not claim whole-object equality. Summary arrows must match actual data flow.
2. **Code is truth.** Docstrings/comments go stale; add errata in prose, never silently edit embedded slices.
3. **Citations verified against primary sources.** A plausible-sounding title can be a hallucination; verify venue/volume/pages/DOI before inclusion.
4. **Library defaults ≠ research configs.** Label both calibers everywhere; opt-in experimental features must be declared as such.
5. **Never merge numbers across sources/cohorts/tasks.** Different stages, datasets, tolerances, and scoring protocols stay separate and labeled.
6. **Generated notebooks are never hand-edited.** Manual additions sync back to the builder first; build-time assertions make drift fail loudly.
7. **Backup before rewrite.** Keep originals + hashes until acceptance; every rewrite must be rollback-able.
8. **Honest verification boundaries.** State what was actually tested (OS/runtime) and what remains untested beyond static checks.
9. **Bounded review.** Finite acceptance battery defined up front; ≤3 review rounds; light review effort (not max/persistent reasoning). Core-correctness findings must be fixed; declared-scope edges are documented as limitations, not chased. Write claims from verified scope, never aspiration. Open-ended review against an unbounded space never terminates and burns cost for near-zero marginal value.

## Adaptation knobs

- **Register**: `tutorial` (question-driven, interactive — default for Quick lessons and developer courses) or `academic` (formal paper companion) — choose once, apply consistently.
- **Language**: `zh`, `en`, or `both` (bilingual pairs: one truth, two native-register narratives; parity gates in `bilingual.md`). Keep one terminology table across the suite and both locales.
- **Audience**: internal team (full provenance) vs public (check licensing of embedded data/code first; avoid giant uncollapsed code walls).
- **Suite size**: for a single lesson use [Quick mode](../SKILL.md). Build an overview only for an actual suite.
