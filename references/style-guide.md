# Style Guide — Narrative & Academic Contract

Choose a register once before writing and apply it consistently:

- **Tutorial register** (default for [Quick lessons](../SKILL.md), developer onboarding, and the public [gallery](../gallery/README.md)): question-driven titles, direct "Try it" exercises, answer-first pacing, and compact visuals. Still strictly bound by source grounding, non-circular checks, honest scope limits, and real citations.
- **Academic register** (default for paper companions and formal research suites): formal written prose, noun-phrase headings, no second person or rhetorical-question titles, and the full 10-section skeleton detailed below.

**Language mode** (`zh` / `en` / `both`) is fixed here too. Bilingual pair construction, native-register requirements (no translationese), and parity gates live in `bilingual.md`. English-specific academic conventions are in `bilingual.md` §"English academic register specifics".

## 1. Reference paradigms

Conventions distilled from well-regarded deep-learning notebooks:

| Paradigm | What to adopt |
|---|---|
| The Annotated Transformer (Harvard NLP) | paper-style skeleton; each equation immediately followed by the code implementing it; code annotates the math |
| PyTorch official tutorials | explicit problem statement and prerequisites; numbered steps; formal docstrings; summary + further reading |
| Hugging Face Course | learning objectives up front; evaluation protocol as its own section; section summaries |
| labml.ai annotated papers | comments map code lines to paper symbols; implementation ↔ claim one-to-one |
| Karpathy makemore/nanoGPT | simplest→complex model evolution; each stage: motivation → math → implementation → metrics → comparison with previous stage |

Further exemplars: Python Data Science Handbook (jakevdp), fast.ai course notebooks, distill.pub, marimo example gallery. Full ecosystem map (complementary skills, CI tooling, publishing engines): `interop.md`.

Common narrative order: **problem definition → notation & assumptions → method (equations + code interleaved) → experimental setup → results → ablation/history → discussion & limitations → conclusion → references → reproducibility appendix**.

## 2. Per-volume skeleton

```
# 0N <Descriptive technical title — noun phrase, never a question>
Abstract (3–5 sentences: task, method, key quantitative results, scope)
Volume roadmap + environment quick view (points to experimental setup)

## 1 Introduction & problem definition
   Formal task: input/output spaces, objective; notation table;
   relation to prior methods (1 paragraph, real citations); contributions (2–4).

## 2 Method
   2.1 … 2.k — one component per section, fixed internal order:
   motivation (1–2 formal sentences) → formalization (numbered LaTeX)
   → implementation (code cell immediately after) → design choices/complexity
   → sanity check (where applicable).

## 3 Experimental setup
   Data & provenance (source, duration, splits, preprocessing, embedded hashes);
   evaluation protocol (metric definitions, tolerances, scorer identity);
   hyperparameter table (library defaults vs configuration used — two calibers);
   environment/seed/hardware; cross-platform + Colab instructions.

## 4 Results
   Numbered tables/figures; state numbers objectively first, then interpret;
   comparisons against baselines/historical variants.

## 5 Ablation & historical evolution
   Tier × feature matrix (rows relevant to this module); controlled variants;
   every conclusion with numbers + provenance; no cross-source merging.

## 6 Discussion & limitations
   Failure cases, threats to validity, single-item extrapolation limits, assumptions.

## 7 Conclusion
   3–5 sentences; 1–2 future-work items.

## References
   Real, verifiable works only; markdown links suffice (runtime stays offline).

## Appendix: reproducibility
   Versions, seeds, runtime, embedded-data provenance/hashes,
   slice ↔ repo mapping (file + function + lines + commit SHA).
```

Collapsed data/contract cells stay collapsed, placed before first use, referenced in prose ("expand for the full data contract").

## 3. Register rules (hard, academic default)

1. Formal written language. Forbidden: rhetorical-question titles, suspense openings, second person, colloquial metaphors.
2. Subjects: "this section / this volume / the module / results" or impersonal constructions; "we" allowed if consistent throughout.
3. Terms: bilingual pair at first use (e.g., "beat-synchronous decoding"); one unified term thereafter, suite-wide per the terminology table.
4. Claims quantified and scope-limited: "on <item> (<duration>), <metric> changes from X to Y"; hedge where evidence is limited; no extrapolation beyond the tested cohort.
5. Numbers carry units and protocol (relative score / percent / seconds / beats / MIDI / string-fret); differences in percentage points, not "%"; best table values bolded **per metric direction** (lower-is-better metrics must not bold the wrong end).
6. Every method section: formal intuition → equation → code. No code without formalization; no equation without implementation correspondence.
7. Transitions state inter-section logic, not chatty connectors.
8. Headings: `#` volume, `##` chapter, `###` section; continuous numbering; noun phrases.
9. Figures/tables numbered with self-contained captions (what it shows, how to read it, one-sentence takeaway); every figure/table referenced in text.
10. Abstract/conclusion numbers must match the body tables; no claim without body support.

## 4. Equations & notation

- Inline `$...$`, display `$$...$$`; number equations referenced from text.
- One core symbol table across the suite; each symbol defined at first use; code variable ↔ symbol mapping written in comments.
- Avoid math constructs with poor renderer support; no CJK inside math.

## 5. Code & comments

- Teaching functions: one-line purpose + Args/Returns (units/shapes), formal register.
- Comments explain **why** and **which equation** — never restate the code literally; no chatty comments.
- Embedded repo slices stay verbatim (or AST-extracted with logic-equivalence proof); cite file/function/lines/SHA before each slice; stale docstrings get a prose erratum ("implementation note: docstring says X; code does Y; code wins").
- One cell implements one equation/step; long contracts and data cells collapsed.
- Experiment cells print labeled metrics with units — no bare objects.

## 6. Figures & tables

- Publication style per `cross-platform.md` (palette, fonts, dpi, units, non-color redundancy).
- Figure captions below, table captions above; numbering "Figure N.k" / "Table N.k".
- Comparisons first: tier evolution as slope/grouped bars; mechanism checks as before/after excerpts or feature heatmaps; no 3D/pie/decoration.
- Every figure referenced in text with a one-sentence conclusion.

## 7. Citation integrity protocol

**Never cite from memory.** Hallucinated titles with plausible venues are a known failure mode.

1. Candidate references must be verified against primary sources: publisher page, DBLP, official proceedings, or the authors' publication list.
2. Verify **title + venue + volume/issue + pages + year + DOI** as a set — a real author pair can still be attached to a nonexistent title.
3. If a claim needs support and no verifiable reference exists, describe the method as project-internal without a citation.
4. Data/model provenance follows repo documentation; do not invent papers for internal models.
5. Pedagogical conventions (e.g., guitar CAGED shapes) need no citation.
6. Reviewer re-verifies every reference independently (Phase 5).

## 8. Before / after examples (generic)

**Volume title**
- Before: `# 03 Same chord — who plays the top note?`
- After: `# 03 Transformer Modeling of Part Attribution: Features, Architecture, and Lead/Accompaniment Assignment`

**Method section**
- Before: `## 1 Turn what the ear hears into 16 numbers`
- After: `### 2.1 Candidate feature representation` — "For each candidate event $n_i$ we construct $\mathbf{x}_i \in \mathbb{R}^{d}$ covering register, local density, duration, and context-fit cues (Table 2.1). Context-window features depend on ±2 s of neighbors: an offline (non-causal) setting."

**Result statement**
- Before: "Without auxiliary evidence the new algorithm scores 0.5 lower."
- After: "Under the controlled condition (fixed upstream output, N events), removing the auxiliary evidence lowers the constrained algorithm's match score by 0.5 relative to the generic baseline; adding the same evidence raises it by 1.5 (Table 5.2; protocol: one-to-one ±50 ms matching). The interaction implies ablations must isolate each factor."

## 9. Acceptance checklist

- [ ] Skeleton order per §2; all headings noun phrases, numbering continuous
- [ ] No rhetorical questions / second person / colloquial metaphors; terminology unified suite-wide
- [ ] Every method section: motivation → equation → code → notes; symbols ↔ comments mapped
- [ ] All claims quantified, scope-limited, supported by body tables/figures
- [ ] All figures/tables numbered, captioned, referenced; no glyph warnings
- [ ] Ablation/history section honest about which tiers touch this module; no cross-source merging
- [ ] Every reference verified against primary sources; provenance truthful
- [ ] Cross-platform instructions complete; full re-run green on the tested platform
