# Fact Baseline Template

The baseline is the single source of truth for the whole suite. Write it **before** any notebook prose. Every fact carries evidence; every number is recomputed or cited from a frozen snapshot.

## Structure

```markdown
# <Suite> Fact Baseline

- Repo / commit: <sha>; source-slice version note (e.g., "slices taken at <sha>; src unchanged through HEAD").
- Scope warning: which volumes use which materials; numbers from different
  stages/sources/tasks must never be merged into a single accuracy.

## A. Per-module best approach (one section per volume)
For each module:
| function | file:lines | key defaults / behavior |
- Current best approach and recommended configuration, with evidence.
- TWO CALIBERS table:
  | parameter | library default | research/experimental config used here | evidence |
- Opt-in experimental features declared explicitly (not production defaults).
- Frozen experimental results: snapshot path, recomputed key numbers, hashes.
- Stale docstrings/comments found: quote vs actual code behavior; errata plan.

## B. Historical variants / ablation tiers
- Tier × feature matrix built by diffing run metadata (not from memory):
  | feature | T0 | T1 | ... | Tn |
- Which tiers do NOT touch which modules (hash-compare frozen front-ends if available).
- Per-tier motivation + measured effect, with cohort/tolerance/protocol labels.
- Recommended tier and why; tiers that are equivalent under the current inputs.

## C. Per-volume discrepancy list
| # | cell | current claim | problem | correction | evidence |
Include readability gaps against the style contract (missing sections, register violations).

## D. Terminology & notation (suite-wide)
| term (EN) | unified term | notes |
| symbol | meaning | code variable |

## E. Evidence appendix
- Recomputation log: what was recomputed, how, results.
- Hash manifest of frozen inputs.
```

## Method rules

1. **Read code, not summaries.** Defaults come from signatures and call sites — they often differ (wrapper overrides). Record both.
2. **Recompute before trusting.** Re-run key computations in memory from frozen inputs; compare with saved outputs. If a number cannot be recomputed offline, mark it "frozen-snapshot only" and cite the snapshot.
3. **Tier diffs from metadata.** Diff configuration metadata and output structure across tiers; do not read full per-event outputs unless needed. Hash-compare shared front-ends to prove which modules a tier does not touch.
4. **Stale docstrings are expected.** When prose and code disagree, code wins; plan an explicit erratum in the notebook, never a silent slice edit.
5. **Cross-stage counts are not subtractable.** Counts at different processing stages (pre-filter vs post-filter, different input sets) must never be merged or differenced into an attribution; record the input set of each count.
6. **Conditional tasks labeled.** Results computed with given reference inputs (e.g., fixed notes, reference pitches) are conditional tasks, not end-to-end results; label them everywhere they appear.
7. **Evidence tiers.** Distinguish pilot (single item), exploratory (self-labeled/synthetic), and headline-grade (human-annotated, sufficient n, no cohort mixing) evidence; state which tier each number belongs to.

## Gate

- [ ] Every module section has file:line evidence for each claimed default/behavior
- [ ] Two-caliber table complete; opt-in features declared
- [ ] Key numbers recomputed or snapshot-cited; hashes recorded
- [ ] Tier matrix built from metadata diffs; non-touching modules proven or marked
- [ ] Discrepancy list per volume, each with a correction and evidence
- [ ] Terminology + notation table fixed for the whole suite
