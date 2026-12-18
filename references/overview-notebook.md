# Overview Volume — Telling the Repo's Full Story

The `00` volume is a thin integration layer built **after** the module volumes are finalized. It gives newcomers the whole story in one sitting and routes them to the deep dives.

## Contents

1. **Project map + pipeline figure.** Boxes and arrows for the real pipeline. **Verify the stage order against pipeline source code** — do not assume a serial order the code does not have (e.g., a global front-end producing a shared artifact before per-instrument stages, rather than a simple left-to-right chain). Mark which stages need weights/GPU and stay in the repo.
2. **Replay boundary table.** For each stage: executed here vs cached input, with provenance. The overview is a **cached replay**, not full inference; say so in the abstract.
3. **Navigation table.** Volume | module | materials | relative link | Colab badge placeholder. Reading-order advice (entry point vs topic-first routes).
4. **End-to-end chain demo on a short excerpt** (a few seconds / first segment):
   - stage outputs are **actually consumed** by the next stage — not merely compared to archives;
   - where an archive comparison is used as a precondition, assert it first, then feed the produced output downstream;
   - where a stage legitimately requires full-context inputs (corpus-level normalization, global statistics), keep the archived context and **explain the design choice explicitly**; do not fake a window-only chain;
   - print input/output contract fields at every hand-off;
   - assert chain consistency against the module volumes' numbers on the same excerpt.
5. **Independent-material branch** (if any module uses different data): demo it separately, label the material, never merge its numbers with the main chain.
6. **Compact historical-tier matrix** referencing each volume's ablation section; recommended tier and equivalence notes.
7. **Discussion & limitations**: replay ≠ full inference; single-item pilot; upstream errors propagate; cross-source numbers unmerged.
8. Conclusion, real references, reproducibility appendix (payload hashes, slice provenance, versions).

## Claim discipline (the expensive lessons)

- **Equality claims must name their scope.** If an assertion compares six fields, write "equal on the six fields used by the downstream stage" — never "field-by-field equal" or "identical". List which fields are not populated in the produced object and do not enter the computation.
- **Summary arrows must match actual data flow.** If two stages feed a third independently, print "A and B feed C → D", not "A → B → C → D".
- **Inference vs measurement.** Attributions reconstructed from processing order and output diffs are inferences; label them ("inferred from processing order and track differences"), especially when per-item scores were not persisted.
- **Pipeline figure semantics.** "Conditioned on" implies model inputs; if a stage only post-corrects with an artifact (e.g., beat-grid onset correction, key-based spelling), say exactly that.
- **Stage counts are stage counts.** Input counts at different processing stages (pre-filter, post-filter, final archive) must be labeled with their stage; never present two stages' counts as one caliber.

## Construction rules

- Extract function slices **from the finalized module notebooks** (by function content, not cell index — indices drift), so the overview cannot diverge from the volumes. Record slice hashes in the appendix; re-extract and rebuild whenever a volume changes.
- Embed excerpt subsets of the frozen sources; keep the volume ~2 MB.
- Build-time + runtime assertions for every cross-volume number.
- Same style contract, figure style, platform/Colab rules as the volumes; if bilingual, same pair rules (`bilingual.md`).

## Acceptance checklist

- [ ] Pipeline figure matches source-code stage order; replay boundary explicit
- [ ] Every hand-off prints contracts; downstream truly consumes upstream output
- [ ] Full-context design choices explained where window recomputation is invalid
- [ ] All equality/attribution claims scoped to what assertions actually compare
- [ ] Chain numbers match module volumes on the same excerpt (asserted)
- [ ] Independent materials labeled and unmerged
- [ ] Slice hashes match finalized volumes; rebuild-on-change documented
- [ ] Navigation links valid; badges placeholdered for publish-time backfill
