# Rigor Checklist — Independent Review Pass

Phase 5 is a **separate pass from authoring**: a fresh context, another person, or another agent session. The reviewer's job is to try to falsify the suite, not to bless it. Findings go back to the author; fixes are re-checked until pass. Record the verdict per volume.

## 1. Numerical verification

- [ ] Recompute headline numbers **from embedded data** (in memory), not from the prose.
- [ ] Every number carries cohort / tolerance / scoring-protocol labels; scorer identity correct (which library/function actually produced the frozen metric — check the evaluation code, not assumptions).
- [ ] No cross-source merging: different datasets, stages, tasks, tolerances, scoring protocols stay separate; differences of counts across stages never used as attribution.
- [ ] Conditional tasks (given reference inputs) labeled as such, never presented as end-to-end.
- [ ] Evidence tiers stated: pilot / exploratory (self-labeled, synthetic) / headline-grade; exploratory numbers not cited as headline.
- [ ] Tolerances match the evaluation scripts (e.g., onset tolerance actually passed), not the prose's assumption.
- [ ] "Degradation" experiments described by what they actually do (feature zeroing vs real single-channel audio are different experiments).

## 2. Claim–evidence audit

- [ ] Every "equals / consistent with / identical" matches the assertion's actual comparison scope (name the fields; whole-object claims require whole-object assertions).
- [ ] Summary arrows / data-flow prose match actual consumption (skip-a-stage test: if removing an upstream cell changes nothing downstream, the chain claim is overstated).
- [ ] Attribution wording: measured vs inferred-from-processing-order distinguished; un-persisted scores acknowledged.
- [ ] Ablation metric definitions match the generating script (what sample, what retention, what is constructive-by-design — e.g., a hard filter scoring 0% on the exact set it filters is a rule-behavior check, not a recognition result).
- [ ] Threshold/condition tables match code boolean structure (which branch a duration/threshold applies to).
- [ ] Formulas recomputed from embedded weights/data: a wrong formula can leave final labels unchanged while intermediate probabilities are wrong — check intermediates, not just labels.
- [ ] Index/frame conventions in formulas match code (start vs end indices, off-by-k).

## 3. Citation verification

- [ ] Every reference checked against primary sources (publisher / DBLP / official proceedings / author publication list): title + venue + volume/issue + pages + year + DOI as a set.
- [ ] Known failure mode: real authors attached to a nonexistent title. Verify the title exists, not just the authors.
- [ ] Claims supported by the cited work actually appear in it; internal models described as project-internal, not fake-cited.
- [ ] Style contract's reference list itself audited (errors propagate from templates).

## 4. Code & slice consistency

- [ ] Embedded slices verbatim (subsequence check) or AST-equal to repo at the cited SHA; teaching comments inserted between lines only.
- [ ] Stale docstrings handled as prose errata; no silent slice edits.
- [ ] Library-default vs research-config calibers labeled wherever parameters appear.
- [ ] Builder assertions exist for every headline number; manual additions synced into builders (regeneration loses nothing).
- [ ] Bilingual pairs: AST parity, structure parity, numerical parity, slices untranslated (`bilingual.md`).

## 5. Figures & presentation

- [ ] Render and inspect every saved figure: overlaps/occlusion (especially multi-series same-coordinate labels), font sizes ≥ 8 pt, caption ↔ actual colors/markers match, units present.
- [ ] Non-color redundancy for every color encoding; deletions/negatives not encoded by color alone.
- [ ] Numbering continuous; every figure/table referenced in text; captions self-contained.
- [ ] Register scan: no rhetorical titles, second person, colloquial metaphors; terminology unified.

## 6. Execution & platform

- [ ] Full rebuild + re-run green on the tested platform: validate, 0 error outputs, 0 Glyph/findfont warnings, execution counts complete.
- [ ] Static platform audit 0 hits (`cross-platform.md`, `scripts/audit_notebook.py`).
- [ ] Saved outputs complete (open-and-read); offline self-containment verified (e.g., execute from an unrelated working directory).
- [ ] [Shared verifier](verification.md) compares the original saved stdout, rich tables and images to fresh replay. Confirm the first build also works with no font cache.
- [ ] A changed number and stale code in disposable copies prevent a new archive. Existing manifests and bundles remain unchanged.
- [ ] Verification boundaries stated honestly (which OS/runtime actually tested).

## 7. Regression after fixes

- [ ] After each fix round: rebuild, re-verify all headline numbers unchanged (unless the fix intentionally changes a label/description — numbers should not move).
- [ ] Reviewer re-checks only the fixed items plus a regression sweep; iterate until PASS.
- [ ] Final verdict recorded per volume with evidence references.

## Reviewer conduct

- Seek truth, not findings-for-findings' sake: style preferences are not defects; violations of the explicit contract are.
- Every finding: severity + file/cell + evidence + suggested correction.
- Distinguish "wrong number" (critical) from "claim exceeds evidence" (major) from "wording/format" (minor) — and fix all three before delivery.
