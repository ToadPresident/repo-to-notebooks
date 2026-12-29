# Bilingual Suites (zh / en)

The skill supports three language modes, fixed in the style contract (Phase 2): `zh`, `en`, or `both`. In `both` mode every volume ships as a **pair**: `0N_slug.zh.ipynb` + `0N_slug.en.ipynb`.

## Core principle: one truth, two narratives

Facts, code logic, data, assertions, numbers, symbols, figure geometry, and section/figure/table numbering are **language-neutral and shared**. Only narrative strings are localized: markdown prose, teaching comments, figure labels/titles/captions, table headers.

```
builder.py
  ├─ shared: slices (verbatim), data payloads, assertions, plot geometry
  ├─ string catalog: L = {"zh": {...}, "en": {...}}   # all narrative
  └─ for locale in ("zh", "en"): render → execute → verify → write
```

## Builder pattern for pairs

Use an explicit locale cell after the shared Colab setup cell. Language is presentation data. Never infer it from a leading comment, cell position, filename or kernel request. Put the skill root on the builder import path. Only the generated literal and the shared display code belong inside the notebook.

```python
import nbformat as nb
from scripts.notebook_checks import check_pair, execute_clean, locale_cell
from scripts.claims import claim, evidence, render_claims

def build(lang):
    cells = [
        claim(headers[lang], lang=lang),  # both templates include {count}
        nb.v4.new_code_cell(colab_setup),
        locale_cell(lang),  # exactly LANG = 'zh' or LANG = 'en'
        nb.v4.new_code_cell(source_slice, metadata={"r2n": {"role": "slice"}}),
        nb.v4.new_code_cell(measure, metadata={"r2n": {"role": "result"}}),
        evidence("dict(count=len(records))"),  # records comes from measure
        nb.v4.new_code_cell(draw_figure),
    ]
    return render_claims(execute_clean(nb.v4.new_notebook(cells=cells, metadata=KERNELSPEC)))

zh, en = build("zh"), build("en")
check_pair(zh, en)
for lang, book in (("zh", zh), ("en", en)):
    nb.write(book, OUT / f"{SLUG}.{lang}.ipynb")
```

The shared plot cell chooses display strings from an embedded dictionary. Check the actual plot objects and table headers against the expected language, for example:

```python
expected = {"zh": "时间（秒）", "en": "Time (s)"}
ax.set_xlabel(expected[LANG])
assert ax.get_xlabel() == expected[LANG]
assert list(table.columns) == header_catalog[LANG]
```

Keep numerical measurements separate from translated presentation. Mark locale-neutral output cells with `metadata.r2n.role = "result"` to compare their saved results across languages. Additional prose, figure semantics and translations need independent review.

Existing suites may use a `catalog` cell containing only a literal `LABELS` dictionary of strings or string lists with the same key structure in both versions. The verifier permits only these declared display differences and the single literal `locale` cell. It compares `slice` cells byte-for-byte and the ASTs of other code cells. Supply both `.zh.ipynb` and `.en.ipynb` files to the [shared verifier](verification.md).

## Hard rules

1. **Never translate embedded repo slices.** Slices stay verbatim in the repo's original language in BOTH versions; the surrounding prose (localized) explains them. Translating a slice breaks verbatim consistency and the drift checks.
2. **Teaching code differs only in comments.** Gate: `ast.dump` equality between the zh and en version of every teaching cell (comments vanish in AST; any logic difference fails).
3. **Structure parity**: identical cell counts and types; identical section/figure/table/equation numbering; identical symbols and notation.
4. **Numerical parity**: all printed metrics, assertions, and saved outputs numerically identical across locales (compare key outputs programmatically).
5. **Native register, not translationese.** Each version is authored/rewritten as native academic prose in its language — not a literal translation of the other. Recommended flow: author the primary locale (where the facts were established), then rewrite the second locale in register; a reviewer competent in each language reviews that version.
6. **Terminology table drives both.** The baseline's bilingual term table (EN term ↔ unified zh term) is the single mapping; zh version uses the unified term with the EN pair at first use; en version uses the EN term consistently.
7. **Maintenance edits go to the catalog**, both entries, then rebuild both. Never edit one generated notebook alone.
8. **Navigation is locale-aware**: each version links to same-locale siblings; README is bilingual (or one per locale); Colab badges per version.

## English academic register specifics (in addition to style-guide.md)

- Present tense for definitions/method ("we construct", "the decoder assigns"); past tense for performed experiments ("the frozen evaluation yielded").
- Prefer direct constructions: "Figure 4.1 shows …" over "According to the figure we can see that …".
- Precise hedging: "the results suggest", "on this cohort we observe"; avoid overclaiming ("proves", "always").
- Same forbidden patterns as zh: rhetorical-question titles, second person, colloquial metaphors, suspense openings.

## Consistency gate (add to Phase 5/6 checklists)

- [ ] Cell counts/types identical across the pair
- [ ] Every teaching code cell AST-equal across locales; slices byte-identical
- [ ] Key printed numbers and assertion results identical
- [ ] Numbering (sections/figures/tables/equations) identical; symbols identical
- [ ] Terminology matches the bilingual table in both versions
- [ ] Both versions pass full execution + glyph checks (zh: CJK chain; en: Latin)
- [ ] Adding a blank line or comment before the locale assignment leaves the selected labels and rendered figures unchanged
- [ ] Each version reviewed by a reviewer competent in that language
