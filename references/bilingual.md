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

```python
LOCALES = ("zh", "en")
specs = []  # (kind, payload) collected once

def md_pair(zh, en):
    specs.append(("md", {"zh": zh, "en": en}))

def code_shared(src):            # repo slices: IDENTICAL in both locales
    specs.append(("code", {"zh": src, "en": src}))

def code_pair(zh, en):           # teaching code: differ ONLY in comments
    specs.append(("code", {"zh": zh, "en": en}))

def build(locale):
    cells = []
    for kind, payload in specs:
        text = payload[locale]
        cells.append(nb.v4.new_markdown_cell(text.strip()) if kind == "md"
                     else nb.v4.new_code_cell(text.strip()))
    book = nb.v4.new_notebook(cells=cells, metadata=KERNELSPEC)
    NotebookClient(book, kernel_name="python3", timeout=600,
                   resources={"metadata": {"path": str(OUT.resolve())}}).execute()
    nb.validate(book)
    nb.write(book, OUT / f"{SLUG}.{locale}.ipynb")
    return book

books = {loc: build(loc) for loc in LOCALES}
```

Plot code pulls labels from the catalog (`L[locale]["xlabel_time"]`, …); geometry, colors, and data are identical across locales. The zh version needs the CJK font chain; the en version uses the same style with Latin fonts.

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
- [ ] Each version reviewed by a reviewer competent in that language
