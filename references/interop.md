# Ecosystem Interop — Complementary Skills & Tools

This skill owns the **repo → verified notebook suite** layer. It composes with (does not duplicate) the ecosystem below. Install only what a project needs.

## Positioning

| Layer | Owned by | Examples |
|---|---|---|
| Writing one clean notebook | single-notebook skills | `openai/skills@jupyter-notebook` (templates + helper script) |
| Publication figures | figure skills/libraries | `figures4papers@scientific-figure-making`, SciencePlots, tueplots |
| Paper writing / review | academic suites | nature-skills, Research-Paper-Writing-Skills, RE-paper-writing, phd-skills@paper-check |
| **Repo → suite: decomposition, fact baseline, chain overview, bilingual parity, rigor gates, platform/Colab** | **this skill** | — |
| Publishing books/sites | publishing engines | Jupyter Book, Quarto |

## Complementary skills (install commands)

```bash
npx skills add openai/skills --skill jupyter-notebook            # single-notebook scaffolding
npx skills add chenliu-1996/figures4papers --skill scientific-figure-making  # publication figures
npx skills add neuromechanist/research-skills --skill scientific-figure      # figure QA conventions
```

Suites worth reading (borrow patterns, cite in your style contract):

- **gxCaesar/open-research-skills** — cold-review panel (independent adversarial review ≈ our Phase 5) and artifact-release (≈ our Phase 7).
- **Research-Equality/RE-paper-writing** — `experiment-report-bridge`, `ml-paper-writing` (repo → paper), `paper-memory-ledger` (cross-session fact ledger ≈ our baseline doc).
- **fcakyon/phd-skills (paper-check)** — paper-vs-code consistency: numbers, terminology, formula–code alignment, BibTeX. The paper-side twin of our rigor checklist.
- **MAIR-Lab-HUST/scientific-paper-writing-skills** — claim–evidence discipline.
- **Yuan1z0825/nature-skills**, **Master-cai/Research-Paper-Writing-Skills** — venue-grade expression and ML-paper structure.

## Discovery indexes (also promotion channels)

- neverbiasu/awesome-research-skills (per-directory curated, multilingual)
- O0000-code/awesome-academic-skills (lifecycle-organized, license-noted)
- cosen1024/awesome-academic-skills (machine-validated catalog)
- Jason-Mar1/awesome-academic-research-skills (bilingual map)
- kael-odin/awesome-academic-research-skills (auto-crawled leaderboard)
- skills.sh registry (`npx skills find <query>`)

## Library toolchain

| Need | Tool | Note |
|---|---|---|
| Execution tests in CI | nbmake | `pytest --nbmake`, xdist-parallel |
| Output-drift regression | nbval | `--nbval-lax` default; sanitize config |
| In-notebook unit tests | testbook | kernel injection |
| Parameterized runs | papermill | `parameters` cell tag |
| Git-friendly diffs | jupytext, nbdime, ReviewNB | pairing optional; builder stays truth |
| Venue figure sizes | tueplots (embedded subset in assets/plot_style.py), SciencePlots | no-latex caveat; mplfonts for CJK |
| Book/PDF publishing | Jupyter Book, Quarto | see [suite workflow](suite.md), Phase 7 |

## Exemplar notebooks (study, don't copy blindly)

The Annotated Transformer (Harvard NLP) · labml.ai annotated papers · Karpathy makemore/nanoGPT · Hugging Face Course · PyTorch official tutorials · Python Data Science Handbook (jakevdp) · fast.ai course notebooks · distill.pub (interactive explanations) · marimo example gallery (reactive, git-friendly paradigm).
