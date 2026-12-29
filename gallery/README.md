# Real-repository lesson gallery

All six notebooks in [notebooks](notebooks/) are bilingual (`en` + `zh`), Colab-ready, and verified under cold clean-room replay with computed Markdown claims.

- **[micrograd](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c)**: embeds the compact `engine.py` + `nn.py` core (~149 lines) and [moons.json](moons.json) (NumPy seed `1337`, scikit-learn `make_moons(n_samples=100, noise=0.1)`, labels ±1). Explains why one gradient step raises accuracy from 50% to 81% while nearly doubling hinge loss.
- **[ruptures](https://github.com/deepcharles/ruptures/tree/a3f8c437edf7d54c1a8f90aaa72638363a011765)**: embeds the pinned `CostL2` + `Pelt` implementation and compares it against exact `Fraction` enumeration on a 5-point signal (`min_size=2, jump=1, pen=1`), pinpointing where pruning drops start `0`.
- **[packaging](https://github.com/pypa/packaging/tree/d8e3b31b734926ebbcaff654279f6855a73e052f)**: imports `packaging==24.2` directly (no 1,700-line embedded source wall; guarded Colab cell installs the pinned version automatically) and visualizes how `prereleases=True` flips candidate retention under `~=1.4.4,!=1.4.5`.

## Rebuild and verify locally

Install `nbformat nbclient ipykernel matplotlib numpy packaging==24.2` in Python 3.11+ (with a CJK font such as PingFang SC, Microsoft YaHei, or Noto Sans CJK SC for the Chinese figures). Place the three pinned upstream checkouts from [CI](../.github/workflows/verify.yml) under `upstream/{A,B,C}/source`, then run from the repository root:

```bash
python -m gallery.build upstream regenerated
python scripts/verify_notebooks.py --cold --require-claims --strict-images regenerated/*.ipynb
```
