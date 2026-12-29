# Rebuild the real project lessons

The six notebooks in [notebooks](notebooks/) run independently with Python 3.11+, IPython and, depending on the lesson, Matplotlib or NumPy. The embedded definitions are for the demonstrated interfaces only. They share a namespace and omit package-local imports. Upstream license notices are embedded in each notebook.

- **[micrograd](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c)** uses the MLP and scalar autograd from that revision. [moons.json](moons.json) was generated with NumPy seed 1337 and scikit-learn 1.6.1 `make_moons(n_samples=100, noise=0.1)`, with labels mapped to ±1. All 100 points are training data. The README image is the saved output of the English notebook.
- **[ruptures](https://github.com/deepcharles/ruptures/tree/a3f8c437edf7d54c1a8f90aaa72638363a011765)** compares that implementation with exhaustive enumeration for a five-point synthetic example with minimum segment length two. This result is specific to the revision, data and settings.
- **[packaging](https://github.com/pypa/packaging/tree/d8e3b31b734926ebbcaff654279f6855a73e052f)** filters a synthetic list of version strings under 24.2. Row counts preserve equal versions with different spellings.

From the project root, install `nbformat nbclient ipykernel matplotlib numpy` in the active Python environment. Use the three pinned checkouts from [CI](../.github/workflows/verify.yml) under `upstream/A/source`, `upstream/B/source`, and `upstream/C/source`. The [builder](build.py) checks the commit IDs and uses a new directory.

```bash
python -m gallery.build upstream regenerated
python scripts/verify_notebooks.py --cold --require-claims --strict-images regenerated/*.ipynb
```

Use explicit paths on shells without wildcard expansion. Rebuild and compare locally when fonts or plotting libraries differ. Keep earlier results until the changes have been reviewed.
