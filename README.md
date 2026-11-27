# Never Gaussian

[Report (PDF)](report/report.pdf) · [Poster (PDF)](poster/poster.pdf) · [Poster references](poster/references.pdf) · [Lean proofs](lean/)

With a constant step size, SGD never converges: the weights keep jumping around the optimum, and the standard small-step approximation models that scatter as Gaussian. For least-squares linear regression on finite data we compute the long-run distribution exactly and show that it is **never exactly Gaussian** (He said it he said the thing), for any batch size. It is wider than the Gaussian prediction, skewed when the data contain an outlier, a fractal for large steps, singular at the golden-ratio step size, and heavy-tailed on varied data.
![Long-run distributions of SGD](visualisations/figures/poster_hero.png)

Each panel shows 10⁶ independent SGD runs after many steps. (a) One outlier in 32 points with B = 16: skewed, and a Gaussian of the same variance (orange) misses the tail. (b) B = 1, η = 2/3: the Cantor set, with the optimum (star) in a gap. (c) Three data points in the plane: the Sierpiński triangle.*
## Results and evidence

Every claim in the report is backed by one of the following: a Lean proof, a pen-and-paper
proof in the report, or a citation. Most are also checked by simulation.

| # | Result (report numbering) | Lean 4 | Simulation check | Source |
|---|---------------------------|--------|------------------|--------|
| 3.1 | The long-run distribution exists and is unique | unrolling and weights only (`sgd_unroll`, `weights_tsum`) | | Diaconis & Freedman (1999) |
| 3.3 | Mini-batch SGD is the average of B independent single-point runs | `sgd_batch_average`, `series_batch_average` | | new |
| 4.1 | Var X = σ²η / ((2−η)B), i.e. 2/(2−η) × the Gaussian (SDE) value, for every B | `batch_variance_limit`, `batch_gaussian_underestimates` | `test_variance` | new for B > 1 |
| 4.2 | Exact skewness; one outlier in 32 with B = 16 gives skewness 1.0 | `batch_skewness_limit` (as a limit of moment ratios) | `test_skewness`, `test_outlier_skewness_headline` | new for B > 1 |
| 4.3 | Large-batch limit is Gaussian, with the variance of 4.1 | | | report proof |
| 5.1 | B = 1, η = 1/2: uniform on [−1, 1] | | | report proof |
| 5.2 | Pieces are disjoint iff η > B/(B+1); then a fractal of dimension log(B+1)/log(1/(1−η)) | disjointness: `batch_images_disjoint_iff` | `test_cantor_gap` | dimension: Hutchinson (1981) |
| 5.5 | Started in the Sierpiński triangle, SGD never comes closer to the optimum than √3/12 | | Fig 5.1d | report proof |
| 6.2 | Golden-ratio step size, B = 1: singular | φ is Pisot (`gold_pow_near_integer`); collisions (`batch_golden_collision`) | Fig 6.1, 6.2 | Erdős (1939) |
| 6.3 | ... and singular for every B (corollary) | | | report proof, from 6.2 |
| 7.1 | Power-law tails with index α, infinite variance when α ≤ 2 | α exists and is unique (`kesten_alpha_exists_unique`); finite variance iff α > 2 (`variance_finite_iff`) | `test_kesten_alpha`, Fig 7.1 | Kesten (1973), Goldie (1991) |
| 7.2 | Exact variance on general data | `variance_formula` (B = 1, assuming the stationary moments exist) | | report proof |

**What is not formalised:** convergence in distribution (3.1), Hausdorff dimension (5.2), Erdős's theorem and Corollary 6.3 (6.2, 6.3), and Kesten's tail asymptotics (7.1). These need measure theory that Mathlib does not yet have. They are cited, and the elementary steps around them are proved. Why? I don't have time for that. See [`lean/README.md`](lean/README.md).

## Repository layout

```
report/            LaTeX source and PDF of the report (main document)
poster/            A0 poster, A1 print version, and references.pdf (linked from the QR code)
lean/              Lean 4 + Mathlib proofs; no sorry, standard axioms only
visualisations/    Simulations, figure scripts, and test_theory.py
  figures/         Generated figures, used by report/ and poster/
Makefile           One command per artefact
```

## Reproducing

Requirements: Python ≥ 3.11, a TeX Live distribution with `latexmk`, and
[elan](https://github.com/leanprover/elan) for Lean.

```sh
make setup     # create visualisations/.venv with pinned numpy and matplotlib
make test      # simulations against the exact formulas         (~5 s)
make figures   # regenerate every figure, seeded                (~8 min)
make lean      # download prebuilt Mathlib and check all proofs (a few minutes)
make report    # report/report.pdf
make poster    # poster/poster.pdf, poster_a1.pdf, references.pdf
make all       # all of the above
```

All simulations use fixed seeds, so `make figures` reproduces the committed figures exactly. The one exception is Fig 1.1 (`gd_vs_sgd.py`), which times GD against SGD in wall-clock seconds, so its timings depend on the machine. The Mathlib version is pinned in `lean/lake-manifest.json`.
## Citation

```bibtex
@misc{nagri2026nevergaussian,
  author = {Nagri, Ammar},
  title  = {Never Gaussian},
  year   = {2026},
  note   = {Department of Mathematics, The University of Manchester}
}
```

Also available as [`CITATION.cff`](CITATION.cff).

## Licence

Code and proofs: [MIT](LICENSE).
