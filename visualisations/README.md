# Simulations and figures

| File | What it does |
|------|--------------|
| `long_run_laws.py` | All long-run-distribution figures in `figures/` (report Figs 5.1, 6.1, 6.2, 7.1 and the poster panels). Seeded, deterministic. |
| `gd_vs_sgd.py` | Report Fig 1.1, GD against SGD by wall-clock time (timings vary by machine). |
| `test_theory.py` | Checks the simulations against the exact results: variance (Prop 4.1), skewness (Prop 4.2), the Cantor gap (Prop 5.2), Kesten's tail index (Thm 7.1). |

Run from the repository root: `make setup test figures`.
