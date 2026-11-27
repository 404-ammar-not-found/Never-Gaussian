# Lean formalisations

Lean 4 + Mathlib proofs of the results in the report. Everything compiles with no
`sorry`, and only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

```sh
cd lean
lake exe cache get   # prebuilt Mathlib, only needed on a fresh clone
lake build
```

| File | Report section | What is proved |
|------|----------------|----------------|
| `TwoPoints.lean` | 1.2 | `w* = 2` minimises the loss; an SGD step is `X ← (1-η)X ± η` |
| `LongRun.lean` | 2 | unrolling formula; weights sum to 1; exact law after n steps; **variance → η/(2-η)**; Gaussian η/2 underestimates it |
| `Fractals.lean` | 3 | images of `[-1,1]` are disjoint **iff η > 1/2**; at η = 2/3, `(X+1)/2` has base-3 digits 0 or 2 (Cantor set) |
| `Golden.lean` | 4 | `1 - 1/φ - 1/φ² = 0`; `+--` and `-++` collide; **φⁿ + ψⁿ is an integer** and φⁿ gets ever closer to whole numbers (Pisot) |
| `MiniBatch.lean` | 3–5 | **every batch size B**: one batch step is `X ← (1-η)X + η c`; mini-batch SGD is the average of B single-point runs (finite n and the long-run series); batch vote has variance σ²/B and third moment κ₃/B²; **variance → σ²η/((2-η =B)**; third moment and skewness limits; images disjoint **iff η > B/(B+1)**; golden-ratio collisions |
| `Regimes.lean` | 5 | contracting steps keep the error bounded; **Kesten's equation has a unique positive root α**; variance finite **iff α > 2**; exact variance formula |

Not formalised: Erdős's singularity theorem, Solomyak's theorem, Kesten's tail asymptotics, Hutchinson's theorem, Hausdorff dimension, and the blow-up regime. This would take much too much time for me and also I'm not smart enough for that