/-
Section 1.2 of the report: two data points that disagree.

Data (x₀, y₀) = (1, 3) and (x₁, y₁) = (-1, -1), model y = w x.
-/
import Mathlib

namespace NeverGaussian

/-- Least-squares loss `L(w) = 1/(2N) Σ (xᵢ w - yᵢ)²` for the two points. -/
noncomputable def L (w : ℝ) : ℝ := ((1 * w - 3) ^ 2 + ((-1) * w - (-1)) ^ 2) / 4

/-- `L` is a parabola centred at `w* = 2`. -/
theorem L_eq (w : ℝ) : L w = L 2 + (w - 2) ^ 2 / 2 := by unfold L; ring

/-- The least-squares solution is `w* = 2`. -/
theorem L_min (w : ℝ) : L 2 ≤ L w := by
  rw [L_eq w]; nlinarith [sq_nonneg (w - 2)]

/-- An SGD step on point 0 (gradient `x₀ (x₀ w - y₀)`), written for the error
`X = w - w*`, is `X ↦ (1 - η) X + η`. -/
theorem sgd_step_point0 (η w : ℝ) :
    (w - η * (1 * (1 * w - 3))) - 2 = (1 - η) * (w - 2) + η * 1 := by ring

/-- An SGD step on point 1 is `X ↦ (1 - η) X - η`. -/
theorem sgd_step_point1 (η w : ℝ) :
    (w - η * ((-1) * ((-1) * w - (-1)))) - 2 = (1 - η) * (w - 2) + η * (-1) := by ring

end NeverGaussian
