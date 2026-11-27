/-
Section 4 of the report: the golden ratio.
-/
import Mathlib

open Real Filter Topology goldenRatio

namespace NeverGaussian

/-- `1 - 1/φ - 1/φ² = 0`. -/
theorem golden_identity : 1 - 1 / φ - 1 / φ ^ 2 = 0 := by
  have key : ∀ x : ℝ, x ≠ 0 → x ^ 2 = x + 1 → 1 - 1 / x - 1 / x ^ 2 = 0 := by
    intro x hx h; field_simp; linarith
  exact key φ goldenRatio_ne_zero goldenRatio_sq

/-- At `η = 1 - 1/φ` different coin sequences collide: `+ - -` sums to zero. -/
theorem golden_collision :
    let η := 1 - 1 / φ
    η * 1 + η * (1 - η) * (-1) + η * (1 - η) ^ 2 * (-1) = 0 := by
  intro η
  have h : 1 - 1 / φ - 1 / φ ^ 2 = 0 := golden_identity
  simp only [η, sub_sub_cancel, one_div, inv_pow] at h ⊢
  linear_combination (1 - φ⁻¹) * h

/-- ... and so does `- + +`. -/
theorem golden_collision' :
    let η := 1 - 1 / φ
    η * (-1) + η * (1 - η) * 1 + η * (1 - η) ^ 2 * 1 = 0 := by
  intro η
  have := golden_collision
  simp only at this
  linear_combination -this

/-- The Lucas numbers `2, 1, 3, 4, 7, 11, …`. -/
def lucas : ℕ → ℤ
  | 0 => 2
  | 1 => 1
  | n + 2 => lucas (n + 1) + lucas n

/-- `φⁿ + ψⁿ` is a whole number (the `n`-th Lucas number). -/
theorem gold_pow_add_conj_pow (n : ℕ) : φ ^ n + ψ ^ n = lucas n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    match n, ih with
    | 0, _ => simp [lucas]; norm_num
    | 1, _ => simp [lucas, goldenRatio_add_goldenConj]
    | n + 2, ih =>
      rw [lucas, Int.cast_add, ← ih n (by omega), ← ih (n + 1) (by omega), pow_add, pow_add,
        goldenRatio_sq, goldenConj_sq]
      ring

/-- **`φ` is a Pisot number:** its powers get closer and closer to whole numbers. -/
theorem gold_pow_near_integer :
    Tendsto (fun n : ℕ => |φ ^ n - lucas n|) atTop (𝓝 0) := by
  have hψ : |ψ| < 1 := by rw [abs_lt]; constructor <;> linarith [neg_one_lt_goldenConj, goldenConj_neg]
  have := tendsto_pow_atTop_nhds_zero_of_lt_one (abs_nonneg ψ) hψ
  refine this.congr fun n => ?_
  rw [← gold_pow_add_conj_pow, sub_add_cancel_left, abs_neg, abs_pow]

end NeverGaussian
