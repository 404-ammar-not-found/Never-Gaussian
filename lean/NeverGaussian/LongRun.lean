/-
Section 2 of the report: the long-run distribution of two-point SGD.

The recursion is `X ← (1 - η) X + η b` with `b = ±1`.
-/
import Mathlib

open Filter Topology

namespace NeverGaussian

/-- The SGD error after `n` steps, for a given sequence of kicks `b`. -/
def sgd (η x₀ : ℝ) (b : ℕ → ℝ) : ℕ → ℝ
  | 0 => x₀
  | n + 1 => (1 - η) * sgd η x₀ b n + η * b n

/-- Unrolling: `Xₙ = (1-η)ⁿ X₀ + η Σ_{k<n} (1-η)ᵏ b_{n-1-k}`. -/
theorem sgd_unroll (η x₀ : ℝ) (b : ℕ → ℝ) (n : ℕ) :
    sgd η x₀ b n =
      (1 - η) ^ n * x₀ + η * ∑ k ∈ Finset.range n, (1 - η) ^ k * b (n - 1 - k) := by
  induction n with
  | zero => simp [sgd]
  | succ n ih =>
    rw [sgd, ih, Finset.sum_range_succ']
    have : ∀ k ∈ Finset.range n, (1 - η) ^ (k + 1) * b (n + 1 - 1 - (k + 1)) =
        (1 - η) * ((1 - η) ^ k * b (n - 1 - k)) := by
      intro k _
      rw [show n + 1 - 1 - (k + 1) = n - 1 - k by omega]; ring
    rw [Finset.sum_congr rfl this, ← Finset.mul_sum]
    simp only [pow_zero, one_mul, Nat.add_sub_cancel, Nat.sub_zero]
    ring

/-- The weights sum to one in the limit: `η Σ_{k<n} (1-η)ᵏ = 1 - (1-η)ⁿ`. -/
theorem weights_sum (η : ℝ) (n : ℕ) :
    η * ∑ k ∈ Finset.range n, (1 - η) ^ k = 1 - (1 - η) ^ n := by
  have h := geom_sum_mul (1 - η) n
  linear_combination -h

/-- `η Σ_{k≥0} (1-η)ᵏ = 1`, so the error always lies in `[-1, 1]`. -/
theorem weights_tsum {η : ℝ} (h0 : 0 < η) (h2 : η < 2) :
    ∑' k : ℕ, η * (1 - η) ^ k = 1 := by
  rw [tsum_mul_left, tsum_geometric_of_abs_lt_one (by rw [abs_lt]; constructor <;> linarith),
    sub_sub_cancel, mul_inv_cancel₀ h0.ne']

/-! ### The exact law after `n` steps, and its variance

Each step applies `f₊ x = (1-η) x + η` or `f₋ x = (1-η) x - η` with probability `1/2`.
The law of `Xₙ` is the list of its `2ⁿ` equally likely values. -/

/-- The `2ⁿ` equally likely values of the SGD error after `n` steps. -/
def law (η x₀ : ℝ) : ℕ → List ℝ
  | 0 => [x₀]
  | n + 1 => (law η x₀ n).map (fun x => (1 - η) * x + η * 1) ++
      (law η x₀ n).map (fun x => (1 - η) * x + η * (-1))

theorem law_length (η x₀ : ℝ) (n : ℕ) : (law η x₀ n).length = 2 ^ n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [law, ih, pow_succ]; ring

/-- Second moment `E[Xₙ²]`. -/
noncomputable def secondMoment (η x₀ : ℝ) (n : ℕ) : ℝ :=
  ((law η x₀ n).map (· ^ 2)).sum / 2 ^ n

private lemma sum_sq_affine (l : List ℝ) (a c : ℝ) :
    (l.map (fun x => (a * x + c) ^ 2)).sum =
      a ^ 2 * (l.map (· ^ 2)).sum + 2 * a * c * l.sum + c ^ 2 * l.length := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih, List.length_cons]; push_cast; ring

/-- One step of the second-moment recursion: `E[X'²] = (1-η)² E[X²] + η²`
(the cross terms cancel because `b = ±1` with equal probability). -/
theorem secondMoment_succ (η x₀ : ℝ) (n : ℕ) :
    secondMoment η x₀ (n + 1) = (1 - η) ^ 2 * secondMoment η x₀ n + η ^ 2 := by
  simp only [secondMoment, law, List.map_append, List.map_map, Function.comp_def,
    List.sum_append]
  rw [sum_sq_affine, sum_sq_affine, law_length, pow_succ]
  push_cast
  field_simp
  ring

/-- Starting from the optimum, `E[Xₙ²] = η² Σ_{k<n} (1-η)^{2k}`. -/
theorem secondMoment_eq (η : ℝ) (n : ℕ) :
    secondMoment η 0 n = ∑ k ∈ Finset.range n, η ^ 2 * ((1 - η) ^ 2) ^ k := by
  induction n with
  | zero => simp [secondMoment, law]
  | succ n ih =>
    rw [secondMoment_succ, ih, Finset.sum_range_succ', Finset.mul_sum]
    congr 1
    · exact Finset.sum_congr rfl fun k _ => by ring
    · ring

/-- **The long-run variance of two-point SGD is `η / (2 - η)`.** -/
theorem variance_limit {η : ℝ} (h0 : 0 < η) (h2 : η < 2) :
    Tendsto (secondMoment η 0) atTop (𝓝 (η / (2 - η))) := by
  have hr : (1 - η) ^ 2 < 1 := by nlinarith
  have := ((hasSum_geometric_of_lt_one (sq_nonneg (1 - η)) hr).mul_left (η ^ 2)).tendsto_sum_nat
  rw [funext (secondMoment_eq η)]
  convert this using 2
  have : 1 - (1 - η) ^ 2 = η * (2 - η) := by ring
  rw [this]
  field_simp [show (2 - η) ≠ 0 by linarith]

/-- The Gaussian prediction `η/2` underestimates the true variance for every `η ∈ (0, 2)`. -/
theorem gaussian_underestimates {η : ℝ} (h0 : 0 < η) (h2 : η < 2) : η / 2 < η / (2 - η) :=
  div_lt_div_of_pos_left h0 (by linarith) (by linarith)

end NeverGaussian
