/-
Section 3 of the report: fractals, the number-base picture.
-/
import Mathlib

open Set

namespace NeverGaussian

/-- **Gaps appear exactly when `η > 1/2`:** the images `f₊([-1,1])` and `f₋([-1,1])`
are disjoint if and only if `η > 1/2`. -/
theorem images_disjoint_iff {η : ℝ} (h0 : 0 < η) (h1 : η < 1) :
    Disjoint ((fun x => (1 - η) * x + η) '' Icc (-1) 1)
        ((fun x => (1 - η) * x - η) '' Icc (-1) 1) ↔ 1 / 2 < η := by
  constructor
  · -- If `η ≤ 1/2`, the point `0` lies in both images.
    intro hd
    by_contra hη
    rw [not_lt] at hη
    have hp : 0 < 1 - η := by linarith
    have hplus : (0 : ℝ) ∈ (fun x => (1 - η) * x + η) '' Icc (-1) 1 :=
      ⟨-η / (1 - η), ⟨by rw [le_div_iff₀ hp]; linarith, by rw [div_le_iff₀ hp]; linarith⟩,
        by field_simp; ring⟩
    have hminus : (0 : ℝ) ∈ (fun x => (1 - η) * x - η) '' Icc (-1) 1 :=
      ⟨η / (1 - η), ⟨by rw [le_div_iff₀ hp]; linarith, by rw [div_le_iff₀ hp]; linarith⟩,
        by field_simp; ring⟩
    exact Set.disjoint_left.1 hd hplus hminus
  · -- If `η > 1/2`, everything in the first image is `≥ 2η-1 > 1-2η ≥` everything in the second.
    rintro hη
    rw [Set.disjoint_left]
    rintro _ ⟨x, ⟨hx1, _⟩, rfl⟩ ⟨y, ⟨_, hy2⟩, hxy⟩
    nlinarith

/-- **`η = 2/3` gives the Cantor set:** `(X + 1)/2 = Σ (bₖ + 1) / 3^{k+1}`, a base-3
expansion whose digits `bₖ + 1` are `0` or `2`. -/
theorem cantor_digits (b : ℕ → ℝ) (hb : ∀ k, b k = 1 ∨ b k = -1) :
    ((2 / 3) * ∑' k, (1 / 3 : ℝ) ^ k * b k + 1) / 2 = ∑' k, (b k + 1) / 3 ^ (k + 1) := by
  have hg := hasSum_geometric_of_lt_one (r := (1 / 3 : ℝ)) (by norm_num) (by norm_num)
  have hs : Summable (fun k => (1 / 3 : ℝ) ^ k * b k) :=
    Summable.of_norm_bounded hg.summable fun k => by
      rcases hb k with h | h <;> simp [h]
  have hsum : HasSum (fun k => (b k + 1) / 3 ^ (k + 1))
      (1 / 3 * ∑' k, (1 / 3 : ℝ) ^ k * b k + 1 / 2) := by
    convert (hs.hasSum.mul_left (1 / 3)).add (hg.mul_left (1 / 3)) using 1
    · funext k; simp only [one_div, inv_pow, pow_succ]; field_simp
    · norm_num
  rw [hsum.tsum_eq]; ring

/-- The digits really are `0` or `2`. -/
theorem cantor_digit_values (b : ℝ) (hb : b = 1 ∨ b = -1) : b + 1 = 2 ∨ b + 1 = 0 := by
  rcases hb with rfl | rfl <;> norm_num

end NeverGaussian
