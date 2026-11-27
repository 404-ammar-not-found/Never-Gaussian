/-
Section 5 of the report: general data and the three regimes.

SGD on data `(aᵢ, rᵢ)` is the random affine recursion `X ← Aᵢ X + Bᵢ` with
`Aᵢ = 1 - η aᵢ²` and `Bᵢ = η aᵢ rᵢ`, where `i` is uniform on `n` data points.
-/
import Mathlib

open Filter Topology

namespace NeverGaussian

/-! ### Regime 1: every step contracts, so the error stays bounded -/

/-- If every step satisfies `|A| ≤ ρ < 1` and `|B| ≤ β`, the error never leaves
`[-R, R]` with `R = max |X₀| (β / (1 - ρ))`, whatever the data order. -/
theorem bounded_of_contracting {ρ β : ℝ} (hρ : ρ < 1) (A B : ℕ → ℝ)
    (hA : ∀ k, |A k| ≤ ρ) (hB : ∀ k, |B k| ≤ β) (X : ℕ → ℝ)
    (hX : ∀ k, X (k + 1) = A k * X k + B k) (n : ℕ) :
    |X n| ≤ max |X 0| (β / (1 - ρ)) := by
  set R := max |X 0| (β / (1 - ρ))
  have hβR : β ≤ (1 - ρ) * R := by
    have := le_max_right |X 0| (β / (1 - ρ))
    rw [div_le_iff₀ (by linarith)] at this; linarith
  induction n with
  | zero => exact le_max_left _ _
  | succ n ih =>
    have hR : 0 ≤ R := (abs_nonneg _).trans (le_max_left _ _)
    rw [hX]
    calc |A n * X n + B n| ≤ |A n| * |X n| + |B n| := by
          rw [← abs_mul]; exact abs_add_le _ _
      _ ≤ ρ * R + β := by
          gcongr
          · exact (abs_nonneg _).trans (hA n)
          · exact hA n
          · exact hB n
      _ ≤ R := by linarith

/-- Two-point SGD with `0 < η ≤ 1` started in `[-1, 1]` stays in `[-1, 1]`. -/
theorem two_point_bounded {η : ℝ} (h0 : 0 < η) (h1 : η ≤ 1) (b X : ℕ → ℝ)
    (hb : ∀ k, |b k| ≤ 1) (hX : ∀ k, X (k + 1) = (1 - η) * X k + η * b k)
    (hX0 : |X 0| ≤ 1) (n : ℕ) : |X n| ≤ 1 := by
  have := bounded_of_contracting (ρ := 1 - η) (β := η) (by linarith) (fun _ => 1 - η)
    (fun k => η * b k) (fun _ => by rw [abs_of_nonneg (by linarith)])
    (fun k => by rw [abs_mul, abs_of_pos h0]; nlinarith [hb k]) X hX n
  rwa [sub_sub_cancel, div_self h0.ne', max_eq_right hX0] at this

/-! ### Regime 2: Kesten's equation for the tail index

Write `ℓᵢ = log |Aᵢ|`. Kesten's tail index `α` solves `(1/n) Σ |Aᵢ|^α = 1`, i.e.
`Σ exp(α ℓᵢ) = n`. -/

/-- `Σᵢ exp(α ℓᵢ)`, which equals `Σᵢ |Aᵢ|^α`. -/
noncomputable def kestenSum {n : ℕ} (ℓ : Fin n → ℝ) (α : ℝ) : ℝ :=
  ∑ i, Real.exp (α * ℓ i)

/-- Convexity: for `0 < s < t`, `K(s) < (1 - s/t) n + (s/t) K(t)` unless all `ℓᵢ = 0`. -/
theorem kestenSum_convex {n : ℕ} (ℓ : Fin n → ℝ) (hℓ : ∃ j, ℓ j ≠ 0) {s t : ℝ}
    (hs : 0 < s) (hst : s < t) :
    kestenSum ℓ s < (1 - s / t) * n + s / t * kestenSum ℓ t := by
  have ht : 0 < t := hs.trans hst
  set θ := s / t
  have hθ0 : 0 < θ := div_pos hs ht
  have hθ1 : θ < 1 := (div_lt_one ht).2 hst
  have key : ∀ i, Real.exp (s * ℓ i) = Real.exp ((1 - θ) • (0 : ℝ) + θ • (t * ℓ i)) := by
    intro i; congr 1; simp only [smul_eq_mul, θ]; field_simp; ring
  have hrhs : (1 - θ) * n + θ * kestenSum ℓ t =
      ∑ i, ((1 - θ) • Real.exp 0 + θ • Real.exp (t * ℓ i)) := by
    simp [kestenSum, Finset.sum_add_distrib, Finset.mul_sum]; ring
  rw [hrhs, kestenSum]
  obtain ⟨j, hj⟩ := hℓ
  apply Finset.sum_lt_sum
  · intro i _
    rw [key]
    exact convexOn_exp.2 (Set.mem_univ _) (Set.mem_univ _) (by linarith) hθ0.le (by ring)
  · refine ⟨j, Finset.mem_univ _, ?_⟩
    rw [key]
    exact strictConvexOn_exp.2 (Set.mem_univ _) (Set.mem_univ _)
      (by simpa [eq_comm] using mul_ne_zero ht.ne' hj) (by linarith) hθ0 (by ring)

/-- **Kesten's equation has exactly one positive solution `α`** when some step stretches
(`ℓⱼ > 0`) but contraction wins on average (`Σ ℓᵢ < 0`). -/
theorem kesten_alpha_exists_unique {n : ℕ} (ℓ : Fin n → ℝ) (hneg : ∑ i, ℓ i < 0)
    (hpos : ∃ j, 0 < ℓ j) : ∃! α, 0 < α ∧ kestenSum ℓ α = n := by
  obtain ⟨j, hj⟩ := hpos
  have hne : ∃ j, ℓ j ≠ 0 := ⟨j, hj.ne'⟩
  have hcont : Continuous (kestenSum ℓ) := by unfold kestenSum; fun_prop
  -- Near `0`, `K` decreases: its derivative there is `Σ ℓᵢ < 0`.
  have hderiv : HasDerivAt (kestenSum ℓ) (∑ i, ℓ i) 0 := by
    have := HasDerivAt.fun_sum (u := Finset.univ) (x := (0 : ℝ))
      (A := fun i α => Real.exp (α * ℓ i)) (A' := fun i => ℓ i)
      (fun i _ => by simpa using ((hasDerivAt_mul_const (ℓ i)).exp : HasDerivAt _ _ (0 : ℝ)))
    exact this
  have hK0 : kestenSum ℓ 0 = n := by simp [kestenSum]
  obtain ⟨t, ht, ht0⟩ := ((hderiv.tendsto_slope_zero_right.eventually (gt_mem_nhds hneg)).and
    self_mem_nhdsWithin).exists
  simp only [zero_add, hK0, smul_eq_mul] at ht
  have ht0 : 0 < t := ht0
  have hKt : kestenSum ℓ t < n := by
    by_contra h; rw [not_lt] at h; nlinarith [inv_pos.2 ht0]
  -- For large `α`, the stretching term alone exceeds `n`.
  set T := t + n / ℓ j
  have hTt : t ≤ T := by simp only [T]; linarith [div_nonneg (Nat.cast_nonneg n) hj.le]
  have hKT : (n : ℝ) < kestenSum ℓ T := by
    have h1 : Real.exp (T * ℓ j) ≤ kestenSum ℓ T :=
      Finset.single_le_sum (f := fun i => Real.exp (T * ℓ i)) (fun i _ => (Real.exp_pos _).le)
        (Finset.mem_univ j)
    have h2 : T * ℓ j = t * ℓ j + n := by simp only [T]; field_simp
    have h3 := Real.add_one_le_exp (T * ℓ j)
    nlinarith [mul_pos ht0 hj]
  obtain ⟨α, ⟨hα1, _⟩, hα⟩ := intermediate_value_Icc hTt hcont.continuousOn ⟨hKt.le, hKT.le⟩
  refine ⟨α, ⟨ht0.trans_le hα1, hα⟩, fun β ⟨hβ, hKβ⟩ => ?_⟩
  -- Uniqueness: two positive roots would contradict strict convexity.
  by_contra hne'
  rcases lt_or_gt_of_ne hne' with h | h
  · have := kestenSum_convex ℓ hne hβ h
    rw [hKβ, hα] at this; nlinarith
  · have := kestenSum_convex ℓ hne (ht0.trans_le hα1) h
    rw [hKβ, hα] at this; nlinarith

/-- **The variance is finite exactly when `α > 2`:** `(1/n) Σ |Aᵢ|² < 1 ↔ 2 < α`. -/
theorem variance_finite_iff {n : ℕ} (ℓ : Fin n → ℝ) (hℓ : ∃ j, ℓ j ≠ 0) {α : ℝ} (hα : 0 < α)
    (hKα : kestenSum ℓ α = n) : kestenSum ℓ 2 < n ↔ 2 < α := by
  constructor
  · intro h
    by_contra h2; rw [not_lt] at h2
    rcases h2.lt_or_eq with h2 | rfl
    · have := kestenSum_convex ℓ hℓ hα h2
      rw [hKα] at this
      have : 0 < α / 2 := by positivity
      nlinarith
    · linarith
  · intro h
    have := kestenSum_convex ℓ hℓ two_pos h
    rw [hKα] at this; linarith

/-- `exp(α log |A|) = |A|^α`, so `kestenSum` is the sum in Kesten's equation. -/
theorem kestenSum_eq_rpow {n : ℕ} (A : Fin n → ℝ) (hA : ∀ i, A i ≠ 0) (α : ℝ) :
    kestenSum (fun i => Real.log |A i|) α = ∑ i, |A i| ^ α := by
  unfold kestenSum
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Real.rpow_def_of_pos (abs_pos.2 (hA i)), mul_comm]

/-! ### The variance formula -/

/-- **Exact long-run variance.** If the stationary mean `μ` and second moment `V` satisfy
the moment equations of `X ← A X + B` (with `A, B` from the same random data point and
independent of `X`), and `m(a r) = 0` because `w*` is least squares, then
`V = η m(a²r²) / (2 m(a²) - η m(a⁴))`. -/
theorem variance_formula {n : ℕ} (hn : 0 < n) (a r : Fin n → ℝ) {η μ V : ℝ} (hη : η ≠ 0)
    (hmean : ∑ i, a i * r i = 0) (ha : ∑ i, a i ^ 2 ≠ 0)
    (hden : 2 * ∑ i, a i ^ 2 - η * ∑ i, a i ^ 4 ≠ 0)
    (hμ : μ = (∑ i, (1 - η * a i ^ 2)) / n * μ + (∑ i, η * a i * r i) / n)
    (hV : V = (∑ i, (1 - η * a i ^ 2) ^ 2) / n * V
      + 2 * ((∑ i, (1 - η * a i ^ 2) * (η * a i * r i)) / n) * μ
      + (∑ i, (η * a i * r i) ^ 2) / n) :
    V = η * (∑ i, a i ^ 2 * r i ^ 2) / (2 * ∑ i, a i ^ 2 - η * ∑ i, a i ^ 4) := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  -- The mean is zero.
  have hB : ∑ i, η * a i * r i = 0 := by
    simp_rw [mul_assoc, ← Finset.mul_sum, hmean, mul_zero]
  have hA : ∑ i, (1 - η * a i ^ 2) = n - η * ∑ i, a i ^ 2 := by
    simp [Finset.sum_sub_distrib, Finset.mul_sum]
  have hμ0 : μ = 0 := by
    rw [hB, hA, zero_div, add_zero] at hμ
    field_simp at hμ
    have : η * (∑ i, a i ^ 2) * μ = 0 := by linarith
    simpa [hη, ha] using this
  -- Expand the second-moment equation.
  have hA2 : ∑ i, (1 - η * a i ^ 2) ^ 2 = n - 2 * η * ∑ i, a i ^ 2 + η ^ 2 * ∑ i, a i ^ 4 := by
    simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
    simp; ring_nf
  have hB2 : ∑ i, (η * a i * r i) ^ 2 = η ^ 2 * ∑ i, a i ^ 2 * r i ^ 2 := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [hμ0, mul_zero, add_zero, hA2, hB2] at hV
  rw [eq_div_iff hden]
  field_simp at hV
  have : η * (V * (2 * ∑ i, a i ^ 2 - η * ∑ i, a i ^ 4) - η * (∑ i, a i ^ 2 * r i ^ 2)) = 0 := by
    linear_combination hV
  have := (mul_eq_zero.1 this).resolve_left hη
  linarith

end NeverGaussian
