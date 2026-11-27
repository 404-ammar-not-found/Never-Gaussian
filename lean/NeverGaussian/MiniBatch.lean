/-
Mini-batches: the results of `TwoPoints`, `LongRun`, `Fractals` and `Golden`
for every batch size `B ≥ 1`.

A data set is a list `v` of votes `bᵢ = xᵢ yᵢ - w*` (one per data point, equally likely),
with `Σ bᵢ = 0` because `w*` is least squares. A batch draws `B` points with replacement,
and its vote `c` is the average of their votes.
-/
import Mathlib
import NeverGaussian.LongRun
import NeverGaussian.Golden

open Filter Topology Set goldenRatio

namespace NeverGaussian

/-! ### One mini-batch step -/

/-- **A mini-batch step.** On data with `xᵢ² = 1`, one step on a batch of `B` points is
`X ← (1-η) X + η c`, where `c` is the batch's average vote `xᵢ yᵢ - w*`. -/
theorem batch_step {B : ℕ} (hB : 0 < B) (x y : Fin B → ℝ) (hx : ∀ i, x i ^ 2 = 1)
    (η w wstar : ℝ) :
    (w - η * ((∑ i, x i * (x i * w - y i)) / B)) - wstar =
      (1 - η) * (w - wstar) + η * ((∑ i, (x i * y i - wstar)) / B) := by
  have hB' : (B : ℝ) ≠ 0 := by positivity
  have h : ∑ i, x i * (x i * w - y i) = ∑ i, (w - x i * y i) :=
    Finset.sum_congr rfl fun i _ => by linear_combination w * hx i
  rw [h]
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  field_simp
  ring

/-! ### Mini-batches are averages (Proposition 3.3) -/

/-- **Mini-batch SGD is the average of `B` single-point runs**, one per batch slot,
after every number of steps. -/
theorem sgd_batch_average {B : ℕ} (hB : 0 < B) (η x₀ : ℝ) (b : Fin B → ℕ → ℝ) (n : ℕ) :
    sgd η x₀ (fun k => (∑ j, b j k) / B) n = (∑ j, sgd η x₀ (b j) n) / B := by
  have hB' : (B : ℝ) ≠ 0 := by positivity
  induction n with
  | zero => simp [sgd]; field_simp
  | succ n ih =>
    simp only [sgd, ih, Finset.sum_add_distrib, ← Finset.mul_sum]
    field_simp

/-- ... and so is the long-run series `X = η Σ (1-η)ᵏ cₖ`, for bounded votes. -/
theorem series_batch_average {B : ℕ} {η M : ℝ} (h0 : 0 < η) (h2 : η < 2)
    (b : Fin B → ℕ → ℝ) (hb : ∀ j k, |b j k| ≤ M) :
    η * ∑' k, (1 - η) ^ k * ((∑ j, b j k) / B) =
      (∑ j, η * ∑' k, (1 - η) ^ k * b j k) / B := by
  have hr : ‖1 - η‖ < 1 := by rw [Real.norm_eq_abs, abs_lt]; constructor <;> linarith
  have hs : ∀ j, Summable fun k => (1 - η) ^ k * b j k := fun j =>
    Summable.of_norm_bounded ((summable_geometric_of_norm_lt_one hr).norm.mul_right M)
      fun k => by rw [norm_mul, norm_pow]; exact mul_le_mul_of_nonneg_left (hb j k) (by positivity)
  simp_rw [mul_div_assoc', Finset.mul_sum, tsum_div_const]
  rw [Summable.tsum_finsetSum fun j _ => hs j, ← Finset.mul_sum, mul_div_assoc]

/-! ### The exact law after `n` steps, for any kick distribution -/

/-- The equally likely values of `Xₙ` when each kick is drawn uniformly from the list `c`. -/
def lawK (η x₀ : ℝ) (c : List ℝ) : ℕ → List ℝ
  | 0 => [x₀]
  | n + 1 => (lawK η x₀ c n).flatMap fun x => c.map fun v => (1 - η) * x + η * v

theorem lawK_length (η x₀ : ℝ) (c : List ℝ) (n : ℕ) :
    (lawK η x₀ c n).length = c.length ^ n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [lawK, List.length_flatMap, List.length_map, pow_succ, ← ih]
    induction lawK η x₀ c n <;> simp_all [add_mul]; ring

/-- `E[Xₙᵐ]`. -/
noncomputable def momentK (η x₀ : ℝ) (c : List ℝ) (m n : ℕ) : ℝ :=
  ((lawK η x₀ c n).map (· ^ m)).sum / c.length ^ n

private lemma sum_flatMap (l : List ℝ) (f : ℝ → List ℝ) :
    (l.flatMap f).sum = (l.map fun x => (f x).sum).sum := by
  induction l <;> simp_all

private lemma sum_map_add_pow (c : List ℝ) (a η : ℝ) (m : ℕ) :
    (c.map fun v => (a + η * v) ^ m).sum =
      ∑ i ∈ Finset.range (m + 1), (m.choose i : ℝ) * a ^ (m - i) * η ^ i *
        (c.map (· ^ i)).sum := by
  have hv : ∀ v : ℝ, (a + η * v) ^ m =
      ∑ i ∈ Finset.range (m + 1), (m.choose i : ℝ) * a ^ (m - i) * η ^ i * v ^ i := fun v => by
    rw [add_comm, add_pow]; exact Finset.sum_congr rfl fun i _ => by ring
  induction c with
  | nil => simp
  | cons v c ih =>
    rw [List.map_cons, List.sum_cons, hv, ih, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by simp only [List.map_cons, List.sum_cons]; ring

private lemma pow_sum_zero (c : List ℝ) : (c.map (· ^ 0)).sum = (c.length : ℝ) := by simp

private lemma pow_sum_one (c : List ℝ) : (c.map (· ^ 1)).sum = c.sum := by simp

/-- One step of the moment recursion, written with the kick's raw moments. -/
private lemma moment_step (η x₀ : ℝ) (c : List ℝ) (m n : ℕ) :
    ((lawK η x₀ c (n + 1)).map (· ^ m)).sum =
      ∑ i ∈ Finset.range (m + 1), (m.choose i : ℝ) * (1 - η) ^ (m - i) * η ^ i *
        (c.map (· ^ i)).sum * ((lawK η x₀ c n).map (· ^ (m - i))).sum := by
  rw [lawK, List.map_flatMap, sum_flatMap]
  simp only [List.map_map, Function.comp_def, sum_map_add_pow, mul_pow]
  induction lawK η x₀ c n with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, ih, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring

/-- With mean-zero kicks from the optimum, the mean stays zero. -/
theorem momentK_one {c : List ℝ} (hc : c.sum = 0) (η : ℝ) (n : ℕ) :
    ((lawK η 0 c n).map (· ^ 1)).sum = 0 := by
  induction n with
  | zero => simp [lawK]
  | succ n ih =>
    simp only [pow_one, List.map_id'] at ih
    rw [moment_step]; simp [Finset.sum_range_succ, hc, ih]

/-- **Second moment:** `E[X'²] = (1-η)² E[X²] + η² E[c²]` for mean-zero kicks. -/
theorem momentK_two_succ {c : List ℝ} (hc : c.sum = 0) (hne : c ≠ []) (η : ℝ) (n : ℕ) :
    momentK η 0 c 2 (n + 1) =
      (1 - η) ^ 2 * momentK η 0 c 2 n + η ^ 2 * ((c.map (· ^ 2)).sum / c.length) := by
  have hL : (c.length : ℝ) ≠ 0 := by simp [hne]
  simp only [momentK]
  rw [moment_step]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, pow_sum_zero, pow_sum_one, hc,
    lawK_length]
  simp
  field_simp
  ring

/-- **Third moment:** `E[X'³] = (1-η)³ E[X³] + η³ E[c³]` for mean-zero kicks from the optimum. -/
theorem momentK_three_succ {c : List ℝ} (hc : c.sum = 0) (hne : c ≠ []) (η : ℝ) (n : ℕ) :
    momentK η 0 c 3 (n + 1) =
      (1 - η) ^ 3 * momentK η 0 c 3 n + η ^ 3 * ((c.map (· ^ 3)).sum / c.length) := by
  have hL : (c.length : ℝ) ≠ 0 := by simp [hne]
  simp only [momentK]
  rw [moment_step]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, pow_sum_zero, pow_sum_one, hc,
    lawK_length]
  have h1 := momentK_one hc η n
  simp only [pow_one, List.map_id'] at h1
  simp [h1]
  field_simp
  ring

/-- A recursion `aₙ₊₁ = r aₙ + s` from `a₀ = 0` with `|r| < 1` tends to `s / (1 - r)`. -/
private lemma affine_rec_limit {a : ℕ → ℝ} {r s : ℝ} (hr : |r| < 1) (ha0 : a 0 = 0)
    (ha : ∀ n, a (n + 1) = r * a n + s) : Tendsto a atTop (𝓝 (s / (1 - r))) := by
  have hform : ∀ n, a n = s / (1 - r) - r ^ n * (s / (1 - r)) := by
    have : 1 - r ≠ 0 := by have := (abs_lt.1 hr).2; linarith
    intro n; induction n with
    | zero => simp [ha0]
    | succ n ih => rw [ha, ih, pow_succ]; field_simp; ring
  rw [funext hform]
  simpa using tendsto_const_nhds.sub
    ((tendsto_pow_atTop_nhds_zero_of_abs_lt_one hr).mul_const (s / (1 - r)))

/-! ### Batch votes -/

/-- The equally likely sums of the votes of a batch of `B` points drawn with replacement. -/
def batchSums (v : List ℝ) : ℕ → List ℝ
  | 0 => [0]
  | B + 1 => (batchSums v B).flatMap fun s => v.map (s + ·)

/-- The equally likely batch votes `c = (b₁ + ⋯ + b_B) / B`. -/
noncomputable def batchVotes (v : List ℝ) (B : ℕ) : List ℝ := (batchSums v B).map (· / B)

/-- The mean squared vote of a single data point, `σ²`. -/
noncomputable def sigma2 (v : List ℝ) : ℝ := (v.map (· ^ 2)).sum / v.length

/-- The mean cubed vote of a single data point, `κ₃(b)`. -/
noncomputable def kappa3 (v : List ℝ) : ℝ := (v.map (· ^ 3)).sum / v.length

theorem batchSums_length (v : List ℝ) (B : ℕ) : (batchSums v B).length = v.length ^ B := by
  induction B with
  | zero => rfl
  | succ B ih =>
    simp only [batchSums, List.length_flatMap, List.length_map, pow_succ, ← ih]
    induction batchSums v B <;> simp_all [add_mul]; ring

private lemma batchSums_pow (v : List ℝ) (B m : ℕ) :
    ((batchSums v (B + 1)).map (· ^ m)).sum =
      ∑ i ∈ Finset.range (m + 1), (m.choose i : ℝ) * (v.map (· ^ i)).sum *
        ((batchSums v B).map (· ^ (m - i))).sum := by
  rw [batchSums, List.map_flatMap, sum_flatMap]
  have := fun s => sum_map_add_pow v s 1 m
  simp only [one_mul, one_pow, mul_one] at this
  simp only [List.map_map, Function.comp_def, this]
  induction batchSums v B with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, ih, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring

theorem batchSums_sum {v : List ℝ} (hv : v.sum = 0) (B : ℕ) : (batchSums v B).sum = 0 := by
  induction B with
  | zero => simp [batchSums]
  | succ B ih =>
    have := batchSums_pow v B 1
    simp [Finset.sum_range_succ, hv, ih] at this
    simpa using this

/-- The sum of squared batch sums is `B Nᴮ σ²`. -/
theorem batchSums_sq {v : List ℝ} (hv : v.sum = 0) (hne : v ≠ []) (B : ℕ) :
    ((batchSums v B).map (· ^ 2)).sum = B * v.length ^ B * sigma2 v := by
  have hN : (v.length : ℝ) ≠ 0 := by simp [hne]
  induction B with
  | zero => simp [batchSums]
  | succ B ih =>
    rw [batchSums_pow]
    have h1 := batchSums_sum hv B
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, pow_sum_zero, pow_sum_one, hv,
      batchSums_length] at *
    simp only [Nat.sub_zero, ih, h1, sigma2, Nat.choose_zero_right, Nat.choose_self]
    push_cast
    field_simp
    ring

/-- The sum of cubed batch sums is `B Nᴮ κ₃(b)`. -/
theorem batchSums_cube {v : List ℝ} (hv : v.sum = 0) (hne : v ≠ []) (B : ℕ) :
    ((batchSums v B).map (· ^ 3)).sum = B * v.length ^ B * kappa3 v := by
  have hN : (v.length : ℝ) ≠ 0 := by simp [hne]
  induction B with
  | zero => simp [batchSums]
  | succ B ih =>
    rw [batchSums_pow]
    have h1 := batchSums_sum hv B
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, pow_sum_zero, pow_sum_one, hv,
      batchSums_length] at *
    simp only [Nat.sub_zero, ih, h1, kappa3, Nat.choose_zero_right, Nat.choose_self]
    push_cast
    field_simp
    ring

theorem batchVotes_ne_nil {v : List ℝ} (hne : v ≠ []) (B : ℕ) : batchVotes v B ≠ [] := by
  rw [← List.length_pos_iff, batchVotes, List.length_map, batchSums_length]
  exact pow_pos (List.length_pos_iff.2 hne) B

private lemma List.sum_map_div_pow (l : List ℝ) (d : ℝ) (m : ℕ) :
    ((l.map (· / d)).map (· ^ m)).sum = (l.map (· ^ m)).sum / d ^ m := by
  induction l <;> simp_all [div_pow, add_div]

theorem batchVotes_sum {v : List ℝ} (hv : v.sum = 0) (B : ℕ) : (batchVotes v B).sum = 0 := by
  have := List.sum_map_div_pow (batchSums v B) B 1
  simp only [pow_one, List.map_id'] at this
  simpa [batchVotes, batchSums_sum hv] using this

/-- **The batch vote has variance `σ² / B`.** -/
theorem batchVotes_var {v : List ℝ} (hv : v.sum = 0) (hne : v ≠ []) {B : ℕ} (hB : 0 < B) :
    ((batchVotes v B).map (· ^ 2)).sum / (batchVotes v B).length = sigma2 v / B := by
  have hN : (v.length : ℝ) ≠ 0 := by simp [hne]
  have hB' : (B : ℝ) ≠ 0 := by positivity
  rw [batchVotes, List.sum_map_div_pow, batchSums_sq hv hne, List.length_map, batchSums_length]
  push_cast
  field_simp

/-- **The batch vote has third moment `κ₃(b) / B²`.** -/
theorem batchVotes_third {v : List ℝ} (hv : v.sum = 0) (hne : v ≠ []) {B : ℕ} (hB : 0 < B) :
    ((batchVotes v B).map (· ^ 3)).sum / (batchVotes v B).length = kappa3 v / B ^ 2 := by
  have hN : (v.length : ℝ) ≠ 0 := by simp [hne]
  have hB' : (B : ℝ) ≠ 0 := by positivity
  rw [batchVotes, List.sum_map_div_pow, batchSums_cube hv hne, List.length_map, batchSums_length]
  push_cast
  field_simp

/-! ### The exact variance and skewness for every batch size (Propositions 4.1, 4.2) -/

/-- **Proposition 4.1 for every `B`:** the long-run variance of mini-batch SGD is
`σ² η / ((2 - η) B)`. -/
theorem batch_variance_limit {v : List ℝ} (hv : v.sum = 0) (hne : v ≠ []) {B : ℕ} (hB : 0 < B)
    {η : ℝ} (h0 : 0 < η) (h2 : η < 2) :
    Tendsto (momentK η 0 (batchVotes v B) 2) atTop (𝓝 (sigma2 v * η / ((2 - η) * B))) := by
  have hr : |(1 - η) ^ 2| < 1 := by rw [abs_of_nonneg (sq_nonneg _)]; nlinarith
  have := affine_rec_limit hr (by simp [momentK, lawK])
    (momentK_two_succ (batchVotes_sum hv B) (batchVotes_ne_nil hne B) η)
  convert this using 2
  rw [batchVotes_var hv hne hB]
  have hB' : (B : ℝ) ≠ 0 := by positivity
  rw [show 1 - (1 - η) ^ 2 = η * (2 - η) by ring]
  field_simp [show (2 - η) ≠ 0 by linarith, h0.ne']

/-- The Gaussian prediction `σ² η / (2B)` is too small, for every batch size. -/
theorem batch_gaussian_underestimates {σ2 η : ℝ} {B : ℕ} (hB : 0 < B) (hσ : 0 < σ2)
    (h0 : 0 < η) (h2 : η < 2) : σ2 * η / (2 * B) < σ2 * η / ((2 - η) * B) := by
  have hB' : (0 : ℝ) < B := by exact_mod_cast hB
  exact div_lt_div_of_pos_left (by positivity) (by nlinarith) (by nlinarith)

/-- **Third moment for every `B`:** `E[X³] → η² κ₃(b) / ((3 - 3η + η²) B²)`. -/
theorem batch_third_moment_limit {v : List ℝ} (hv : v.sum = 0) (hne : v ≠ []) {B : ℕ}
    (hB : 0 < B) {η : ℝ} (h0 : 0 < η) (h1 : η < 1) :
    Tendsto (momentK η 0 (batchVotes v B) 3) atTop
      (𝓝 (η ^ 2 * kappa3 v / ((3 - 3 * η + η ^ 2) * B ^ 2))) := by
  have hr : |(1 - η) ^ 3| < 1 := by
    rw [abs_of_nonneg (pow_nonneg (by linarith) _)]
    exact pow_lt_one₀ (by linarith) (by linarith) (by norm_num)
  have := affine_rec_limit hr (by simp [momentK, lawK])
    (momentK_three_succ (batchVotes_sum hv B) (batchVotes_ne_nil hne B) η)
  convert this using 2
  rw [batchVotes_third hv hne hB]
  have hB' : (B : ℝ) ≠ 0 := by positivity
  have hq : 3 - 3 * η + η ^ 2 ≠ 0 := by nlinarith
  rw [show 1 - (1 - η) ^ 3 = η * (3 - 3 * η + η ^ 2) by ring]
  field_simp [h0.ne']

/-- **Proposition 4.2 for every `B`:** the skewness `E[X³] / E[X²]^{3/2}` converges to
`η² κ₃ / ((3 - 3η + η²) B²)` divided by `(σ² η / ((2 - η) B))^{3/2}`. -/
theorem batch_skewness_limit {v : List ℝ} (hv : v.sum = 0) (hne : v ≠ []) {B : ℕ}
    (hB : 0 < B) {η : ℝ} (h0 : 0 < η) (h1 : η < 1) (hσ : 0 < sigma2 v) :
    Tendsto (fun n => momentK η 0 (batchVotes v B) 3 n /
        momentK η 0 (batchVotes v B) 2 n ^ ((3 : ℝ) / 2)) atTop
      (𝓝 (η ^ 2 * kappa3 v / ((3 - 3 * η + η ^ 2) * B ^ 2) /
        (sigma2 v * η / ((2 - η) * B)) ^ ((3 : ℝ) / 2))) := by
  have hB' : (0 : ℝ) < B := by exact_mod_cast hB
  have hV : 0 < sigma2 v * η / ((2 - η) * B) := by
    apply div_pos (mul_pos hσ h0); nlinarith
  exact (batch_third_moment_limit hv hne hB h0 h1).div
    ((batch_variance_limit hv hne hB h0 (by linarith)).rpow_const (Or.inl hV.ne'))
    (Real.rpow_pos_of_pos hV _).ne'

/-- Balanced data (`b = ±1`, `σ² = 1`): the variance is `η / ((2 - η) B)`. -/
example {B : ℕ} (hB : 0 < B) {η : ℝ} (h0 : 0 < η) (h2 : η < 2) :
    Tendsto (momentK η 0 (batchVotes [1, -1] B) 2) atTop (𝓝 (η / ((2 - η) * B))) := by
  have := batch_variance_limit (v := [1, -1]) (by norm_num) (by simp) hB h0 h2
  simpa [sigma2] using this

/-! ### Gaps for every batch size (Proposition 5.2) -/

/-- The `B + 1` maps for balanced data: `x ↦ (1-η) x + η cₖ` with batch vote `cₖ = 2k/B - 1`. -/
noncomputable def batchMap (η : ℝ) (B k : ℕ) : ℝ → ℝ := fun x => (1 - η) * x + η * (2 * k / B - 1)

private lemma batchMap_image {η : ℝ} (h1 : η < 1) (B k : ℕ) :
    batchMap η B k '' Icc (-1) 1 =
      Icc (η * (2 * k / B - 1) - (1 - η)) (η * (2 * k / B - 1) + (1 - η)) := by
  have hp : 0 < 1 - η := by linarith
  ext y
  simp only [batchMap, mem_image, mem_Icc]
  constructor
  · rintro ⟨x, ⟨hx1, hx2⟩, rfl⟩; constructor <;> nlinarith
  · rintro ⟨hy1, hy2⟩
    refine ⟨(y - η * (2 * k / B - 1)) / (1 - η), ⟨?_, ?_⟩, by field_simp; ring⟩
    · rw [le_div_iff₀ hp]; linarith
    · rw [div_le_iff₀ hp]; linarith

/-- **Proposition 5.2 for every `B`:** the images `f_c([-1,1])` of the `B + 1` maps are
pairwise disjoint if and only if `η > B / (B + 1)`. -/
theorem batch_images_disjoint_iff {B : ℕ} (hB : 0 < B) {η : ℝ} (h0 : 0 < η) (h1 : η < 1) :
    (∀ j k : ℕ, j ≤ B → k ≤ B → j ≠ k →
      Disjoint (batchMap η B j '' Icc (-1) 1) (batchMap η B k '' Icc (-1) 1)) ↔
      (B : ℝ) / (B + 1) < η := by
  have hB' : (0 : ℝ) < B := by exact_mod_cast hB
  simp only [batchMap_image h1, Set.disjoint_left, mem_Icc]
  rw [div_lt_iff₀ (by linarith)]
  -- Neighbouring centres are `2η/B` apart; the intervals have length `2(1-η)`.
  have e : ∀ a b : ℕ, η * (2 * b / B - 1) - η * (2 * a / B - 1) = 2 * η * (b - a) / B := by
    intro a b; ring
  constructor
  · intro h
    by_contra hη; rw [not_lt] at hη
    have e0 : η * (2 * ((0 : ℕ) : ℝ) / B - 1) = -η := by simp
    have e1 : η * (2 * ((1 : ℕ) : ℝ) / B - 1) = 2 * η / B - η := by push_cast; ring
    have hk : 2 * η / B ≤ 2 * (1 - η) := by rw [div_le_iff₀ hB']; nlinarith
    refine h 0 1 (Nat.zero_le _) hB (by norm_num) (a := η * (2 * (0 : ℕ) / B - 1) + (1 - η))
      ⟨by linarith, le_refl _⟩ ⟨?_, ?_⟩
    · rw [e0, e1]; linarith
    · have : 0 < 2 * η / B := by positivity
      rw [e0, e1]; linarith
  · intro hη j k _ _ hjk x ⟨hx1, hx2⟩ ⟨hx3, hx4⟩
    have gap : ∀ a b : ℕ, a < b →
        η * (2 * a / B - 1) + (1 - η) < η * (2 * b / B - 1) - (1 - η) := by
      intro a b hab
      have hab' : (a : ℝ) + 1 ≤ b := by exact_mod_cast hab
      have h2 : 2 * (1 - η) < 2 * η * (b - a) / B := by
        rw [lt_div_iff₀ hB']; nlinarith
      linarith [e a b]
    rcases lt_or_gt_of_ne hjk with h | h
    · linarith [gap j k h]
    · linarith [gap k j h]

/-! ### Golden-ratio collisions for every batch size -/

theorem batchSums_mem_extremes (B : ℕ) :
    (B : ℝ) ∈ batchSums [1, -1] B ∧ -(B : ℝ) ∈ batchSums [1, -1] B := by
  induction B with
  | zero => simp [batchSums]
  | succ B ih =>
    simp only [batchSums, List.mem_flatMap]
    exact ⟨⟨B, ih.1, List.mem_map.2 ⟨1, by simp, by push_cast; ring⟩⟩,
      ⟨-B, ih.2, List.mem_map.2 ⟨-1, by simp, by push_cast; ring⟩⟩⟩

/-- On balanced data every batch size can produce the votes `+1` and `-1`
(all points agree), ... -/
theorem one_mem_batchVotes {B : ℕ} (hB : 0 < B) :
    (1 : ℝ) ∈ batchVotes [1, -1] B ∧ (-1 : ℝ) ∈ batchVotes [1, -1] B := by
  have hB' : (B : ℝ) ≠ 0 := by positivity
  obtain ⟨h1, h2⟩ := batchSums_mem_extremes B
  exact ⟨List.mem_map.2 ⟨B, h1, div_self hB'⟩, List.mem_map.2 ⟨-B, h2, by field_simp⟩⟩

/-- ... so at `η = 1 - 1/φ` the batch-vote sequences `+ - -` and `- + +` collide
for every `B`: both give `0`. -/
theorem batch_golden_collision {B : ℕ} (hB : 0 < B) :
    ∃ c c' : Fin 3 → ℝ, (∀ i, c i ∈ batchVotes [1, -1] B) ∧ (∀ i, c' i ∈ batchVotes [1, -1] B) ∧
      c ≠ c' ∧
      (let η := 1 - 1 / φ
       η * c 0 + η * (1 - η) * c 1 + η * (1 - η) ^ 2 * c 2 = 0 ∧
       η * c' 0 + η * (1 - η) * c' 1 + η * (1 - η) ^ 2 * c' 2 = 0) := by
  obtain ⟨hp, hm⟩ := one_mem_batchVotes hB
  refine ⟨![1, -1, -1], ![-1, 1, 1], ?_, ?_, ?_, ?_⟩
  rotate_left 3
  · have h := golden_collision
    have h' := golden_collision'
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons] at h h' ⊢
    exact ⟨h, h'⟩
  · intro i; fin_cases i <;> simpa
  · intro i; fin_cases i <;> simpa
  · intro h; have := congrFun h 0; norm_num at this

end NeverGaussian
