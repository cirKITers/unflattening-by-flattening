/-
Machine-checked arithmetic of the acceptance test in the appendix "Input Transformation".

1. The Markov step, Eq. (fixedq-prob): a `[0, n-1]`-valued random variable with mean `μ_n`
   exceeds `μ_n / 2` with probability at least `(μ_n/2) / (n-1-μ_n/2)`.
2. Rejection sampling with that success probability needs at most `2(n-1)/μ_n - 1` draws
   in expectation.
3. With `μ_n = n/3 - 5/9 + c_n / 2^n`, both bounds are well defined for `n ≥ 2` and tend to
   `1/5` and `5`.
-/
import unflattening.UniformMean

namespace unflattening

open MeasureTheory ProbabilityTheory Filter Topology

/-! ## Markov step, Eq. (fixedq-prob) -/

/-- Markov's inequality applied to `n - 1 - X` for a random variable `X` with values in
`[0, n-1]` and mean `μ`. The event is the paper's `E_x[P_god] ≥ μ_n / 2`, and the bound even
holds for the strict event `μ_n / 2 < X`. -/
theorem accept_prob_ge {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (X : Ω → ℝ) (hX : Measurable X) (n : ℕ) (μ : ℝ) (hge : ∀ ω, 0 ≤ X ω)
    (hle : ∀ ω, X ω ≤ n - 1) (hmean : ∫ ω, X ω ∂P = μ) (hμn : μ / 2 < n - 1) :
    (μ / 2) / (n - 1 - μ / 2) ≤ P.real {ω | μ / 2 ≤ X ω} := by
  set t : ℝ := n - 1 - μ / 2 with ht
  have htpos : 0 < t := by rw [ht]; linarith
  have hXint : Integrable X P :=
    Integrable.of_bound hX.aestronglyMeasurable (n - 1) (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith [hge ω, hle ω])
  have hYint : Integrable (fun ω => (n : ℝ) - 1 - X ω) P := (integrable_const _).sub hXint
  have hYmean : ∫ ω, ((n : ℝ) - 1 - X ω) ∂P = n - 1 - μ := by
    rw [integral_sub (integrable_const _) hXint, integral_const, hmean]; simp
  have hmarkov := mul_meas_ge_le_integral_of_nonneg (μ := P) (f := fun ω => (n : ℝ) - 1 - X ω)
    (ae_of_all _ fun ω => by simpa using hle ω) hYint t
  rw [hYmean] at hmarkov
  have hset : {ω | t ≤ (n : ℝ) - 1 - X ω} = {ω | X ω ≤ μ / 2} := by
    ext ω; simp only [Set.mem_ofPred_eq, ht]; constructor <;> intro h <;> linarith
  rw [hset] at hmarkov
  have hsub : {ω | X ω ≤ μ / 2}ᶜ ⊆ {ω | μ / 2 ≤ X ω} := fun ω h => by
    simp only [Set.mem_compl_iff, Set.mem_ofPred_eq, not_le] at h; exact h.le
  calc (μ / 2) / t = 1 - (n - 1 - μ) / t := by field_simp; ring
    _ ≤ 1 - P.real {ω | X ω ≤ μ / 2} := by
        have : P.real {ω | X ω ≤ μ / 2} ≤ (n - 1 - μ) / t := by
          rw [le_div_iff₀ htpos]; linarith
        linarith
    _ = P.real {ω | X ω ≤ μ / 2}ᶜ := by
        rw [measureReal_compl (measurableSet_le hX measurable_const), probReal_univ]
    _ ≤ P.real {ω | μ / 2 ≤ X ω} := measureReal_mono hsub

/-! ## Algebra behind the two displayed bounds -/

/-- The Markov bound as one minus the failure bound, the form in which it is derived. -/
theorem accept_prob_bound_eq (n μ : ℝ) (h : μ / 2 < n - 1) :
    (μ / 2) / (n - 1 - μ / 2) = 1 - (n - 1 - μ) / (n - 1 - μ / 2) := by
  have : n - 1 - μ / 2 ≠ 0 := by linarith
  rw [eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq this]; ring

/-- The reciprocal of the Markov bound is the paper's `2(n-1)/μ_n - 1`. -/
theorem expected_trials_eq (n μ : ℝ) (hμ : 0 < μ) (h : μ / 2 < n - 1) :
    1 / ((μ / 2) / (n - 1 - μ / 2)) = 2 * (n - 1) / μ - 1 := by
  have : n - 1 - μ / 2 ≠ 0 := by linarith
  field_simp

/-! ## Expected number of draws -/

/-- Mean of the number of draws, one more than Mathlib's geometric number of failures before
the first success: `E[T] = 1 / p`. -/
theorem geometric_trials_mean (p : unitInterval) (hp : p ≠ 0) :
    ∫ k, ((k : ℝ) + 1) ∂geometricMeasure p = 1 / p := by
  have hp0 : (p : ℝ) ≠ 0 := unitInterval.coe_ne_zero.2 hp
  have hr0 : 0 ≤ 1 - (p : ℝ) := by linarith [unitInterval.le_one p]
  have hr1 : 1 - (p : ℝ) < 1 := by linarith [(unitInterval.nonneg p).lt_of_ne' hp0]
  have hr1' : ‖1 - (p : ℝ)‖ < 1 := by rw [Real.norm_eq_abs, abs_of_nonneg hr0]; exact hr1
  have hsum : HasSum (fun k : ℕ => ((1 - (p : ℝ)) ^ k * p) • ((k : ℝ) + 1)) (1 / p) := by
    have := ((hasSum_coe_mul_geometric_of_norm_lt_one hr1').add
      (hasSum_geometric_of_lt_one hr0 hr1)).mul_left (p : ℝ)
    rw [sub_sub_cancel] at this
    convert this using 1
    · ext k; simp only [smul_eq_mul]; ring
    · field_simp; ring
  rw [integral_geometricMeasure hp]
  exact hsum.tsum_eq

/-- Independent rejection sampling with success probability `p ≥ (μ/2)/(n-1-μ/2)` needs at most
`2(n-1)/μ - 1` draws in expectation. -/
-- ponytail: independence of the candidate draws (the geometric model) is the modeling input.
theorem expected_trials_le (n μ : ℝ) (hμ : 0 < μ) (h : μ / 2 < n - 1) (p : unitInterval)
    (hp : (μ / 2) / (n - 1 - μ / 2) ≤ p) :
    ∫ k, ((k : ℝ) + 1) ∂geometricMeasure p ≤ 2 * (n - 1) / μ - 1 := by
  have hpos : 0 < (μ / 2) / (n - 1 - μ / 2) := by apply div_pos <;> linarith
  have hp0 : p ≠ 0 := fun h0 => by
    rw [h0] at hp; simp at hp; linarith
  rw [geometric_trials_mean p hp0, ← expected_trials_eq n μ hμ h]
  exact one_div_le_one_div_of_le hpos hp

/-! ## The uniform-prior mean `μ_n = n/3 - 5/9 + c_n / 2^n` -/

section Mean

variable (μ c : ℕ → ℝ) (hμ : ∀ n, μ n = n / 3 - 5 / 9 + c n / 2 ^ n)
  (hc : ∀ n, 0 ≤ c n ∧ c n ≤ 1)
include hμ hc

omit hμ in
/-- `0 ≤ c_n / 2^n ≤ 1`. -/
lemma tail_bounds (n : ℕ) : 0 ≤ c n / 2 ^ n ∧ c n / 2 ^ n ≤ 1 := by
  have h2 : (1 : ℝ) ≤ 2 ^ n := one_le_pow₀ (by norm_num)
  exact ⟨by have := (hc n).1; positivity,
    div_le_one_of_le₀ (by linarith [(hc n).2]) (by positivity)⟩

/-- `μ_n > 0` for `n ≥ 2` (`μ_2 = 1/4`). -/
theorem mean_pos {n : ℕ} (hn : 2 ≤ n) : 0 < μ n := by
  have : (2 : ℝ) ≤ n := by exact_mod_cast hn
  rw [hμ]; linarith [(tail_bounds c hc n).1]

/-- `μ_n / 2 < n - 1` for `n ≥ 2`, so the Markov denominator is positive. -/
theorem mean_half_lt {n : ℕ} (hn : 2 ≤ n) : μ n / 2 < n - 1 := by
  have : (2 : ℝ) ≤ n := by exact_mod_cast hn
  rw [hμ]; linarith [(tail_bounds c hc n).2]

omit hμ in
/-- `c_n / 2^n → 0`. -/
lemma tail_tendsto : Tendsto (fun n : ℕ => c n / 2 ^ n) atTop (𝓝 0) := by
  refine squeeze_zero (fun n => (tail_bounds c hc n).1) (fun n => ?_)
    (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num))
  rw [one_div_pow]
  exact div_le_div_of_nonneg_right (hc n).2 (by positivity)

/-- `μ_n / n → 1/3`. -/
lemma mean_div_tendsto : Tendsto (fun n : ℕ => μ n / n) atTop (𝓝 (1 / 3)) := by
  have h : Tendsto (fun n : ℕ => 1 / 3 - 5 / 9 / (n : ℝ) + c n / 2 ^ n / n) atTop
      (𝓝 (1 / 3 - 0 + 0)) :=
    (tendsto_const_nhds.sub (tendsto_const_div_atTop_nhds_zero_nat _)).add
      ((tail_tendsto c hc).div_atTop tendsto_natCast_atTop_atTop)
  rw [sub_zero, add_zero] at h
  refine h.congr' (eventually_atTop.2 ⟨1, fun n hn => ?_⟩)
  have hn' : (n : ℝ) ≠ 0 := by positivity
  change _ = μ n / n
  rw [hμ]; field_simp

/-- Eq. (fixedq-prob): the Markov bound tends to `1/5`. -/
theorem accept_prob_tendsto :
    Tendsto (fun n : ℕ => (μ n / 2) / (n - 1 - μ n / 2)) atTop (𝓝 (1 / 5)) := by
  have h := mean_div_tendsto μ c hμ hc
  have hlim : Tendsto (fun n : ℕ => (μ n / n / 2) / (1 - 1 / n - μ n / n / 2)) atTop
      (𝓝 ((1 / 3 / 2) / (1 - 0 - 1 / 3 / 2))) :=
    (h.div_const 2).div
      ((tendsto_const_nhds.sub tendsto_one_div_atTop_nhds_zero_nat).sub (h.div_const 2))
      (by norm_num)
  rw [show (1 / 3 / 2 : ℝ) / (1 - 0 - 1 / 3 / 2) = 1 / 5 by norm_num] at hlim
  refine hlim.congr' (eventually_atTop.2 ⟨2, fun n hn => ?_⟩)
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hd : (n : ℝ) - 1 - μ n / 2 ≠ 0 := sub_ne_zero.2 (mean_half_lt μ c hμ hc hn).ne'
  field_simp

/-- The expected-trials bound `2(n-1)/μ_n - 1` tends to `5`. -/
theorem expected_trials_tendsto :
    Tendsto (fun n : ℕ => 2 * (n - 1) / μ n - 1) atTop (𝓝 5) := by
  have h := mean_div_tendsto μ c hμ hc
  have hlim : Tendsto (fun n : ℕ => 2 * (1 - 1 / n) / (μ n / n) - 1) atTop
      (𝓝 (2 * (1 - 0) / (1 / 3) - 1)) :=
    (((tendsto_const_nhds.sub tendsto_one_div_atTop_nhds_zero_nat).const_mul 2).div h
      (by norm_num)).sub_const 1
  rw [show (2 * (1 - 0) / (1 / 3) - 1 : ℝ) = 5 by norm_num] at hlim
  refine hlim.congr' (eventually_atTop.2 ⟨2, fun n hn => ?_⟩)
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hμ' : μ n ≠ 0 := (mean_pos μ c hμ hc hn).ne'
  field_simp

end Mean

/-! ## Instantiation with the exact mean of `UniformMean.lean` -/

lemma meanCorrection_bounds (n : ℕ) :
    0 ≤ (meanCorrection n : ℝ) ∧ (meanCorrection n : ℝ) ≤ 1 := by
  unfold meanCorrection; split_ifs <;> norm_num

/-- `μ_n / 2 < n - 1` for the uniform-prior mean, `n ≥ 2`. -/
theorem offdiagMean_half_lt {n : ℕ} (hn : 2 ≤ n) : (offdiagMean n : ℝ) / 2 < n - 1 :=
  mean_half_lt _ _ offdiagMean_eq_real meanCorrection_bounds hn

/-- Eq. (fixedq-prob) with the uniform-prior mean: the Markov bound tends to `1/5`. -/
theorem accept_prob_tendsto_offdiag :
    Tendsto (fun n : ℕ => ((offdiagMean n : ℝ) / 2) / (n - 1 - (offdiagMean n : ℝ) / 2)) atTop
      (𝓝 (1 / 5)) :=
  accept_prob_tendsto _ _ offdiagMean_eq_real meanCorrection_bounds

/-- The expected-trials bound `2(n-1)/μ_n - 1` with the uniform-prior mean tends to `5`. -/
theorem expected_trials_tendsto_offdiag :
    Tendsto (fun n : ℕ => 2 * (n - 1) / (offdiagMean n : ℝ) - 1) atTop (𝓝 5) :=
  expected_trials_tendsto _ _ offdiagMean_eq_real meanCorrection_bounds

end unflattening
