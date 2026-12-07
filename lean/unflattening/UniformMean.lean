/-
Exact uniform-prior mean of the off-diagonal purity, Eq. (offdiag-mean), mirroring
`offdiag_uniform_mean` in `unflattening/utils/purity.py`.

The paper states `μ_n = n/3 - 5/9 + O(2^{-n})`. Here the remainder is made exact:
`μ_n = n/3 - 5/9 + c_n 2^{-n}` with `c_n = 5/9` for even `n` and `c_n = 4/9` for odd `n`.
-/
import Mathlib

namespace unflattening

open Finset

/-- Uniform-prior mean `μ_n = Σ_{d<n, d odd} (n-d) 2^{-(d+1)}` of the off-diagonal purity. -/
def offdiagMean (n : ℕ) : ℚ := ∑ d ∈ (range n).filter Odd, (n - d : ℚ) / 2 ^ (d + 1)

/-- Parity-dependent coefficient `c_n` of the exponentially small remainder. -/
def meanCorrection (n : ℕ) : ℚ := if Even n then 5 / 9 else 4 / 9

/-- Partial geometric sum `T_n = Σ_{d<n, d odd} 2^{-(d+1)}`, the increment `μ_{n+1} - μ_n` up to
the new term at `d = n`. -/
def oddGeom (n : ℕ) : ℚ := ∑ d ∈ (range n).filter Odd, (1 : ℚ) / 2 ^ (d + 1)

lemma oddGeom_eq (n : ℕ) :
    oddGeom n = 1 / 3 - (if Even n then 1 else 2) / (3 * 2 ^ n) := by
  induction n with
  | zero => simp [oddGeom]
  | succ n ih =>
    rw [oddGeom, sum_filter, sum_range_succ, ← sum_filter, ← oddGeom, ih]
    simp only [Nat.even_add_one]
    rcases Nat.even_or_odd n with h | h
    · simp only [ite_eq_left h, ite_eq_right (Nat.not_odd_iff_even.mpr h),
        ite_eq_right (not_not.mpr h), pow_succ]
      ring
    · simp only [ite_eq_right (Nat.not_even_iff_odd.mpr h), ite_eq_left h,
        ite_eq_left (Nat.not_even_iff_odd.mpr h), pow_succ]
      field_simp
      ring

lemma offdiagMean_succ (n : ℕ) :
    offdiagMean (n + 1) = offdiagMean n + oddGeom n + if Odd n then 1 / 2 ^ (n + 1) else 0 := by
  simp only [offdiagMean, oddGeom, sum_filter, sum_range_succ, ← sum_add_distrib]
  congr 1
  · refine sum_congr rfl fun d _ => ?_
    split_ifs <;> push_cast <;> ring
  · split_ifs <;> simp

/-- Exact closed form `μ_n = n/3 - 5/9 + c_n 2^{-n}`. -/
theorem offdiagMean_eq (n : ℕ) :
    offdiagMean n = n / 3 - 5 / 9 + meanCorrection n / 2 ^ n := by
  induction n with
  | zero => simp [offdiagMean, meanCorrection]
  | succ n ih =>
    rw [offdiagMean_succ, ih, oddGeom_eq, meanCorrection, meanCorrection]
    simp only [Nat.even_add_one]
    rcases Nat.even_or_odd n with h | h
    · simp only [ite_eq_left h, ite_eq_right (Nat.not_odd_iff_even.mpr h),
        ite_eq_right (not_not.mpr h), pow_succ]
      push_cast
      field_simp
      ring
    · simp only [ite_eq_right (Nat.not_even_iff_odd.mpr h), ite_eq_left h,
        ite_eq_left (Nat.not_even_iff_odd.mpr h), pow_succ]
      push_cast
      field_simp
      ring

/-- The same identity in `ℝ`, for downstream use. -/
theorem offdiagMean_eq_real (n : ℕ) :
    (offdiagMean n : ℝ) = n / 3 - 5 / 9 + (meanCorrection n : ℝ) / 2 ^ n := by
  rw [offdiagMean_eq]
  push_cast
  ring

/-- The paper's `O(2^{-n})` statement with an explicit constant,
`|μ_n - (n/3 - 5/9)| ≤ (5/9) 2^{-n}`. -/
theorem offdiagMean_sub_le (n : ℕ) : |offdiagMean n - (n / 3 - 5 / 9)| ≤ (5 / 9) / 2 ^ n := by
  have hc : 0 ≤ meanCorrection n ∧ meanCorrection n ≤ 5 / 9 := by
    unfold meanCorrection
    split_ifs <;> norm_num
  rw [offdiagMean_eq, add_sub_cancel_left, abs_of_nonneg (div_nonneg hc.1 (by positivity))]
  gcongr
  exact hc.2

/-! ## Finite checks, evaluated by the kernel -/

example : offdiagMean 1 = 0 := by decide +kernel
example : offdiagMean 2 = 1 / 4 := by decide +kernel
example : offdiagMean 3 = 1 / 2 := by decide +kernel
example : offdiagMean 4 = 13 / 16 := by decide +kernel

end unflattening
