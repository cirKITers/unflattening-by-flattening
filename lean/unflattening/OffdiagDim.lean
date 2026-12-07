/-
Dimension counts for the off-diagonal family `g_od` of `Purity.lean`, valid for every `n`.

1. `dim g_od = n(n-1)`: each pair of sites `j < k` carries exactly two basis strings.
2. `d_X(g_od) = n - 1`: only the adjacent `X_k X_{k+1}` strings are `X`-diagonal, since every
   longer string contains an interior `Z` factor.
-/
import unflattening.Purity

namespace unflattening

open Finset

/-! ## Injectivity on the index set -/

/-- The index set of `offdiagBasis` lies in the injectivity domain of `endpointString_injOn`. -/
lemma offdiagIndex_subset (n : ℕ) :
    ↑((univ : Finset (Fin n × Fin n × Pauli × Pauli)).filter fun ⟨j, k, σ, σ'⟩ =>
      j < k ∧ (σ = .X ∨ σ = .Y) ∧ (σ' = .X ∨ σ' = .Y) ∧ (σ = σ' ↔ Odd (k.val - j.val))) ⊆
      {p : Fin n × Fin n × Pauli × Pauli | p.1 < p.2.1 ∧ p.2.2.1 ≠ .I ∧ p.2.2.2 ≠ .I} := by
  rintro ⟨j, k, σ, σ'⟩ hp
  simp only [coe_filter, Set.mem_ofPred_eq, mem_univ, true_and] at hp ⊢
  obtain ⟨hjk, hσ, hσ', -⟩ := hp
  rcases hσ with rfl | rfl <;> rcases hσ' with rfl | rfl <;> simp [hjk]

/-! ## `dim g_od = n(n-1)` -/

/-- For fixed sites `j < k`, exactly two endpoint choices pass the parity filter. -/
lemma sum_pauli_filter {n : ℕ} (j k : Fin n) :
    ∑ σ : Pauli, ∑ σ' : Pauli, (if j < k ∧ (σ = .X ∨ σ = .Y) ∧ (σ' = .X ∨ σ' = .Y) ∧
      (σ = σ' ↔ Odd (k.val - j.val)) then 1 else 0) = if j < k then 2 else 0 := by
  by_cases hjk : j < k
  · by_cases hodd : Odd (k.val - j.val)
    · simp only [hjk, hodd, iff_true, true_and, sum_boole, Nat.cast_id, ↓reduceIte]
      decide
    · simp only [hjk, hodd, iff_false, true_and, sum_boole, Nat.cast_id, ↓reduceIte]
      decide
  · simp only [hjk, false_and, ↓reduceIte, sum_const_zero]

/-- Number of ordered site pairs `j < k`, counted twice: `n(n-1)`. -/
lemma sum_lt_two (n : ℕ) : ∑ j : Fin n, ∑ k : Fin n, (if j < k then 2 else 0) = n * (n - 1) := by
  rw [sum_comm]
  simp only [← sum_filter, sum_const, smul_eq_mul, filter_gt_eq_Iio, Fin.card_Iio]
  rw [Fin.sum_univ_eq_sum_range (fun i => i * 2), ← sum_mul, sum_range_id_mul_two]

/-- `dim g_od = n(n-1)` for every `n`. -/
theorem card_offdiagBasis (n : ℕ) : #(offdiagBasis n) = n * (n - 1) := by
  rw [offdiagBasis, card_image_of_injOn ((endpointString_injOn n).mono (offdiagIndex_subset n)),
    card_filter]
  simp only [Fintype.sum_prod_type, sum_pauli_filter, sum_lt_two]

/-! ## `d_X(g_od) = n - 1` -/

/-- For `j < k`, the string is `X`-diagonal exactly when both endpoints are `X`-diagonal and the
sites are adjacent, so that no interior `Z` factor occurs. -/
lemma isDiag_X_endpointString {n : ℕ} {j k : Fin n} {σ σ' : Pauli} (hjk : j < k) :
    IsDiag .X (endpointString j k σ σ') ↔
      (σ = .I ∨ σ = .X) ∧ (σ' = .I ∨ σ' = .X) ∧ k.val = j.val + 1 := by
  constructor
  · intro h
    refine ⟨by simpa [endpointString] using h j, by simpa [endpointString, hjk.ne'] using h k, ?_⟩
    by_contra hne
    have hl := h ⟨j.val + 1, by omega⟩
    unfold endpointString at hl
    split_ifs at hl with h1 h2 h3
    · exact absurd (show j.val + 1 = j.val from congrArg Fin.val h1) (by omega)
    · exact hne (show k.val = j.val + 1 from (congrArg Fin.val h2).symm)
    · rcases hl with hl | hl <;> cases hl
    · exact h3 ⟨Fin.lt_def.mpr (show j.val < j.val + 1 by omega),
        Fin.lt_def.mpr (show j.val + 1 < k.val by omega)⟩
  · rintro ⟨hσ, hσ', hadj⟩ l
    unfold endpointString
    split_ifs with h1 h2 h3
    · exact hσ
    · exact hσ'
    · omega
    · exact Or.inl rfl

/-- For fixed sites `j, k`, exactly one basis string is `X`-diagonal when `k = j + 1`, none
otherwise. -/
lemma sum_pauli_filter_X {n : ℕ} (j k : Fin n) :
    ∑ σ : Pauli, ∑ σ' : Pauli, (if (j < k ∧ (σ = .X ∨ σ = .Y) ∧ (σ' = .X ∨ σ' = .Y) ∧
      (σ = σ' ↔ Odd (k.val - j.val))) ∧ IsDiag .X (endpointString j k σ σ') then 1 else 0) =
      if k.val = j.val + 1 then 1 else 0 := by
  by_cases hjk : j < k
  · simp only [isDiag_X_endpointString hjk, hjk, true_and]
    by_cases hadj : k.val = j.val + 1
    · simp only [hadj, add_tsub_cancel_left, odd_one, iff_true, and_true, sum_boole, Nat.cast_id,
        ↓reduceIte]
      decide
    · simp only [hadj, and_false, ↓reduceIte, sum_const_zero]
  · have : k.val ≠ j.val + 1 := by omega
    simp only [hjk, false_and, ↓reduceIte, sum_const_zero, this]

/-- Number of adjacent site pairs `(j, j+1)`: `n - 1`. -/
lemma sum_adjacent (n : ℕ) :
    ∑ j : Fin n, ∑ k : Fin n, (if k.val = j.val + 1 then 1 else 0) = n - 1 := by
  have inner : ∀ j : Fin n, ∑ k : Fin n, (if k.val = j.val + 1 then 1 else 0) =
      if j.val + 1 < n then 1 else 0 := fun j => by
    rw [Fin.sum_univ_eq_sum_range (fun i => if i = j.val + 1 then 1 else 0), sum_ite_eq']
    simp only [mem_range]
  simp only [inner]
  rw [Fin.sum_univ_eq_sum_range (fun i => if i + 1 < n then 1 else 0), ← sum_filter,
    ← card_eq_sum_ones]
  have : {i ∈ range n | i + 1 < n} = range (n - 1) := by
    ext i; simp only [mem_filter, mem_range]; omega
  rw [this, card_range]

/-- `d_X(g_od) = n - 1` for every `n`. -/
theorem dX_offdiag (n : ℕ) : #{s ∈ offdiagBasis n | IsDiag .X s} = n - 1 := by
  rw [offdiagBasis, filter_image,
    card_image_of_injOn ((endpointString_injOn n).mono
      ((offdiagIndex_subset n).trans' (coe_subset.mpr (filter_subset _ _)))),
    filter_filter, card_filter]
  simp only [Fintype.sum_prod_type, sum_pauli_filter_X, sum_adjacent]

end unflattening
