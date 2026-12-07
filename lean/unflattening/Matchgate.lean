/-
Derivation of the matchgate closed form, Eq. (productform), from the Pauli basis of `i so(2n)`:
summing the squared expectations of the basis strings on the `R_y` product state telescopes to
`(n - 1) + ∏_k cos² φ_k`, so `matchgatePurity` is no longer an input.
-/
import unflattening.Purity

namespace unflattening

open Finset Real

/-! ## Expectation table and matchgate basis -/

/-- `⟨ψ|P|ψ⟩` for the single-qubit state `|ψ⟩ = R_y(φ)|0⟩`.
This table is a modeling input. It is not derived from Pauli matrices. -/
noncomputable def Pauli.expRy : Pauli → ℝ → ℝ
  | .I, _ => 1
  | .X, φ => sin φ
  | .Y, _ => 0
  | .Z, φ => cos φ

/-- The single-site string `Z_k`. -/
def singleZ {n : ℕ} (k : Fin n) : Fin n → Pauli := fun l => if l = k then .Z else .I

/-- Index set of the two-endpoint strings: `j < k` and `σ, σ' ∈ {X, Y}`. -/
def endpointIndex (n : ℕ) : Finset (Fin n × Fin n × Pauli × Pauli) :=
  univ.filter fun ⟨j, k, σ, σ'⟩ => j < k ∧ (σ = .X ∨ σ = .Y) ∧ (σ' = .X ∨ σ' = .Y)

/-- Pauli basis of `i so(2n)`: the single-site `Z_k` and the two-endpoint strings
`σ_j (∏_{j<l<k} Z_l) σ'_k` with `σ, σ' ∈ {X, Y}` (Ragone et al. 2024, Supplementary Eq. (97)). -/
def matchgateBasis (n : ℕ) : Finset (Fin n → Pauli) :=
  univ.image singleZ ∪ (endpointIndex n).image fun ⟨j, k, σ, σ'⟩ => endpointString j k σ σ'

/-- Pauli-basis g-purity of the `R_y` product state, summed over the basis strings `S` of `i g`.
Each string expectation factorizes over sites. -/
noncomputable def purityRy {n : ℕ} (S : Finset (Fin n → Pauli)) (φ : Fin n → ℝ) : ℝ :=
  ∑ s ∈ S, (∏ k, (s k).expRy (φ k)) ^ 2

/-! ## The basis strings are distinct -/

lemma singleZ_injective {n : ℕ} : Function.Injective (singleZ (n := n)) := by
  intro k k' h
  have := congrFun h k
  by_contra hne
  simp [singleZ, hne] at this

/-- The index set lies in the injectivity domain of `endpointString_injOn`. -/
lemma endpointIndex_subset (n : ℕ) :
    ↑(endpointIndex n) ⊆
      {p : Fin n × Fin n × Pauli × Pauli | p.1 < p.2.1 ∧ p.2.2.1 ≠ .I ∧ p.2.2.2 ≠ .I} := by
  rintro ⟨j, k, σ, σ'⟩ hp
  simp only [endpointIndex, coe_filter, Set.mem_ofPred_eq, mem_univ, true_and] at hp ⊢
  obtain ⟨hjk, hσ, hσ'⟩ := hp
  rcases hσ with rfl | rfl <;> rcases hσ' with rfl | rfl <;> simp [hjk]

lemma disjoint_singleZ_endpoint (n : ℕ) :
    Disjoint (univ.image singleZ)
      ((endpointIndex n).image fun ⟨j, k, σ, σ'⟩ => endpointString j k σ σ') := by
  rw [disjoint_left]
  intro s hs hs'
  simp only [endpointIndex, mem_image, mem_filter, mem_univ, true_and] at hs hs'
  obtain ⟨k, rfl⟩ := hs
  obtain ⟨⟨j, k', σ, σ'⟩, ⟨-, hσ, -⟩, h⟩ := hs'
  have := congrFun h j
  rcases hσ with rfl | rfl <;> simp [endpointString, singleZ] at this <;> split_ifs at this

/-! ## Expectation of each basis string -/

lemma Pauli.sum_univ (g : Pauli → ℝ) : ∑ P, g P = g .I + g .X + g .Y + g .Z := by
  change ∑ P ∈ ({.I, .X, .Y, .Z} : Finset Pauli), g P = _
  rw [sum_insert (by decide), sum_insert (by decide), sum_insert (by decide), sum_singleton]
  ring

lemma prod_expRy_singleZ {n : ℕ} (φ : Fin n → ℝ) (k : Fin n) :
    ∏ l, (singleZ k l).expRy (φ l) = cos (φ k) := by
  have h : ∀ l, (singleZ k l).expRy (φ l) = if l = k then cos (φ l) else 1 := by
    intro l; unfold singleZ; split_ifs <;> rfl
  simp [h]

/-- `⟨σ_j (∏ Z_l) σ'_k⟩ = ⟨σ⟩_j ⟨σ'⟩_k ∏_{j<l<k} cos φ_l` on the `R_y` product state. -/
lemma prod_expRy_endpointString {n : ℕ} (φ : Fin n → ℝ) {j k : Fin n} (hjk : j < k)
    (σ σ' : Pauli) :
    ∏ l, (endpointString j k σ σ' l).expRy (φ l) =
      σ.expRy (φ j) * σ'.expRy (φ k) * ∏ l, (if j < l ∧ l < k then cos (φ l) else 1) := by
  have h : ∀ l, (endpointString j k σ σ' l).expRy (φ l) =
      (if l = j then σ.expRy (φ j) else 1) * (if l = k then σ'.expRy (φ k) else 1) *
        (if j < l ∧ l < k then cos (φ l) else 1) := by
    intro l
    have hkj : k ≠ j := hjk.ne'
    unfold endpointString
    split_ifs <;> simp_all [Pauli.expRy]
  simp only [h, prod_mul_distrib, prod_ite_eq', mem_univ, ite_true]

/-- Summed over the endpoint letters, only `σ = σ' = X` contributes, since `⟨Y⟩ = 0`. -/
lemma sum_sq_expRy_endpointString {n : ℕ} (φ : Fin n → ℝ) (j k : Fin n) :
    ∑ σ, ∑ σ', (if j < k ∧ (σ = .X ∨ σ = .Y) ∧ (σ' = .X ∨ σ' = .Y) then
        (∏ l, (endpointString j k σ σ' l).expRy (φ l)) ^ 2 else 0) =
      if j < k then
        sin (φ j) ^ 2 * sin (φ k) ^ 2 * ∏ l, (if j < l ∧ l < k then cos (φ l) ^ 2 else 1)
      else 0 := by
  by_cases hjk : j < k
  · simp only [Pauli.sum_univ, prod_expRy_endpointString φ hjk, hjk, true_and]
    simp [Pauli.expRy, mul_pow, ← prod_pow]
  · simp [hjk]

/-! ## The telescoping sum -/

/-- `Σ_{j<m} (1 - c_j) ∏_{j<l<m} c_l = 1 - ∏_{l<m} c_l`. -/
lemma sum_one_sub_mul_prod_Ico (c : ℕ → ℝ) (m : ℕ) :
    ∑ j ∈ range m, (1 - c j) * ∏ l ∈ Ico (j + 1) m, c l = 1 - ∏ l ∈ range m, c l := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [sum_range_succ, prod_range_succ, Ico_self, prod_empty, mul_one,
      sum_congr rfl fun j hj => by rw [prod_Ico_succ_top (mem_range.mp hj), ← mul_assoc],
      ← sum_mul]
    linear_combination c m * ih

/-- Eq. (productform) for ℕ-indexed `c_k = cos² φ_k`:
`Σ_k c_k + Σ_{j<k} (1 - c_j)(1 - c_k) ∏_{j<l<k} c_l = (n - 1) + ∏_k c_k`. -/
lemma telescope_Ico (c : ℕ → ℝ) (n : ℕ) :
    ∑ k ∈ range n, c k + ∑ j ∈ range n, ∑ k ∈ range n,
        (if j < k then (1 - c j) * (1 - c k) * ∏ l ∈ Ico (j + 1) k, c l else 0) =
      (n - 1 : ℝ) + ∏ k ∈ range n, c k := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 : ∑ k ∈ range n,
        (if n < k then (1 - c n) * (1 - c k) * ∏ l ∈ Ico (n + 1) k, c l else 0) = 0 :=
      sum_eq_zero fun k hk => ite_eq_right (by have := mem_range.mp hk; omega)
    have h2 : ∑ j ∈ range n,
        (if j < n then (1 - c j) * (1 - c n) * ∏ l ∈ Ico (j + 1) n, c l else 0) =
        (1 - c n) * (1 - ∏ l ∈ range n, c l) := by
      rw [← sum_one_sub_mul_prod_Ico c n, mul_sum]
      exact sum_congr rfl fun j hj => by rw [ite_eq_left (mem_range.mp hj)]; ring
    simp only [sum_range_succ, prod_range_succ, sum_add_distrib, h1, h2, lt_self_iff_false,
      ite_false, add_zero]
    push_cast
    linear_combination ih

/-- The same identity with the interior product written over `range n`. -/
lemma telescope_range (c : ℕ → ℝ) (n : ℕ) :
    ∑ k ∈ range n, c k + ∑ j ∈ range n, ∑ k ∈ range n,
        (if j < k then (1 - c j) * (1 - c k) * ∏ l ∈ range n, (if j < l ∧ l < k then c l else 1)
        else 0) =
      (n - 1 : ℝ) + ∏ k ∈ range n, c k := by
  rw [← telescope_Ico c n]
  congr 1
  refine sum_congr rfl fun j _ => sum_congr rfl fun k hk => ?_
  rw [← prod_filter]
  congr 3
  ext l
  have := mem_range.mp hk
  simp only [mem_filter, mem_range, mem_Ico]
  omega

/-! ## Eq. (productform) -/

/-- The matchgate purity of the `R_y` product state equals the closed form
`(n - 1) + ∏_k cos² φ_k`, derived from the basis by the telescoping sum. -/
theorem purityRy_matchgate (n : ℕ) (φ : Fin n → ℝ) :
    purityRy (matchgateBasis n) φ = matchgatePurity n φ := by
  rw [purityRy, matchgateBasis, sum_union (disjoint_singleZ_endpoint n),
    sum_image singleZ_injective.injOn, sum_image]
  swap
  · exact (endpointString_injOn n).mono (endpointIndex_subset n)
  simp only [prod_expRy_singleZ, endpointIndex, sum_filter, Fintype.sum_prod_type,
    sum_sq_expRy_endpointString]
  -- transport to ℕ-indexed sequences
  set c : ℕ → ℝ := fun i => if h : i < n then cos (φ ⟨i, h⟩) ^ 2 else 1 with hc_def
  have hc : ∀ i : Fin n, cos (φ i) ^ 2 = c i := fun i => by simp [hc_def, i.isLt]
  have hs : ∀ i : Fin n, sin (φ i) ^ 2 = 1 - c i := fun i => by rw [sin_sq, hc]
  have key := telescope_range c n
  simp only [sum_range, prod_range] at key
  simp only [matchgatePurity, hc, hs, Fin.lt_def]
  exact key

/-! ## `dim so(2n) = n(2n - 1)` -/

/-- The matchgate basis has `n + 4 · C(n, 2) = n(2n - 1)` strings, the dimension of `so(2n)`. -/
theorem card_matchgateBasis (n : ℕ) : #(matchgateBasis n) = n * (2 * n - 1) := by
  have hidx : endpointIndex n =
      ((univ.filter fun p : Fin n × Fin n => p.1 < p.2) ×ˢ
        ({Pauli.X, Pauli.Y} ×ˢ {Pauli.X, Pauli.Y})).map (Equiv.prodAssoc _ _ _).toEmbedding := by
    ext ⟨j, k, σ, σ'⟩; simp [endpointIndex]
  have hXY : #({Pauli.X, Pauli.Y} : Finset Pauli) = 2 := by decide
  rw [matchgateBasis, card_union_of_disjoint (disjoint_singleZ_endpoint n),
    card_image_of_injective _ singleZ_injective, card_image_of_injOn, card_univ, Fintype.card_fin,
    hidx, card_map, card_product, card_product, Fintype.card_product_filter_lt, Fintype.card_fin,
    hXY]
  swap
  · exact (endpointString_injOn n).mono (endpointIndex_subset n)
  cases n with
  | zero => rfl
  | succ n =>
    have h := Nat.add_one_mul_choose_eq n 1
    rw [Nat.choose_one_right] at h
    norm_num at h
    have h2 : 2 * (n + 1) - 1 = 2 * n + 1 := by omega
    rw [h2]
    nlinarith [h]

end unflattening
