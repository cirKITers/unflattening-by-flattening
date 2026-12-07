/-
Machine-checked purity statements from the paper, mirroring `unflattening/utils/purity.py`.

1. The matchgate closed form, Eq. (productform), lies in the band `[n-1, n]`.
2. The floor identity: at a computational-basis input, the purity equals `d_Z(g)`.
3. The off-diagonal family is floor-free, `d_Z(g_od) = 0`, so its purity vanishes there.

`OffdiagDim.lean`, `Matchgate.lean`, `UniformMean.lean` and `Acceptance.lean` build on this file.
-/
import Mathlib

namespace unflattening

open Finset Real

/-! ## Matchgate purity band -/

/-- Closed-form matchgate g-purity, Eq. (productform), with `⟨Z_k⟩ = cos φ_k` for `R_y` loading.
The closed form itself is taken from the paper, not derived here. -/
noncomputable def matchgatePurity (n : ℕ) (φ : Fin n → ℝ) : ℝ :=
  (n - 1 : ℝ) + ∏ k, cos (φ k) ^ 2

/-- For every angle configuration, `n - 1 ≤ P_g ≤ n`. -/
theorem matchgatePurity_band (n : ℕ) (φ : Fin n → ℝ) :
    (n - 1 : ℝ) ≤ matchgatePurity n φ ∧ matchgatePurity n φ ≤ n := by
  have h0 : 0 ≤ ∏ k, cos (φ k) ^ 2 := prod_nonneg fun k _ => sq_nonneg _
  have h1 : ∏ k, cos (φ k) ^ 2 ≤ 1 :=
    prod_le_one₀ (fun k _ => sq_nonneg _) fun k _ => cos_sq_le_one _
  unfold matchgatePurity
  constructor <;> linarith

/-! ## Floor identity `P_g(|b⟩⟨b|) = d_Z(g)` -/

/-- Single-qubit Pauli operators, the letters of a Pauli string `Fin n → Pauli`. -/
inductive Pauli
  | I | X | Y | Z
  deriving DecidableEq, Repr

-- ponytail: hand-written, `deriving Fintype` fails on Mathlib v4.34.1
instance : Fintype Pauli := ⟨{.I, .X, .Y, .Z}, fun P => by cases P <;> decide⟩

/-- `⟨b|P|b⟩` for a computational-basis state `|b⟩`, where `b = true` is `|1⟩`.
This table is a modeling input. It is not derived from Pauli matrices. -/
def Pauli.expZ : Pauli → Bool → ℤ
  | .I, _ => 1
  | .Z, b => if b then -1 else 1
  | .X, _ => 0
  | .Y, _ => 0

/-- A string is diagonal in the eigenbasis of `A` when every factor is `I` or `A`. -/
def IsDiag {n : ℕ} (A : Pauli) (s : Fin n → Pauli) : Prop := ∀ k, s k = .I ∨ s k = A

instance {n : ℕ} (A : Pauli) : DecidablePred (IsDiag (n := n) A) :=
  fun _ => Fintype.decidableForallFintype

/-- Pauli-basis g-purity of `|b⟩⟨b|`, summed over the basis strings `S` of `i g`.
On a product state, each string expectation factorizes over sites. -/
def purityZ {n : ℕ} (S : Finset (Fin n → Pauli)) (b : Fin n → Bool) : ℤ :=
  ∑ s ∈ S, (∏ k, (s k).expZ (b k)) ^ 2

lemma Pauli.expZ_sq (P : Pauli) (c : Bool) :
    P.expZ c ^ 2 = if P = .I ∨ P = .Z then 1 else 0 := by
  cases P <;> cases c <;> decide

/-- At every computational-basis input, the purity counts the `Z`-diagonal basis strings. -/
theorem purityZ_eq_dZ {n : ℕ} (S : Finset (Fin n → Pauli)) (b : Fin n → Bool) :
    purityZ S b = #{s ∈ S | IsDiag .Z s} := by
  rw [purityZ, card_filter]
  push_cast
  refine sum_congr rfl fun s _ => ?_
  simp only [← prod_pow, Pauli.expZ_sq, Fintype.prod_boole, IsDiag]

/-! ## The off-diagonal family is floor-free -/

/-- String with `σ` at site `j`, `σ'` at site `k`, `Z` in between, and `I` elsewhere. -/
def endpointString {n : ℕ} (j k : Fin n) (σ σ' : Pauli) : Fin n → Pauli := fun l =>
  if l = j then σ else if l = k then σ' else if j < l ∧ l < k then .Z else .I

/-- The support of an endpoint string with non-identity endpoints is the site interval `[j, k]`. -/
lemma endpointString_ne_I {n : ℕ} {j k : Fin n} {σ σ' : Pauli} (hjk : j < k) (hσ : σ ≠ .I)
    (hσ' : σ' ≠ .I) (l : Fin n) : endpointString j k σ σ' l ≠ .I ↔ j ≤ l ∧ l ≤ k := by
  unfold endpointString
  split_ifs with h1 h2 h3 <;> simp_all <;> omega

/-- `endpointString` is injective on tuples with `j < k` and non-identity endpoints:
`j` and `k` are the first and last site of the support, `σ` and `σ'` the letters there. -/
theorem endpointString_injOn (n : ℕ) :
    Set.InjOn (fun p : Fin n × Fin n × Pauli × Pauli => endpointString p.1 p.2.1 p.2.2.1 p.2.2.2)
      {p | p.1 < p.2.1 ∧ p.2.2.1 ≠ .I ∧ p.2.2.2 ≠ .I} := by
  rintro ⟨j, k, σ, σ'⟩ ⟨hjk, hσ, hσ'⟩ ⟨j', k', τ, τ'⟩ ⟨hjk', hτ, hτ'⟩ h
  simp only at h hjk hσ hσ' hjk' hτ hτ'
  have hsupp : ∀ l, (j ≤ l ∧ l ≤ k) ↔ (j' ≤ l ∧ l ≤ k') := fun l => by
    rw [← endpointString_ne_I hjk hσ hσ', ← endpointString_ne_I hjk' hτ hτ', h]
  have hj : j = j' := by have := hsupp j; have := hsupp j'; omega
  have hk : k = k' := by have := hsupp k; have := hsupp k'; omega
  subst hj hk
  have h1 := congrFun h j
  have h2 := congrFun h k
  simp [endpointString, hjk.ne'] at h1 h2
  simp [h1, h2]

/-- Pauli basis of `i g_od`: `XX` and `YY` endpoints at odd separation, `XY` and `YX` endpoints at
even separation, joined by interior `Z` factors (Wiersema et al. 2024). -/
def offdiagBasis (n : ℕ) : Finset (Fin n → Pauli) :=
  ((univ : Finset (Fin n × Fin n × Pauli × Pauli)).filter fun ⟨j, k, σ, σ'⟩ =>
      j < k ∧ (σ = .X ∨ σ = .Y) ∧ (σ' = .X ∨ σ' = .Y) ∧ (σ = σ' ↔ Odd (k.val - j.val))).image
    fun ⟨j, k, σ, σ'⟩ => endpointString j k σ σ'

/-- `d_Z(g_od) = 0`: every basis string has an `X` or `Y` factor at its first endpoint. -/
theorem dZ_offdiag (n : ℕ) : #{s ∈ offdiagBasis n | IsDiag .Z s} = 0 := by
  rw [card_eq_zero, filter_eq_empty_iff]
  intro s hs hdiag
  simp only [offdiagBasis, mem_image, mem_filter] at hs
  obtain ⟨⟨j, k, σ, σ'⟩, ⟨-, -, hσ, -, -⟩, rfl⟩ := hs
  rcases hdiag j with h | h <;> rcases hσ with rfl | rfl <;> simp [endpointString] at h

/-- Hence the off-diagonal purity vanishes at every computational-basis input. -/
theorem purityZ_offdiag (n : ℕ) (b : Fin n → Bool) : purityZ (offdiagBasis n) b = 0 := by
  rw [purityZ_eq_dZ, dZ_offdiag, Nat.cast_zero]

end unflattening
