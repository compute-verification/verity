module

public import Proofs.Constructions.FlockTyped.InnerRecovery
public import Proofs.Constructions.FlockTyped.InnerSeal

/-! The close case for the actual verifier. The pad vector is selected
before any row, and the scalar opening before β. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common Code
open scoped NNReal

/-- For a fixed pair of recovered words, one h works against all later
choices of messages. Outside the two exceptions for the sealed scalar,
count the challenge prefixes permitting *any* passing close answer when
the product or a row is false. The queries may even be chosen by the
prover here. Their randomness is used only for the far case. -/
theorem hits_checkInner_close {F Digest Draw : Type} [Field F] [Fintype F] [DecidableEq F]
    [CharP F 2] [DecidableEq Digest] {S : Constraints} {N : ℕ} [NeZero N]
    [NeZero (padCount S + innerPadding)] (dom : Fin N ↪ F) (fits : padCount S + innerPadding ≤ N)
    (δ : ℝ≥0) (radius : δ ≤ relativeUniqueDecodingRadius
      (ReedSolomon.code dom (padCount S + innerPadding) : Set (Fin N → F))) (U V : Fin N → F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (unpack : F → Word)
    (inj : Function.Injective unpack) (point : ℕ → F) (low : F → ℕ) (root : Digest) :
    ∃ h : Fin (padCount S) → F, ∀ (elements : List F), elements.Nodup →
      ∀ (rows : List (Equation (Affine F (padCount S)))) (ρ σ : F → F),
      let n := rows.length + 3
      ∀ (digest : F → (Fin n → F) → Digest) (answer : F → (Fin n → F) → Draw → Option (F × List Bool))
        (runs : F → (Fin n → F) → List Draw),
      (¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
        ∀ e ∈ rows, e.1.eval h = e.2.eval h)) →
      hits (Transfer.pairs (Transfer.pairs elements (draws elements n)) elements) (fun ((ε, γ), β) =>
        ∃ (repeated : F) (y columns : List F) (o : InnerOpenings F Digest) (τ : F) (salt : List Bool),
        let r : InnerResponse F Digest := ⟨repeated, ρ ε, σ ε, digest ε γ, y⟩
        let c : InnerCoins F := ⟨ε, List.ofFn γ, β, columns⟩
        let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r c o
        Hold test.1 ∧ test.2 = true ∧ Veil.Agree δ (fun j => U j + β * V j) (fun j => codeAt y (dom j)) ∧
        savedOpening (fun a : F × List Bool => tauLeaf (unpack a.1) a.2) (digest ε γ)
          (answer ε γ) (runs ε γ) = some (τ, salt) ∧
        HashCollision.between (fun a : Word × List Bool => tauLeaf a.1 a.2)
          (unpack o.τ, o.salt) (unpack τ, salt) = none) ≤ (N + 3) * elements.length ^ (n + 1) := by
  obtain ⟨h, bound⟩ := inner_algebraic (S := S) dom fits δ radius U V
  refine ⟨h, ?_⟩
  intro elements nodup rows ρ σ n digest answer runs bad
  let all := fun ε => rows ++ tripleRows (S := S) ε (ρ ε) (σ ε)
  let saved := fun ε γ => savedOpening (fun a : F × List Bool => tauLeaf (unpack a.1) a.2)
    (digest ε γ) (answer ε γ) (runs ε γ)
  refine (hits.mono _ ?_).trans (bound elements nodup all n (by unfold n; omega)
    (by intro ε; simp [all, tripleRows, n])
    (fun ε => ⟨ρ ε, σ ε, fun _ he => List.mem_append_right _ he⟩)
    (fun ε γ => ((saved ε γ).getD (0, [])).1))
  rintro ⟨⟨ε, γ⟩, β⟩ ⟨repeated, y, columns, o, τ, salt, eqs, ok, close, found, clean⟩
  obtain ⟨len, dot⟩ := checkInner_dot node leaf tauLeaf saltBits unpack point low root rows
    ⟨repeated, ρ ε, σ ε, digest ε γ, y⟩ ⟨ε, List.ofFn γ, β, columns⟩ o inj (answer ε γ) (runs ε γ) τ salt
    eqs ok found clean
  refine ⟨fun good => bad ⟨good.1, fun e he => good.2 e (List.mem_append_left _ he)⟩, y, len, close, ?_⟩
  change saved ε γ = some (τ, salt) at found
  simp only [found, Option.getD_some]
  exact dot

end Constructions.FlockTyped
