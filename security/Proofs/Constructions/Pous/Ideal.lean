import Proofs.Constructions.Pous.Sound
import Properties.Pous.EndToEnd

/-!
# PoUS's two premises for an information count

`IdealKeys` and `QueryFree` are the two premises under which Core's information count (`Space.fresh`) applies to PoUS's
store, stated over the store alone, and what holds of them. `IdealKeys` idealizes a primitive: the stores range over
every primitive of the ring model in place of the code's SHA-512 keys. `QueryFree` is a restriction on the prover's
computation: each answer is a function of its retained state alone, with no query after the address.

* `idealKeys_exists`: `IdealKeys` is met at every payload.
* `queryFree_all_iff`: `QueryFree` with every world passing holds exactly at a state of the whole store,
  `2^19 · 16,448` bits; `not_queryFree_deployed`: so not within the deployed state bound `S₀`.

`QueryFree` quantifies over every world, not only the listed stores, which is more than the count reads.
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd

/-- A world of Core's count for PoUS: the store, one word below `2^16448` per block, and no second target. -/
abbrev World : Type := (Fin (2 ^ 19) → Fin (2 ^ 16448)) × Unit

/-- The store `p2ring` writes for the payload `W` under the ring primitive `ω`, a block as its number. -/
noncomputable def store (W : Bits sch.n) (ω : (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω) :
    Fin (2 ^ 19) → Fin (2 ^ 16448) :=
  fun j => bitsEquiv 16448 ((sch.enc W ω ()).2 j)

/-- **Idealised keys (a named idealisation).** `worlds` lists, once each, exactly the stores `p2ring` writes for `W`
as the primitive ranges over the ring model. The deployed keys are SHA-512 of the salt at `φ = id`, which fix one
store. -/
def IdealKeys (W : Bits sch.n) (worlds : List World) : Prop :=
  worlds.Nodup ∧ ∀ c : Fin (2 ^ 19) → Fin (2 ^ 16448), (c, ()) ∈ worlds ↔ ∃ ω, store W ω = c

/-- **Query-free answers (a named idealisation, Core's `sound`).** Wherever `pass` holds at a world and an address,
`answer` of the prover's `S`-bit state at that world, and the address, is the store's word there. -/
def QueryFree {S : ℕ} (state : World → Bits S) (answer : Bits S → Fin (2 ^ 19) → Fin (2 ^ 16448))
    (pass : World → Fin (2 ^ 19) → Bool) : Prop :=
  ∀ w i, pass w i = true → answer (state w) i = w.1 i

/-- **`IdealKeys` is met**, at every payload: the stores `p2ring` writes, listed once each. -/
theorem idealKeys_exists (W : Bits sch.n) : ∃ worlds, IdealKeys W worlds := by
  classical
  exact ⟨(Finset.univ.image fun ω => ((store W ω, ()) : World)).toList, Finset.nodup_toList _, fun c => by simp⟩

/-- `n` words of `w` bits fit `S` bits exactly when `n · w ≤ S`; stated over variables, so no power is evaluated. -/
theorem card_le_bits (n w S : ℕ) : Fintype.card (Fin n → Fin (2 ^ w)) ≤ Fintype.card (Bits S) ↔ n * w ≤ S := by
  rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin,
    ← pow_mul, mul_comm w n]
  exact Nat.pow_le_pow_iff_right (by norm_num)

/-- **A query-free prover that passes every world and address holds the whole store**, and one that does exists:
`QueryFree` at `pass` always true holds of some state and answer exactly when the state has `2^19 · 16,448` bits. -/
theorem queryFree_all_iff {S : ℕ} :
    (∃ (state : World → Bits S) (answer : Bits S → Fin (2 ^ 19) → Fin (2 ^ 16448)),
      QueryFree state answer fun _ _ => true) ↔ 2 ^ 19 * 16448 ≤ S := by
  constructor
  · rintro ⟨state, answer, h⟩
    have hinj : Function.Injective fun c : Fin (2 ^ 19) → Fin (2 ^ 16448) => state (c, ()) := by
      intro c c' he
      funext i
      have h1 : answer (state (c, ())) i = c i := h (c, ()) i rfl
      have h2 : answer (state (c', ())) i = c' i := h (c', ()) i rfl
      rw [← h1, ← h2]
      exact congrArg (answer · i) he
    exact (card_le_bits _ _ S).1 (Fintype.card_le_of_injective _ hinj)
  · intro hS
    obtain ⟨f⟩ := Function.Embedding.nonempty_of_card_le ((card_le_bits _ _ S).2 hS)
    refine ⟨fun w => f w.1, fun σ => Function.invFun f σ, fun w i _ => ?_⟩
    show Function.invFun f (f w.1) i = w.1 i
    rw [Function.leftInverse_invFun f.injective w.1]

/-- **`QueryFree` is false of a prover within the deployed state bound that passes everywhere**: `S₀ = 8,169,621,180`
bits is below the store's `2^19 · 16,448 = 8,623,489,024`, so a prover that passes every world by computing within the
deadline, as P2's argument allows, is no query-free one. -/
theorem not_queryFree_deployed (state : World → Bits _root_.Pous.EndToEnd.S)
    (answer : Bits _root_.Pous.EndToEnd.S → Fin (2 ^ 19) → Fin (2 ^ 16448)) :
    ¬ QueryFree state answer fun _ _ => true := fun h => by
  have := queryFree_all_iff.1 ⟨state, answer, h⟩
  rw [stateBound_eq] at this
  norm_num at this

end Verity.Constructions.Pous
