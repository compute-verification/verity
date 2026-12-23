import Proofs.Constructions.Core
import Proofs.Constructions.Pous.Sound
import Properties.Pous.EndToEnd
import security.Proofs.Accounting.Space

/-!
# PoUS and Core: the gap to `Verity.Storage.fresh`

The only file that reads Core. Core's `Storage.fresh` counts information: over a list of worlds (stores), if a prover's
pre-challenge view `seen` takes at most `N` values (`limit`) and predicts every passing address's word (`sound`), few
(world, address) pairs pass. The deployed guarantee is computational: at a fixed payload and salt the SHA-512 keys
fix one store, so Core's list has one world and its bound is empty; and the deployed prover may compute within the
deadline, so its answer is not a function of its state alone. Two named idealisations close both gaps, and under them
Core's theorem applies to PoUS's store as it stands (`fresh`):

* `IdealKeys`: the worlds are the codes `p2ring` writes for the payload as the primitive (labeling and keys) ranges
  over the whole ring model, in place of `φ = id` and SHA-512 keys;
* `QueryFree`: a passing answer is a function of the prover's `S`-bit state, which depends on the store alone, and the
  address: no query to the primitive and no outside help within the deadline.

`QueryFree` is where P2's content is lost. The deployed bound allows `(16,446, 2^20, 2^64)` multiplication rounds, key
queries and ring operations per answer; read as help, `2^64` answers of 16,448 bits exceed the store, so Core's `limit`
holds only at an `N` that makes its bound empty. P2's hardness is sequential depth, which an information count does
not see. `Rounds.pous` is not related here: the deployed verifier reads the memory challenger's signed record after the
session, and the challenger that runs the rounds is served Python, so there is no Lean function on the runtime's side
to relate yet.
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous.Core

open _root_.Pous _root_.Pous.EndToEnd

/-- Core's world for PoUS: the store, one word below `2^16448` per block, and no second target. -/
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

/-- **Core's bound at PoUS's store, under the two idealisations.** Over the ideal family, the (world, address) pairs
that pass number at most `(2^19 − (e+1)) · #worlds + (e+1) · 2^S · (2^19 · 2^16448 + 1)^e`, for every `e`: `limit` holds
at `N = 2^S` because the state has `S` bits, `target` because the world has no second target. -/
theorem fresh {W : Bits sch.n} {worlds : List World} {S : ℕ} {state : World → Bits S}
    {answer : Bits S → Fin (2 ^ 19) → Fin (2 ^ 16448)} {pass : World → Fin (2 ^ 19) → Bool} (e : ℕ)
    (keys : IdealKeys W worlds) (free : QueryFree state answer pass) :
    (worlds.flatMap fun w => (List.finRange (2 ^ 19)).map (Prod.mk w)).countP (fun t => pass t.1 t.2) ≤
      (2 ^ 19 - (e + 1)) * worlds.length + (e + 1) * (2 ^ S * (2 ^ 19 * 2 ^ 16448 + 1) ^ e) :=
  Verity.Storage.fresh worlds keys.1 state answer pass e free
    ⟨(Finset.univ : Finset (Bits S)).toList, by simp, fun _ _ => by simp⟩ (fun _ _ _ _ _ _ => rfl)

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

/-! ## The check in Core's period -/

open PousVerifier Verity.Constructions.Core

/-- **An accepted run of Core's period holds a session the deployed check accepts** (`Core.AcceptedRun.report`): the
declaration states the auditor's parameters and setup's public outputs, the challenger's report is setup's data and the signed
session, and of those `sound` holds on every memory challenger. The session's own rounds came before the report. -/
theorem sound_of_run {I : Rounds.Inputs} {X : Type} {p v challenger : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I challenger X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option (RunProtocol.Params × SetupProtocol.Public)}
    {read : Rounds.Message → Option RunProtocol.Evidence} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network challenger v input observe select
      (fun s r => (read r).any fun e => accepted (verify s.1 s.2 e)) ∈ accounting) :
    ∃ m d s i r e, run.Declared m d ∧ select d = some s ∧ run.SentBy challenger m i r ∧ read r = some e ∧
      ∀ dev : MemoryAttester.Properties.Challengers,
        Relation s.1.point s.1.trusted.toList e.setup.commitment e.setup.store s.2 e.session s.1.sessionId dev ∨
          Break s.1.point s.1.trusted.toList s.2 e.digests e.session dev e.setup.store := by
  obtain ⟨m, d, s, i, r, e, hd, hs, hr, he, ok⟩ := run.report mem
  obtain ⟨_, _, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, s, i, r, e, hd, hs, hr, he, relation_or_break ok⟩

end Verity.Constructions.Pous.Core
