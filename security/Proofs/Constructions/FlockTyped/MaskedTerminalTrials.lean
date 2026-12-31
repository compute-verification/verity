module

public import Proofs.Constructions.FlockTyped.MaskedTerminalLaw
import security.Proofs.Transfer.Finite

/-! The two repetitions on the same sessions and reruns as row recovery. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-- Sum conditional counts over an independent seed and charge each
repetition once. The two events need not be independent. -/
theorem hits_both_seeds {C T : Type} (cs : List C) (seeds : List T) (event : Bool → T → C → Prop)
    (den cost : ℕ) (each : ∀ i t, hits cs (event i t) * den ≤ cs.length * cost) :
    hits (Transfer.pairs cs seeds) (fun p => ∃ i, event i p.2 p.1) * den ≤
      (Transfer.pairs cs seeds).length * (2 * cost) := by
  rw [Transfer.pairs_length, Transfer.pairs, hits.columns, Nat.mul_comm _ den, ← Common.sum_mul]
  refine (sum_le seeds (g := fun _ => cs.length * (2 * cost)) ?_).trans_eq ?_
  · intro t _
    rw [Nat.mul_comm]
    refine (Nat.mul_le_mul_right _ (hits.split cs (b := event false t) (c := event true t) ?_)).trans ?_
    · rintro c ⟨i, h⟩
      cases i
      · exact .inl h
      · exact .inr h
    · rw [Nat.add_mul, two_mul, Nat.mul_add]
      exact Nat.add_le_add (each false t) (each true t)
  · rw [sum_const, Nat.mul_left_comm, Nat.mul_assoc]

variable {F Digest : Type} [Field F] [Extension F] [CharP F 2] [DecidableEq F]
  [DecidableEq Digest]
  (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (ω : ℕ → F) (padding : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (low : F → ℕ) (rad : ℕ → ℕ)

variable (σ : Strategy) (elements : List F) (nodup : elements.Nodup)

include nodup in
/-- On the same trials as `masked_with_root`, both repetitions together
pay twice the final query bound, for any number of root reruns. -/
theorem masked_terminal_trials {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
    (defaultReply : MaskedSessionResponse Digest F (constraints s))
    (valid : (maskedSessionPhase coin bits digest width (constraints s)).Shaped defaultReply)
    (large : 22 ≤ (constraints s).m) (small : (constraints s).m ≤ 35)
    (flat : ∀ t ≤ (levelOf (constraints s).m (lastIndex (constraints s).m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (n : ℕ)
    (later : Bool × Fin (levelsAt (constraints s).m - 1) →
      MaskedSessionCoins F (constraints s) → List (Entry Digest))
    (fixed : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let R := lastIndex S.m
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let trials := Transfer.pairs cs (seqs cs n)
    let root := fun seed : List (MaskedSessionCoins F S) =>
      seed.flatMap fun c => maskedEntries low c (run c)
    hits trials (fun t => ∃ second m, run t.1 = some m ∧
      SessionTerminalError lagrange skip pinned packing ω padding node leaf saltBits low rad second
        t.1 m (maskedPools (root t.2) later t.1 second)) *
      elements.length ^ (slotCount S R + alphaCount S R + 1) ≤
      trials.length * (2 * queriesBound S rad elements.length 1 R) := by
  intro S cs R run trials root
  exact hits_both_seeds cs (seqs cs n) (fun second seed c => ∃ m, run c = some m ∧
    SessionTerminalError lagrange skip pinned packing ω padding node leaf saltBits low rad second
      c m (maskedPools (root seed) later c second)) _ _ fun second seed =>
    masked_terminal_bound coin bits digest width lagrange skip pinned packing ω padding node leaf
      saltBits low rad σ elements nodup D commit constraints s defaultReply valid large small flat
      second (root seed) later fixed

end Constructions.FlockTyped
