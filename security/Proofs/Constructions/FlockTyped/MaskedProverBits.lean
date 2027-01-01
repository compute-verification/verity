module

public import Proofs.Constructions.FlockTyped.LastReply
public import Proofs.Constructions.FlockTyped.RecordedKnowledge
public import Proofs.Constructions.FlockTyped.ReadOn
import security.Proofs.Transfer.Finite

/-! Masked verification and extraction from the receiver's incoming bits. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Endpoint
open _root_.Flock (F128)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "Draw" => MaskedSessionCoins F128 (shape)
local notation "Cap" => Bool × Fin (levelsAt (Constraints.m (shape)) - 1)
local notation "phase" => maskedSessionPhase numberCodec 128 digestCodec 512 (shape)

/-- Replay the verifier on the delivered prover bits. An incomplete
frame, trailing input or failed check rejects. -/
def checkMaskedProverBits (limit : Nat) (c : Draw) (xs : Message) : Bool :=
  (fromInputs prover (projectedMaskedSession (shape) limit c) xs).join.any
    (verifyMaskedMessages setup s (maskedChallengeTape (shape) c))

/-- A rerun can refuse any bit. Even then, the incoming stream recovers
exactly the same optional list of replies as the live session. -/
theorem readMaskedProverBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : Draw) (fit : c.Fit) :
    (fromInputs prover (projectedMaskedSession (shape) limit c)
      (incoming verifier prover (projectedMaskedVerifier setup s limit c) p)).join =
        projectedMaskedReplies (shape) limit p c :=
  LastInput.read verifier_ne_prover (maskedSession_lastInput (shape) limit c fit)
    (fun ms => ms.any (verifyMaskedMessages setup s (maskedChallengeTape (shape) c))) p

theorem checkMaskedProverBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : Draw) (fit : c.Fit) :
    checkMaskedProverBits C s least limit c
      (incoming verifier prover (projectedMaskedVerifier setup s limit c) p) =
        (runAgainst verifier prover (projectedMaskedVerifier setup s limit c) p).any Prod.fst := by
  rw [checkMaskedProverBits,readMaskedProverBits_eq _ _ _ _ _ c fit,projectedMaskedVerifier_record]

/-- No delivery policy can produce a positive verdict that replay misses.
Conversely, there is a schedule realizing every positive verdict. -/
theorem projectedMaskedVerifier_schedule {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : Draw) (fit : c.Fit) :
    checkMaskedProverBits C s least limit c
      (incoming verifier prover (projectedMaskedVerifier setup s limit c) p) = true ↔
      ∃ (ss : List Party) (guard : Delivery Party Bool → Bool),
        (executePrefix (peers verifier_ne_prover.symm p (projectedMaskedVerifier setup s limit c))
          ss guard).2 verifier = .done true := by
  rw [checkMaskedProverBits_eq _ _ _ _ _ c fit]
  exact verifier_schedule _ _

theorem recordedWithin.onSupport (second : Bool) (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (rate : (Cap) → Strategy → ℕ → ℝ) (σ : Strategy) (x : Unit)
    (bad bad' : (Draw) × List (Draw) → Prop) :
    let cs := everyMaskedSession coinList (shape)
    (∀ r : (Draw) × List (Draw), r.1 ∈ cs → (∀ c ∈ r.2, c ∈ cs) → (bad r ↔ bad' r)) →
    recordedWithin C s least second d rate σ x bad → recordedWithin C s least second d rate σ x bad' := by
  intro cs events prior u v n hu hv hn budget pos error
  refine le_trans ?_ (prior u v n hu hv hn budget pos)
  apply Nat.cast_le.mpr
  refine hits.mono_mem _ ?_
  rintro ⟨c,seed⟩ mem h
  obtain ⟨hc,hs⟩ := Transfer.pairs_mem.mp mem
  exact (events (c,seed) hc ((mem_seqs cs).mp hs).2).mpr h

/-- On every rerun the extractor gets the challenge vector and exactly
the prover bits received. It needs no sender labels, frame lengths or
completion flag. The original row and pad terms are unchanged. -/
theorem maskedProverBits_knowledge_sound {A : Type} (limit : Nat) (second : Bool)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) :
    let cs := everyMaskedSession coinList (shape)
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s
    let entries := fun (i : (Cap)) σ c => laterEntries low i.1 c (run σ c)
    ∃ d : MaskedSessionResponse (ByteDigest 64) F128 (shape), (phase).Shaped d ∧
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := Endpoint Party Bool A)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (fun p c _ => (c,incoming verifier prover (projectedMaskedVerifier setup s limit c) p))
        (fun _ t => checkMaskedProverBits C s least limit t.1 t.2 = true)
        UsesSeed (fun p => recordedWithin C s least second d rate ((phase).bitStrategy limit p)) := by
  intro cs run entries
  obtain ⟨d,shaped,rate,rates,sound⟩ :=
    projectedMasked_knowledge_sound (A := A) C s least limit second large small
  refine ⟨d,shaped,rate,rates,?_⟩
  let read := fun t : (Draw) × Message =>
    (t.1,(fromInputs prover (projectedMaskedSession (shape) limit t.1) t.2).join)
  refine Network.readOn (fun c => c ∈ cs) read ?_ ?_ sound
  · intro p c x hc
    exact congrArg (c,·) (readMaskedProverBits_eq C s least limit p c (fit_maskedSession hc))
  · intro p
    exact recordedWithin.onSupport C s least second d rate ((phase).bitStrategy limit p)

end Constructions.FlockTyped.Deployed
