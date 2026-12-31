module

public import Proofs.Constructions.FlockTyped.RecordedTrials
public import Proofs.Constructions.FlockTyped.SessionSupport
import security.Proofs.Transfer.Finite

/-! Masked knowledge soundness on the recorded messages of a fixed circuit statement. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

local notation "Cap" => Bool × Fin (levelsAt (Constraints.m (constraints C s least)) - 1)
local notation "Draw" => MaskedSessionCoins F128 (constraints C s least)

/-- The extractor uses only the root reruns in the seed. The proof can choose
different numbers of comparison runs after every later cap. -/
def recordedWithin (second : Bool) (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (rate : (Cap) → Strategy → ℕ → ℝ) (σ : Strategy) (_ : Unit)
    (event : (Draw) × List (Draw) → Prop) : Prop :=
  let S := shape
  let cs := everyMaskedSession coinList S
  let caps := Transfer.pairs [false, true] (List.finRange (levelsAt S.m - 1))
  let level := fun i : (Cap) => (hiddenSchedule S.m).getD (i.2.val + 1) noLevel
  ∀ (pool : LinkPoints F128 S → MaskedCoins F128 S → List (Draw))
    (seals : LinkPoints F128 S → MaskedCoins F128 S → RepetitionCoins F128 S →
      Wide F128 × Wide F128 → F128 → (Fin 10 → F128) → List (F128 × List Bool))
    (n : ℕ), 0 < n → ∀ budget : (Cap) → ℕ, (∀ i, 0 < budget i) →
    let error := (caps.map fun i => ((2 ^ (level i).d : ℕ) : ℝ) / (Real.exp 1 * budget i) +
      rate i σ (budget i)).sum
    (hits (Transfer.pairs cs (seqs cs n)) event : ℝ) ≤
      recordedError C s least second σ d pool seals n error

/-- The collision experiments and extractor are fixed before the prover.
The efficiency predicate restricts oracle access only. -/
theorem recorded_knowledge_sound (second : Bool)
    (d : MaskedSessionResponse (ByteDigest 64) F128 (shape))
    (shaped : (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) :
    let cs := everyMaskedSession coinList (shape)
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s
    let entries := fun (i : (Cap)) σ c => laterEntries low i.1 c (run σ c)
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := Strategy)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (fun σ c _ => maskedRecorded C s least σ c)
        (fun _ t => maskedPasses C s least t.2) UsesSeed (recordedWithin C s least second d rate) := by
  intro cs run entries
  have many : coinList ≠ [] := List.length_pos_iff.mp (by rw [coinList_length]; positivity)
  obtain ⟨rate, rates, bound⟩ := masked_later_bound sizedNode sizedLeaf 1536
    numberCodec 128 digestCodec 512 D commit setup s d shaped low coinList (masked_session_ne_nil many _)
  let rep := if second then 1 else 0
  refine ⟨rate, rates, (fun _ => recordedExtractor C s least rep), recordedExtractor_usesSeed C s least rep, ?_⟩
  intro σ x
  unfold Verity.Security.Sound recordedWithin
  intro S sessions caps level pool seals n pos budget positive error
  obtain ⟨later, stable, few⟩ := bound σ budget positive
  exact recorded_trials C s least second σ d shaped large small later stable pool seals n pos error few

end Constructions.FlockTyped.Deployed
