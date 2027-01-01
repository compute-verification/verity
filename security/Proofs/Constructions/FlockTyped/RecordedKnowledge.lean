module

public import Proofs.Constructions.FlockTyped.RecordedTrials
public import Proofs.Constructions.FlockTyped.SessionSupport
public import Proofs.Constructions.FlockTyped.MaskedCausal
public import Proofs.Constructions.FlockTyped.BitChannel
import security.Proofs.Transfer.Finite

/-! Masked knowledge soundness for a fixed circuit statement, from parsed replies to arbitrary bit peers. -/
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
  ∀ (u v n : ℕ), 0 < u → 0 < v → 0 < n → ∀ budget : (Cap) → ℕ, (∀ i, 0 < budget i) →
    let error := (caps.map fun i => ((2 ^ (level i).d : ℕ) : ℝ) / (Real.exp 1 * budget i) +
      rate i σ (budget i)).sum
    (hits (Transfer.pairs cs (seqs cs n)) event : ℝ) ≤
      recordedError C s least second σ d u v n error

/-- Only the message shape is used when completing an interrupted transcript
for the counting argument. Even the zero trace gives that shape. -/
noncomputable def shapedReply (c : Draw) (fit : c.Fit) :
    {d : MaskedSessionResponse (ByteDigest 64) F128 (shape) //
      (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d} := by
  let trace : Opening D (Blind := Bits blindBits) := (fun _ => false, fun _ _ => false)
  let tape : MaskedTape F128 (shape) :=
    ⟨[], fun _ => false, ⟨fun _ _ => 0, fun _ _ => 0⟩,
      fun _ => ⟨fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => [], []⟩⟩
  refine ⟨(maskedResponse D commit setup (encode C · least) (maskSlot C) lagrange skip pinned
    packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s trace tape c).1, ?_⟩
  apply (maskedSessionPhase_shaped ..).mpr
  exact maskedResponse_shaped lagrange skip pinned packing omega Flock.Zk.PAD_C
    sizedNode sizedLeaf sizedTau 1536 innerPoint low D commit setup (encode C · least) (maskSlot C)
    s trace tape c fit

local notation "Response" => MaskedSessionResponse (ByteDigest 64) F128 (shape)
local notation "responseAt" => maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s

/-- One message prover must work across all supported challenges. Parsing
must recover the same response on failed runs too, since a rerun may fail.
Only the forward implication is required for the verdict. -/
theorem masked_knowledge_of_execution {P T : Type} (strategy : P → Strategy)
    (execute : P → Draw → T) (passes : T → Prop) (read : T → Draw × Option Response)
    (replay : ∀ p c, c.Fit → read (execute p c) = (c,responseAt (strategy p) c))
    (valid : ∀ p c, c.Fit → passes (execute p c) →
      (responseAt (strategy p) c).any (fun r =>
        maskedFlock D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
          sizedNode sizedLeaf sizedTau 1536 innerPoint low s r c) = true)
    (second : Bool) (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) :
    let cs := everyMaskedSession coinList (shape)
    let entries := fun (i : (Cap)) σ c => laterEntries low i.1 c (responseAt σ c)
    ∃ d : Response, (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d ∧
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := P)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (fun p c _ => execute p c) (fun _ => passes) UsesSeed
        (fun p => recordedWithin C s least second d rate (strategy p)) := by
  intro cs entries
  have many : coinList ≠ [] := List.length_pos_iff.mp (by rw [coinList_length]; positivity)
  obtain ⟨c,hc⟩ := List.exists_mem_of_ne_nil _ (masked_session_ne_nil many (shape))
  obtain ⟨d,shaped⟩ := shapedReply C s least c (fit_maskedSession hc)
  refine ⟨d,shaped,?_⟩
  obtain ⟨rate, rates, bound⟩ := masked_later_bound sizedNode sizedLeaf 1536
    numberCodec 128 digestCodec 512 D commit setup s d shaped low coinList (masked_session_ne_nil many _)
  let rep := if second then 1 else 0
  let extract := maskedExtractor sizedNode sizedLeaf 1536 Flock.Zk.PAD_C rep (decode C s least)
  have uses : UsesSeed (fun _ => extract) :=
    maskedExtractor_usesSeed sizedNode sizedLeaf 1536 Flock.Zk.PAD_C rep (decode C s least)
  refine ⟨rate, rates, (fun _ seed => (extract seed).comap read), ?_, ?_⟩
  · intro x seed f g agree
    rw [Extractor.extract_comap,Extractor.extract_comap]
    exact uses x seed _ _ fun c hc => congrArg read (agree c hc)
  intro p x
  unfold Verity.Security.Sound recordedWithin
  intro u v n hu hv pos budget positive error
  obtain ⟨later, stable, few⟩ := bound (strategy p) budget positive
  refine le_trans ?_ (recorded_trials C s least second (strategy p) d shaped large small later stable
    u v hu hv n pos error few)
  apply Nat.cast_le.mpr
  refine hits.mono_mem _ ?_
  rintro ⟨c,seed⟩ mem ⟨ok,failed⟩
  obtain ⟨hc,hs⟩ := Transfer.pairs_mem.mp mem
  obtain ⟨m, reply, ok⟩ := (Option.any_eq_true _ _).mp (valid p c (fit_maskedSession hc) ok)
  refine ⟨m,reply,ok,?_⟩
  change ¬ ∃ a, ((extract seed).comap read).extract (execute p) =
    some a ∧ Relation D RowOp.eval commit s.toCircuitStatement a at failed
  rw [Extractor.extract_comap,uses x seed _ (fun c => (c,responseAt (strategy p) c))
    (fun c h => replay p c (fit_maskedSession (((mem_seqs cs).mp hs).2 c h)))] at failed
  exact failed

/-- The collision experiments and extractor are fixed before the prover.
The efficiency predicate restricts oracle access only. -/
theorem recorded_knowledge_sound (second : Bool)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) :
    let cs := everyMaskedSession coinList (shape)
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s
    let entries := fun (i : (Cap)) σ c => laterEntries low i.1 c (run σ c)
    ∃ d : MaskedSessionResponse (ByteDigest 64) F128 (shape),
      (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d ∧
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := Strategy)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (fun σ c _ => maskedRecorded C s least σ c)
        (fun _ t => maskedPasses C s least t.2) UsesSeed (recordedWithin C s least second d rate) := by
  exact masked_knowledge_of_execution C s least id (maskedRecorded C s least)
    (fun t => maskedPasses C s least t.2)
    (fun t => (t.1, (t.2.mapM id).bind fun ms =>
      (readMaskedSession numberCodec 128 digestCodec 512 shape).all
        (split (maskedSessionTurns shape 128) ms).1))
    (fun _ _ _ => rfl)
    (fun σ c fit => (masked_recorded_iff C s least σ c fit).mp) second large small

local notation "phase" => maskedSessionPhase numberCodec 128 digestCodec 512 (shape)

def projectedMaskedReplies {A : Type} (S : Constraints) (limit : Nat) (p : Endpoint Party Bool A)
    (c : MaskedSessionCoins F128 S) :=
  (Endpoint.runAgainst verifier prover (projectedMaskedSession S limit c) p).bind Prod.fst

theorem maskedBitStrategy_response {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : Draw) (fit : c.Fit) :
    (projectedMaskedReplies (shape) limit p c).bind
      (readMaskedSession numberCodec 128 digestCodec 512 (shape)).all =
      responseAt ((phase).bitStrategy limit p) c := by
  rw [projectedMaskedReplies,← masked_session_endpoint _ _ c fit,Phase.Checks.endpoint_eq]
  exact ((phase).bitStrategy_exchange limit p c (.inr (twicePhase_last ..))
    (maskedSessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back False nofun _)
    ((maskedSessionPhase_fits ..).mpr fit)).symm

/-- The actual verifier checks exactly the frames available to extraction. -/
theorem projectedMaskedVerifier_record {A : Type} (limit : Nat) (p : Endpoint Party Bool A) (c : Draw) :
    (Endpoint.runAgainst verifier prover (projectedMaskedVerifier setup s limit c) p).any Prod.fst =
    (projectedMaskedReplies (shape) limit p c).any
      (verifyMaskedMessages setup s (maskedChallengeTape (shape) c)) := by
  rw [projectedMaskedVerifier,Endpoint.runAgainst_bind,projectedMaskedReplies]
  cases Endpoint.runAgainst verifier prover (projectedMaskedSession (shape) limit c) p <;> rfl

theorem projectedMaskedVerifier_replay {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : Draw) (fit : c.Fit) :
    (Endpoint.runAgainst verifier prover (projectedMaskedVerifier setup s limit c) p).any Prod.fst =
    (responseAt ((phase).bitStrategy limit p) c).any fun r =>
      maskedFlock D commit setup lagrange skip pinned packing omega Flock.Zk.PAD_C
        sizedNode sizedLeaf sizedTau 1536 innerPoint low s r c := by
  rw [projectedMaskedVerifier_eq setup s limit c fit, Endpoint.runAgainst_bind,
    ← maskedBitStrategy_response C s least limit p c fit,
    projectedMaskedReplies, ← masked_session_endpoint _ _ c fit, Phase.Checks.endpoint_eq]
  cases Endpoint.runAgainst verifier prover
    (Phase.requestBits (phase).turns ((phase).frames limit) ((phase).draws c)) p <;> rfl

/-- The prover can deliver any bits and interrupt at any point. The
extractor receives only the verifier's challenges and completed replies.
The limit is fixed across the main execution and all reruns. -/
theorem projectedMasked_knowledge_sound {A : Type} (limit : Nat) (second : Bool)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) :
    let cs := everyMaskedSession coinList (shape)
    let entries := fun (i : (Cap)) σ c => laterEntries low i.1 c (responseAt σ c)
    ∃ d : Response, (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).Shaped d ∧
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := Endpoint Party Bool A)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (fun p c _ => (c,projectedMaskedReplies (shape) limit p c))
        (fun _ t => t.2.any (verifyMaskedMessages setup s (maskedChallengeTape (shape) t.1)) = true)
        UsesSeed (fun p => recordedWithin C s least second d rate ((phase).bitStrategy limit p)) := by
  refine masked_knowledge_of_execution C s least ((phase).bitStrategy limit)
    (fun p c => (c,projectedMaskedReplies (shape) limit p c))
    (fun t => t.2.any (verifyMaskedMessages setup s (maskedChallengeTape (shape) t.1)) = true)
    (fun t => (t.1, t.2.bind (readMaskedSession numberCodec 128 digestCodec 512 (shape)).all))
    ?_ ?_ second large small
  · intro p c fit
    exact congrArg (Prod.mk c) (maskedBitStrategy_response C s least limit p c fit)
  · intro p c fit ok
    have h := projectedMaskedVerifier_replay C s least limit p c fit
    rw [projectedMaskedVerifier_record] at h
    exact h.symm.trans ok

end Constructions.FlockTyped.Deployed
