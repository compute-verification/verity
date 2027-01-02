module
public import Proofs.Constructions.FlockTyped.MaskedCap
public import Proofs.Constructions.FlockTyped.RequestLayout
public import Proofs.Constructions.FlockTyped.MaskedCoins

public import Proofs.Constructions.FlockTyped.RecordedTrials
public import Proofs.Constructions.FlockTyped.SessionSupport
public import Proofs.Constructions.FlockTyped.MaskedCausal
public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.WireMaskedReplay
import security.Proofs.Transfer.Finite

/-! Masked knowledge soundness for a fixed circuit statement, from parsed replies to arbitrary bit peers. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

/-- The extractor uses only the root reruns in the seed. The proof can choose
different numbers of comparison runs after every later cap. -/
def recordedWithin {S : Constraints} (second : Bool)
    (play : MaskedSessionCoins F128 S → Option (MaskedSessionResponse (ByteDigest 64) F128 S))
    (rate : Bool × Fin (levelsAt S.m - 1) → ℕ → ℝ) (_ : Unit)
    (event : (MaskedSessionCoins F128 S) × List (MaskedSessionCoins F128 S) → Prop) : Prop :=
  let cs := everyMaskedSession coinList S
  let caps := Transfer.pairs [false, true] (List.finRange (levelsAt S.m - 1))
  let level := fun i : (Bool × Fin (levelsAt S.m - 1)) => (hiddenSchedule S.m).getD (i.2.val + 1) noLevel
  ∀ (u v n : ℕ), 0 < u → 0 < v → 0 < n → ∀ budget : (Bool × Fin (levelsAt S.m - 1)) → ℕ, (∀ i, 0 < budget i) →
    let error := (caps.map fun i => ((2 ^ (level i).d : ℕ) : ℝ) / (Real.exp 1 * budget i) +
      rate i (budget i)).sum
    (hits (Transfer.pairs cs (seqs cs n)) event : ℝ) ≤
      recordedError second play u v n error

theorem recordedWithin.onSupport {S : Constraints} (second : Bool)
    (play : MaskedSessionCoins F128 S → Option (MaskedSessionResponse (ByteDigest 64) F128 S))
    (rate : Bool × Fin (levelsAt S.m - 1) → ℕ → ℝ) (x : Unit)
    (bad bad' : (MaskedSessionCoins F128 S) × List (MaskedSessionCoins F128 S) → Prop) :
    let cs := everyMaskedSession coinList S
    (∀ r : (MaskedSessionCoins F128 S) × List (MaskedSessionCoins F128 S), r.1 ∈ cs → (∀ c ∈ r.2, c ∈ cs) → (bad r ↔ bad' r)) →
    recordedWithin second play rate x bad → recordedWithin second play rate x bad' := by
  intro cs events prior u v n hu hv hn budget pos error
  refine le_trans ?_ (prior u v n hu hv hn budget pos)
  apply Nat.cast_le.mpr
  refine hits.mono_mem _ ?_
  rintro ⟨c,seed⟩ mem h
  obtain ⟨hc,hs⟩ := Transfer.pairs_mem.mp mem
  exact (events (c,seed) hc ((mem_seqs cs).mp hs).2).mpr h

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

local notation "Cap" => Bool × Fin (levelsAt (Constraints.m (constraints C s least)) - 1)
local notation "Draw" => MaskedSessionCoins F128 (constraints C s least)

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

/-- Both repetitions contribute rows. Only the pad used for list decoding
is selected by the public choice of repetition. -/
noncomputable def recoverMaskedOpening (second : Bool) :=
  recover (maskedWord (S := shape) sizedNode sizedLeaf 1536)
    (maskedTables (shape) Flock.Zk.PAD_C (if second then 1 else 0)) (decode C s least)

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
    let play := fun p c => (read (execute p c)).2
    let entries := fun (i : (Cap)) p c => laterEntries low i.1 c (play p c)
    ∃ rate : (Cap) → P → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := P)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (fun p c _ => execute p c) (fun _ => passes)
        (UsesDecoder fun _ => recoverMaskedOpening C s least second ∘ List.map read)
        (fun p => recordedWithin second (play p) (fun i => rate i p)) := by
  intro cs play entries
  have same (p : P) (c : Draw) (fit : c.Fit) : play p c = responseAt (strategy p) c :=
    congrArg Prod.snd (replay p c fit)
  have many : coinList ≠ [] := List.length_pos_iff.mp (by rw [coinList_length]; positivity)
  obtain ⟨c,hc⟩ := List.exists_mem_of_ne_nil _ (masked_session_ne_nil many (shape))
  obtain ⟨d,shaped⟩ := shapedReply C s least c (fit_maskedSession hc)
  have fixed (p : P) (b : Bool) (l : ℕ) (valid : l < levelsAt (shape).m - 1) :
      FixedCap b l (fun c => laterEntries low b c (play p c)) :=
    fixedCap_of_replies numberCodec 128 digestCodec 512 (strategy p) d shaped (play p)
      (fun c r fit parsed => masked_sent_reads numberCodec 128 digestCodec 512 D commit setup s
        (strategy p) c d r shaped ((same p c fit).symm.trans parsed)) low b l valid
  obtain ⟨rate, rates, bound⟩ := masked_later_bound sizedNode sizedLeaf 1536 play low fixed
    coinList (masked_session_ne_nil many _)
  let rep := if second then 1 else 0
  let extract := maskedExtractor sizedNode sizedLeaf 1536 Flock.Zk.PAD_C rep (decode C s least)
  have uses : UsesDecoder (fun _ : Unit => recoverMaskedOpening C s least second)
      (fun _ => extract) := fun _ _ => rfl
  refine ⟨rate, rates, (fun _ seed => (extract seed).comap read), ?_, ?_⟩
  · exact uses.comap read
  intro p x
  unfold Verity.Security.Sound recordedWithin
  intro u v n hu hv pos budget positive error
  obtain ⟨later, stable, few⟩ := bound p budget positive
  refine le_trans ?_ (recorded_trials C s least second (strategy p) d shaped (play p) (same p) large small later stable
    u v hu hv n pos error few)
  apply Nat.cast_le.mpr
  refine hits.mono_mem _ ?_
  rintro ⟨c,seed⟩ mem ⟨ok,failed⟩
  obtain ⟨hc,hs⟩ := Transfer.pairs_mem.mp mem
  obtain ⟨m, reply, ok⟩ := (Option.any_eq_true _ _).mp (valid p c (fit_maskedSession hc) ok)
  refine ⟨m,reply,ok,?_⟩
  change ¬ ∃ a, ((extract seed).comap read).extract (execute p) =
    some a ∧ Relation D RowOp.eval commit s.toCircuitStatement a at failed
  rw [Extractor.extract_comap,uses.queriesSeed.congr x seed _ (fun c => (c,responseAt (strategy p) c))
    (fun c h => replay p c (fit_maskedSession (((mem_seqs cs).mp hs).2 c h)))] at failed
  exact failed

local notation "phase" => maskedSessionPhase numberCodec 128 digestCodec 512 (shape)

theorem maskedBitStrategy_response {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : Draw) (fit : c.Fit) :
    (projectedMaskedReplies (shape) limit p c).bind
      (Replies.all (Format.maskedSession numberCodec 128 digestCodec 512 (shape)).parse) =
      responseAt (maskedBitStrategy (shape) limit p) c := by
  rw [projectedMaskedReplies,projectedMaskedSession,← Replies.maskedSession_eq]
  exact ((phase).bitStrategy_exchange ((maskedFraming (shape)).tests.map (Frame.receiveChecked prover limit))
    p c (Network.maskedRequest_layout numberCodec 128 number_length (shape) (zeroMaskedCoins_fit (shape)) fit)
    (maskedRequest_eq (shape) c fit) (.inr (twicePhase_last ..))
    (maskedSessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back _)
    ((maskedSessionPhase_fits ..).mpr fit)).symm

/-- Parse the frames delivered by the masked verifier. Any failed frame
or failed parse supplies no openings to a comparison run. -/
def projectedMaskedExchange {A : Type} (S : Constraints) (limit : Nat)
    (p : Endpoint Party Bool A) (c : MaskedSessionCoins F128 S) :=
  (projectedMaskedReplies S limit p c).bind
    (Replies.all (Format.maskedSession numberCodec 128 digestCodec 512 S).parse)

noncomputable def recoverMaskedFrames (second : Bool) :=
  recoverMaskedOpening C s least second ∘
    List.map (fun t : (Draw) × Option (List Message) =>
      (t.1,t.2.bind (Replies.all (Format.maskedSession numberCodec 128 digestCodec 512 (shape)).parse)))

/-- The prover can deliver any bits and interrupt at any point. The
extractor receives only the verifier's challenges and completed replies.
The limit is fixed across the main execution and all reruns. -/
theorem projectedMasked_knowledge_sound {A : Type} (limit : Nat) (second : Bool)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) :
    let cs := everyMaskedSession coinList (shape)
    let play := projectedMaskedExchange (A := A) (shape) limit
    let entries := fun (i : (Cap)) p c => laterEntries low i.1 c (play p c)
    ∃ rate : (Cap) → Endpoint Party Bool A → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := Endpoint Party Bool A)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (fun p c _ => (c,projectedMaskedReplies (shape) limit p c))
        (fun _ t => t.2.any (verifyMaskedMessages shape (maskedChallengeTape (shape) t.1)) = true)
        (UsesDecoder fun _ => recoverMaskedFrames C s least second)
        (fun p => recordedWithin second (play p) (fun i => rate i p)) := by
  refine masked_knowledge_of_execution C s least (maskedBitStrategy (shape) limit)
    (fun p c => (c,projectedMaskedReplies (shape) limit p c))
    (fun t => t.2.any (verifyMaskedMessages shape (maskedChallengeTape (shape) t.1)) = true)
    (fun t => (t.1, t.2.bind (Replies.all (Format.maskedSession numberCodec 128 digestCodec 512 (shape)).parse)))
    ?_ ?_ second large small
  · intro p c fit
    exact congrArg (Prod.mk c) (maskedBitStrategy_response C s least limit p c fit)
  · intro p c fit ok
    rw [← maskedBitStrategy_response C s least limit p c fit]
    exact (verifyMaskedMessages_replay setup s c fit (projectedMaskedReplies (shape) limit p c)).symm.trans ok

end Constructions.FlockTyped.Deployed
