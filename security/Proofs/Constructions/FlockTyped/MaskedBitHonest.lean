module

public import Proofs.Constructions.FlockTyped.SessionPrivacy
public import Proofs.Constructions.FlockTyped.RecordedKnowledge
public import Proofs.Constructions.FlockTyped.BitCompleteness
public import Proofs.Constructions.FlockTyped.Live
import security.Proofs.Transfer.Finite

/-! Transfer honest masked sessions to the same bit endpoints used for privacy and extraction. -/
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
local notation "Draw" => MaskedSessionCoins F128 (shape)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 shape (maskSlot C s) 1536
local notation "phase" => maskedSessionPhase numberCodec 128 digestCodec 512 (shape)
local notation "peer" => maskedPeer numberCodec 128 digestCodec 512 D commit setup (encode C · least)
  (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
  1536 innerPoint low s
local notation "framesOf" => Format.write (Format.maskedSession numberCodec 128 digestCodec 512 (shape))

/-- When the public stopping rule permits every reply, the live receiver
obtains the complete compiled response. Only individual frames must fit. -/
theorem projectedMaskedReplies_honest (limit : Nat) (a : Witness) (t : Tape) (c : Draw)
    (fit : c.Fit) (go : ¬c.stops packing pinned (maskSlot C s) = true)
    (fits : ∀ m ∈ framesOf (compiledMaskedResponse C s least a t c), m.length ≤ limit) :
    projectedMaskedReplies (shape) limit (maskedBits C s least a t) c =
      some (framesOf (compiledMaskedResponse C s least a t c)) := by
  rw [← Messages.maskedSession_eq] at fits ⊢
  let ts := maskedSessionTurns (shape) 128
  let ds := maskedSessionDraws numberCodec 128 c
  let r := compiledMaskedResponse C s least a t c
  have shaped : (phase).Shaped r := by
    rw [maskedSessionPhase_shaped]
    unfold r
    rw [compiledMaskedResponse_eq]
    exact maskedResponse_shaped lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (encode C · least) (maskSlot C) s a (window t) c fit
  have full : Phase.replies ts (peer a t) ds = (phase).messages r := by
    have widths := maskedSessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back _ c fit
    have hd : ds.length = drawCount ts := by rw [← length_drawWidths, ← widths, List.length_map]
    have hm : ((phase).messages r).length = sendCount ts := (phase).length_messages r shaped
    have all := sentBefore_full pinned packing (maskSlot C s) 128 c go
    have log := masked_transcript numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      (maskSlot C) lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low s a (window t) c deployed_codecs fit
    change (Endpoint.connect prover verifier (peer a t) (Phase.request ts ds)).1 =
      Phase.transcript ts (((phase).messages (maskedResponse D commit setup (encode C · least) (maskSlot C)
        lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
        1536 innerPoint low s a (window t) c).1).take _) ds at log
    rw [← compiledMaskedResponse_eq,all] at log
    rw [Phase.replies,log,Phase.sent_transcript _ _ _ hd.ge,List.take_of_length_le hm.le,
      List.take_of_length_le hm.le]
  have back := maskedSessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    True (fun _ => reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) (shape)
  have ok := ((phase).readers_messages back r shaped).imp
    (S := fun g m => g m = some []) (fun _ _ h => by simpa using h [])
  rw [maskedBits_eq, projectedMaskedReplies, ← masked_session_endpoint _ _ c fit, Phase.Checks.endpoint_eq]
  have eq := (phase).bitReplies_encoded limit (peer a t) c (.inr (twicePhase_last ..))
    (maskedSessionPhase_stable ..)
    (maskedSessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back False nofun _)
    ((maskedSessionPhase_fits ..).mpr fit) (full.symm ▸ ok) (full.symm ▸ fits)
  exact eq.trans (congrArg some full)

theorem projectedMaskedVerifier_honest (limit : Nat) (a : Witness) (t : Tape) (c : Draw)
    (fit : c.Fit)
    (fits : ∀ m ∈ framesOf (compiledMaskedResponse C s least a t c), m.length ≤ limit)
    (ok : verdictRun (maskedSessionTurns (shape) 128) (verifyMaskedMessages setup s)
      (maskedHonestProver numberCodec 128 digestCodec 512 D commit setup (encode C · least)
        (maskSlot C) lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
        1536 innerPoint low s a (window t)) (maskedSessionDraws numberCodec 128 c) = some [true]) :
    (Endpoint.runAgainst verifier prover (projectedMaskedVerifier setup s limit c)
      (maskedBits C s least a t)).any Prod.fst = true := by
  rw [masked_messages_decision] at ok
  have passed := (masked_run_law numberCodec 128 digestCodec 512 D commit setup lagrange skip pinned packing
    omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s
    (maskedHonestProver numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      (maskSlot C) lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low s a (window t)) c deployed_codecs fit).mp ok
  rw [masked_honest_law numberCodec 128 digestCodec 512 D commit setup (encode C · least) (maskSlot C)
    lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low
    s a (window t) c deployed_codecs fit] at passed
  split at passed
  · exact False.elim (Bool.false_ne_true passed)
  next go =>
    have shaped := maskedResponse_shaped lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (encode C · least) (maskSlot C) s a (window t) c fit
    rw [projectedMaskedVerifier_replay C s least _ _ c fit, ← maskedBitStrategy_response C s least _ _ c fit,
      projectedMaskedReplies_honest C s least _ _ _ c fit go fits, Option.bind_some,
      ← Messages.maskedSession_eq,compiledMaskedResponse_eq,
      readMaskedSession_back numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
        deployed_codecs.longDigest deployed_codecs.backDigest _ _ shaped.1 shaped.2]
    exact passed

private theorem bound_frames {α β ρ γ : Type} [Fintype β] [Fintype ρ]
    (table : α → β) (ys : List γ) (frames : α → ρ → γ → List Message)
    (same : ∀ x x', table x = table x' → ∀ r y, frames x r y = frames x' r y) :
    ∃ n, ∀ x r, ∀ y ∈ ys, ∀ m ∈ frames x r y, m.length ≤ n := by
  obtain ⟨n, bound⟩ := Finite.exists_le fun z : Set.range table × ρ × Fin ys.length =>
    (frames z.1.property.choose z.2.1 (ys.get z.2.2)).toFinset.sup List.length
  refine ⟨n, ?_⟩
  intro x r y hy m hm
  obtain ⟨i,rfl⟩ := List.mem_iff_get.mp hy
  let w : Set.range table := ⟨table x,x,rfl⟩
  refine le_trans ?_ (bound (w,r,i))
  apply Finset.le_sup (b := m)
  rw [List.mem_toFinset]
  change m ∈ frames w.property.choose r (ys.get i)
  rw [same _ x w.property.choose_spec]
  exact hm

/-- One public limit works for all openings and all masking windows.
An opening itself need not be a finite type. The prover uses it only
through the finite Boolean table. This existence proof gives no efficient
way to choose the limit. -/
theorem exists_masked_limit :
    ∃ limit, ∀ (a : Witness) (t : Tape), ∀ c ∈ everyMaskedSession everyNumber (shape),
      ∀ m ∈ framesOf (compiledMaskedResponse C s least a t c), m.length ≤ limit := by
  refine bound_frames (encode C s least) (everyMaskedSession everyNumber (shape))
    (fun a t c => framesOf (compiledMaskedResponse C s least a t c)) ?_
  intro a b eq t c
  unfold compiledMaskedResponse
  rw [eq]

/-- The same draws and the same error count as the message verifier.
The budget may be any public bound covering individual honest replies. -/
theorem projectedMasked_complete (limit : Nat) (large : 25 ≤ least) (small : least ≤ 35)
    (blocks : blockLog C s + 4 ≤ least) (tapes : List Tape)
    (fits : ∀ a : Witness, Relation D RowOp.eval commit s.toCircuitStatement a →
      ∀ t ∈ tapes, ∀ c ∈ everyMaskedSession everyNumber (shape),
      ∀ m ∈ framesOf (compiledMaskedResponse C s least a t c), m.length ≤ limit) :
    let draws := Transfer.pairs tapes (everyMaskedSession everyNumber (shape))
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a t => maskedBits C s least a t) (projectedMaskedVerifier setup s limit)
      (fun p v _ => Endpoint.runAgainst verifier prover v p)
      (fun _ result => result.any Prod.fst = true)
      (fun _ _ E => hits draws E ≤ draws.length / 2 ^ 122 + 4 * (shape).m * draws.length / 2 ^ 128) := by
  intro draws x a rel
  have base := masked_complete C s least large small blocks (tapes.map window) (by
    intro t ht
    obtain ⟨u,_,rfl⟩ := List.mem_map.mp ht
    exact window_holds u)
  specialize base x a rel
  rw [maskedUniformDraws,← pairs_map,hits_map,List.length_map] at base
  refine Nat.le_trans (hits.mono_mem draws ?_) base
  rintro ⟨t,c⟩ mem failed ok
  obtain ⟨ht,hc⟩ := Transfer.pairs_mem.mp mem
  exact failed (projectedMaskedVerifier_honest C s least limit a t c (fit_maskedSession hc)
    (fits a rel t ht c hc) ok)

end Constructions.FlockTyped.Deployed
