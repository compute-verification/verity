module

public import Proofs.Constructions.FlockTyped.SessionPrivacy
public import Proofs.Constructions.FlockTyped.MaskedTapeVerifier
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
local notation "framesOf" => Format.write (Format.maskedSession numberCodec 128 digestCodec 512 (shape))

open Endpoint

private theorem masked_frames (a : Witness) (t : Tape) (c : Draw) (fit : c.Fit) :
    let ms := framesOf (compiledMaskedResponse C s least a t c)
    Frame.consume (maskedFraming (shape)).tests ms = some [] ∧
      ms.length = sendCount (maskedSessionTurns (shape) 128) := by
  rw [← Messages.maskedSession_eq]
  let r := compiledMaskedResponse C s least a t c
  have shaped : (phase).Shaped r := by
    rw [maskedSessionPhase_shaped]
    unfold r
    rw [compiledMaskedResponse_eq]
    exact maskedResponse_shaped lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (encode C · least) (maskSlot C) s a (window t) c fit
  have back := maskedSessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    True (fun _ => reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) (shape)
  refine ⟨?_,(phase).length_messages r shaped⟩
  apply (maskedFraming (shape)).correct.consumed (x := r)
  rw [← Replies.maskedSession_eq]
  exact ((phase).replied back r shaped).all

private theorem maskedProgramReply_honest (a : Witness) (t : Tape) (c : Draw)
    (fit : c.Fit) (go : ¬c.stops packing pinned (maskSlot C s) = true)
    (len : (framesOf (compiledMaskedResponse C s least a t c)).length =
      sendCount (maskedSessionTurns (shape) 128)) :
    let ms := framesOf (compiledMaskedResponse C s least a t c)
    ∀ rs : List Message, rs.length < ms.length →
      maskedProgramReply C s least a t rs.length
        (((Network.maskedRequest numberCodec 128 (shape) c).repliesTo rs).flatMap Prod.snd) =
        ms[rs.length]? := by
  intro ms rs lt
  have release : releaseReply (shape) pinned packing (maskSlot C s) c rs.length = true := by
    rw [← releaseReply_eq,sentBefore_full pinned packing (maskSlot C s) 128 c go,← len]
    exact lt
  refine (maskedProgramReply_request C s least a t ⟨c,fit⟩ rs).trans ?_
  simp only [maskedReplyAt,release,ite_true,ms]

/-- When the public stopping rule permits every reply, the live receiver
obtains the complete compiled response. Only individual frames must fit. -/
theorem projectedMaskedReplies_honest (limit : Nat) (a : Witness) (t : Tape) (c : Draw)
    (fit : c.Fit) (go : ¬c.stops packing pinned (maskSlot C s) = true)
    (fits : ∀ m ∈ framesOf (compiledMaskedResponse C s least a t c), m.length ≤ limit) :
    projectedMaskedReplies (shape) limit (maskedBits C s least a t) c =
      some (framesOf (compiledMaskedResponse C s least a t c)) := by
  obtain ⟨ok,len⟩ := masked_frames C s least a t c fit
  let z := zeroMaskedCoins (E := F128) (shape)
  let req := Network.maskedRequest numberCodec 128 (shape)
  rw [maskedBits,projectedMaskedReplies,projectedMaskedSession]
  refine Frame.bitReplies_honest verifier_ne_prover limit (session_delimits (shape)).2
    (req c) (req z) _ _ (maskedRequest_eq (shape) c fit)
    (Network.maskedRequest_layout numberCodec 128 number_length (shape) (zeroMaskedCoins_fit _) fit)
    (Phase.request_total _ _ _
      ((phase).length_draws c ((maskedSessionPhase_fits ..).mpr fit)) len) ok fits ?_
  exact maskedProgramReply_honest C s least a t c fit go len

private theorem last_opening (S : Constraints) (r : MaskedSessionResponse (ByteDigest 64) F128 S) :
    ∃ xs m, (Format.maskedSession numberCodec 128 digestCodec 512 S).write r = xs ++ [m] ∧
      m ≠ [] := by
  let opening := Format.maskedReply numberCodec 128 digestCodec 512
  let rep := Format.maskedRepetition numberCodec 128 digestCodec 512 S
  let cap := Format.fixedList digestCodec 512
  refine ⟨[cap.write r.root] ++ rep.write r.first ++ rep.write r.second ++ [opening.write r.openings.1],
    opening.write r.openings.2,?_,?_⟩
  · simp only [Format.maskedSession,Format.twice,Format.map,Format.pair,Format.frame,
      List.append_assoc,List.cons_append,Function.comp_apply,opening,rep,cap]
  · simp [opening,Format.maskedReply_eq,Format.maskedOpenings,Format.queries_eq,
      Format.map,Format.pair,Format.list]

/-- A stop before the final opening leaves strictly fewer incoming bits
than the full response. The last list has a delimiter even when empty. -/
private theorem masked_short (limit : Nat) (a : Witness) (t : Tape) (c : Draw) (fit : c.Fit)
    (stop : c.stops packing pinned (maskSlot C s) = true) :
    let xs := incoming verifier prover (projectedMaskedSession (shape) limit c) (maskedBits C s least a t)
    let ys := (framesOf (compiledMaskedResponse C s least a t c)).flatten
    xs <+: ys ∧ xs.length < ys.length := by
  intro xs ys
  let q := projectedMaskedSession (shape) limit c
  let n := sentBefore (maskedSessionTurns (shape) 128) (c.stopsAt pinned packing (maskSlot C s) 128)
  let ms := framesOf (compiledMaskedResponse C s least a t c)
  have pre : xs <+: (ms.take n).flatten := by
    have delivered : sentValues verifier (connect prover verifier (maskedBits C s least a t) q).1 <+:
        maskedChallengeTape (shape) c := by
      unfold q
      rw [← supply_masked (shape) limit c fit]
      exact sentValues_supply_prefix ..
    dsimp only [xs,incoming]
    rw [connect_swap_log,masked_bit_log C s least a t q ⟨c,fit⟩ delivered,
      masked_replies]
    exact sentValues_answerTo_prefix ..
  have short : n < ms.length := by
    have le := stops_before_openings pinned packing (maskSlot C s) 128 c stop
    obtain ⟨us,turns,len,_⟩ := masked_session_split (shape) 128
    rw [show ms.length = _ from (masked_frames C s least a t c fit).2,turns,sendCount_append,len]
    exact lt_of_le_of_lt le (Nat.lt_add_of_pos_right (by decide))
  obtain ⟨rest,m,eq,nonempty⟩ := last_opening (shape) (compiledMaskedResponse C s least a t c)
  change ms = rest ++ [m] at eq
  have few : n ≤ rest.length := by simpa [eq] using short
  rw [eq,List.take_append_of_le_length few] at pre
  have bound : xs <+: rest.flatten := pre.trans ⟨(rest.drop n).flatten,by
    rw [← List.flatten_append,List.take_append_drop]⟩
  change xs <+: ms.flatten ∧ xs.length < ms.flatten.length
  rw [eq,List.flatten_append,List.flatten_singleton]
  exact ⟨bound.trans ⟨m,rfl⟩,by
    rw [List.length_append]
    exact lt_of_le_of_lt bound.length_le (Nat.lt_add_of_pos_right (List.length_pos_of_ne_nil nonempty))⟩

private theorem masked_stopped (limit : Nat) (a : Witness) (t : Tape) (c : Draw) (fit : c.Fit)
    (stop : c.stops packing pinned (maskSlot C s) = true)
    (fits : ∀ m ∈ framesOf (compiledMaskedResponse C s least a t c), m.length ≤ limit) :
    projectedMaskedReplies (shape) limit (maskedBits C s least a t) c = none := by
  let req := projectedMaskedSession (shape) limit c
  let ms := framesOf (compiledMaskedResponse C s least a t c)
  let p := maskedBits C s least a t
  have full : fromInputs prover req ms.flatten = some (some ms) := by
    unfold req
    rw [projectedMaskedSession,← readFrames_fragment,maskedRequest_eq (shape) c fit,readFrames_fragment]
    obtain ⟨ok,len⟩ := masked_frames C s least a t c fit
    exact (Frame.read_consumed verifier_ne_prover (session_delimits (shape)).2 _
      (Phase.request_total _ _ _ ((phase).length_draws c ((maskedSessionPhase_fits ..).mpr fit)) len)
      ok limit ms.flatten).mpr ⟨rfl,fits⟩
  obtain ⟨pre,short⟩ := masked_short C s least limit a t c fit stop
  rw [projectedMaskedReplies,← (maskedSession_lastInput (shape) limit c).result verifier_ne_prover]
  cases h : fromInputs prover req (incoming verifier prover req p) with
  | none => rfl
  | some _ =>
    have same := fromInputs_prefix prover req pre h full
    exact (Nat.ne_of_lt short (congrArg List.length same)).elim

/-- A full transcript reaches the deployed masked verifier exactly when
the public refusal test permits it and every frame fits. No relation
hypothesis or distribution over the challenges is required. -/
theorem projectedMaskedReplies_iff (limit : Nat) (a : Witness) (t : Tape) (c : Draw) (fit : c.Fit)
    (ms : List Message) :
    projectedMaskedReplies (shape) limit (maskedBits C s least a t) c = some ms ↔
      ¬c.stops packing pinned (maskSlot C s) = true ∧
      ms = framesOf (compiledMaskedResponse C s least a t c) ∧ ∀ m ∈ ms, m.length ≤ limit := by
  let all := framesOf (compiledMaskedResponse C s least a t c)
  obtain ⟨n,le,fits⟩ := Frame.exists_limit limit all
  have eq := (maskedFraming (shape)).budget verifier prover (Network.maskedRequest numberCodec 128 (shape) c)
    limit n le (maskedBits C s least a t) ms
  change projectedMaskedReplies (shape) limit _ c = some ms ↔
    projectedMaskedReplies (shape) n _ c = some ms ∧ _ at eq
  rw [eq]
  by_cases stop : c.stops packing pinned (maskSlot C s) = true
  · simp [masked_stopped C s least n a t c fit stop fits,stop]
  · rw [projectedMaskedReplies_honest C s least n a t c fit stop fits,and_iff_right stop,
      Option.some.injEq,eq_comm]

/-- For every previous reply history, the live masked prover offers the
same next message or refuses at the same place when only the terminal
challenges change and their ordered addresses agree. The challenge tapes
and verifier verdicts need not agree. -/
theorem projectedMaskedReplies_terminal (limit : Nat) (a : Witness) (t : Tape) (c : Draw)
    (x y : QueryCoins F128) (u v : List F128) :
    let sch := hiddenSchedule (shape).m
    let reads := fun q cs => (IOP.requestAt low sch (sch.length-1) q, columnsAt (k := padCount (shape)) low cs)
    let d := {c with
      first.plain.opening.query := x, second.plain.opening.query := y,
      first.inner.columns := u, second.inner.columns := v}
    let reply := fun e (rs : List Message) => maskedProgramReply C s least a t rs.length
      (((Network.maskedRequest numberCodec 128 (shape) e).repliesTo rs).flatMap Prod.snd)
    let replies := projectedMaskedReplies (shape) limit (maskedBits C s least a t)
    c.Fit → d.Fit →
    reads x u = reads c.first.plain.opening.query c.first.inner.columns →
    reads y v = reads c.second.plain.opening.query c.second.inner.columns →
    reply d = reply c ∧ replies d = replies c := by
  intro sch reads d reply replies fit fit' left right
  obtain ⟨stop,full,_⟩ := IOP.maskedSession_terminal sizedNode sizedLeaf sizedTau 1536 innerPoint low
    lagrange skip pinned packing omega Flock.Zk.PAD_C setup (encode C · least) (maskSlot C)
    s a (window t) c x y u v left right
  have same : compiledMaskedResponse C s least a t d = compiledMaskedResponse C s least a t c := by
    rw [compiledMaskedResponse_eq, compiledMaskedResponse_eq]
    exact congrArg Prod.fst full
  constructor
  · funext rs
    have release : releaseReply (shape) pinned packing (maskSlot C s) d rs.length =
        releaseReply (shape) pinned packing (maskSlot C s) c rs.length := by rfl
    exact (maskedProgramReply_request C s least a t ⟨d,fit'⟩ rs).trans
      (Eq.trans (by simp only [maskedReplyAt,release,same])
        (maskedProgramReply_request C s least a t ⟨c,fit⟩ rs).symm)
  · apply Option.ext
    intro ms
    unfold replies
    rw [projectedMaskedReplies_iff C s least limit a t d fit', projectedMaskedReplies_iff C s least limit a t c fit,
      same,stop]

/-- On a non-refusing challenge path the exact log is determined by
the projected request and the compiled answers, even if some answer
does not fit. The verifier may stop before deciding the proof. -/
theorem projectedMasked_log (limit : Nat) (a : Witness) (t : Tape) (c : Draw) (fit : c.Fit)
    (go : ¬c.stops packing pinned (maskSlot C s) = true) :
    let request := Network.maskedRequest numberCodec 128 (shape) c
    let ms := framesOf (compiledMaskedResponse C s least a t c)
    (connect verifier prover (projectedMaskedVerifier setup s limit c) (maskedBits C s least a t)).1 =
      framedLog verifier prover limit request ms := by
  intro req ms
  obtain ⟨n,le,fits⟩ := Frame.exists_limit limit ms
  rw [projectedMaskedVerifier,connect_return_log]
  exact (maskedFraming (shape)).delivery verifier prover req limit n le _ _
    (projectedMaskedReplies_honest C s least n a t c fit go fits)

/-- With the same challenges and masking window, transmission adds just
the per-frame size requirement to the message verifier's verdict.
This includes the public refusal branches. -/
theorem projectedMaskedVerifier_honest (limit : Nat) (a : Witness) (t : Tape) (c : Draw)
    (fit : c.Fit) :
    (runAgainst verifier prover (projectedMaskedVerifier setup s limit c)
      (maskedBits C s least a t)).any Prod.fst = true ↔
    verdictRun (maskedSessionTurns (shape) 128) (verifyMaskedMessages setup s)
      (maskedHonestProver numberCodec 128 digestCodec 512 D commit setup (encode C · least)
        (maskSlot C) lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
        1536 innerPoint low s a (window t)) (maskedSessionDraws numberCodec 128 c) = some [true] ∧
      ∀ m ∈ framesOf (compiledMaskedResponse C s least a t c), m.length ≤ limit := by
  rw [projectedMaskedVerifier_record,verifyMaskedMessages_replay setup s c fit,
    ← Replies.maskedSession_eq,masked_messages_decision]
  have verdict := maskedVerdictAt_iff numberCodec 128 digestCodec 512 D commit setup lagrange skip pinned
    packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s
    (maskedHonestProver numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      (maskSlot C) lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low s a (window t)) c deployed_codecs fit
  refine Iff.trans ?_ (and_congr_left' verdict.symm)
  rw [maskedRunResponse_honest numberCodec 128 digestCodec 512 D commit setup (encode C · least) (maskSlot C)
      lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low
      s a (window t) c deployed_codecs fit]
  cases run : projectedMaskedReplies (shape) limit (maskedBits C s least a t) c with
  | none =>
    refine ⟨fun h => (Bool.false_ne_true h).elim,?_⟩
    rintro ⟨ok,fits⟩
    split at ok
    · exact (Bool.false_ne_true ok).elim
    · rename_i go
      rw [projectedMaskedReplies_honest C s least _ _ _ c fit go fits] at run
      contradiction
  | some ms =>
    obtain ⟨go,rfl,fits⟩ := (projectedMaskedReplies_iff C s least limit a t c fit ms).mp run
    have shaped := maskedResponse_shaped lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (encode C · least) (maskSlot C) s a (window t) c fit
    rw [ite_eq_right go,and_iff_left fits,Option.bind_some,← Messages.maskedSession_eq,
      compiledMaskedResponse_eq,readMaskedSession_back numberCodec 128 digestCodec 512 deployed_codecs.long
        deployed_codecs.back deployed_codecs.longDigest deployed_codecs.backDigest _ _ shaped.1 shaped.2]
    exact Iff.rfl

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
  exact failed ((projectedMaskedVerifier_honest C s least limit a t c (fit_maskedSession hc)).mpr
    ⟨ok,fits a rel t ht c hc⟩)

end Constructions.FlockTyped.Deployed
