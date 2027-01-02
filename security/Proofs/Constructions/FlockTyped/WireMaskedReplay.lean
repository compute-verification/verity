module

public import Proofs.Constructions.FlockTyped.WireReplay

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds
open _root_.Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

/-- The actual verifier checks exactly the frames available to extraction. -/
theorem projectedMaskedVerifier_record {A : Type} (S : Constraints) (limit : Nat) (p : Endpoint Party Bool A)
    (c : MaskedSessionCoins F128 S) :
    (Endpoint.runAgainst verifier prover (projectedMaskedVerifier S limit c) p).any Prod.fst =
    (projectedMaskedReplies S limit p c).any
      (verifyMaskedMessages S (maskedChallengeTape S c)) := by
  rw [projectedMaskedVerifier,Endpoint.runAgainst_bind,projectedMaskedReplies]
  cases Endpoint.runAgainst verifier prover (projectedMaskedSession S limit c) p <;> rfl

private theorem guarded_masked (sch : List Level) (S : Constraints) (cap : List (ByteDigest 64))
    (basis : BasisSums F128) (fs : List (Fold (ByteDigest 64) F128))
    (last : List (Said F128)) (word : List F128) (c : OpeningCoins F128)
    (cut o : Openings (ByteDigest 64)) (start : Carried F128 F128)
    (width : Nat → Level → Nat) (rep lanes rounds padding independent proved : Bool) :
    let folds := fs.modifyHead fun f => {f with rounds := []}
    let ok := (checkFrom omega packing.pack low sch S cap basis folds last word c cut start).2.1
    (ok && rep && lanes && rounds && padding && independent && proved &&
      opened sizedNode sizedLeaf 1536 width
      (sch.zip ((cap :: fs.map (·.cap)).zip ((requests (levelChallenges sch c)).map Prod.snd))) o) =
    (ok && rep && lanes && rounds && padding && independent &&
      opened sizedNode sizedLeaf 1536 width
      (checkedLevels low sch cap folds c) o && proved) := by
  intro folds ok
  by_cases h : ok = true
  · obtain ⟨rf,cf,_⟩ := checkFrom_shapes omega low packing.pack sch S cap basis folds last word c cut start h
    have same : fs.map (·.cap) = folds.map (·.cap) := by cases fs <;> rfl
    rw [same, scheduled_levels sch cap folds c rf cf]
    ac_rfl
  · simp [h]

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit)

theorem replayMaskedMessages_eq {ms : List Message} {m}
    (h : Replies.all (Format.maskedSession numberCodec 128 digestCodec 512 (constraints s)).parse ms = some m)
    (c : MaskedSessionCoins F128 (constraints s)) :
    replayMaskedMessages (constraints s) ms m c =
      maskedFlock D commit constraints lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C
        sizedNode sizedLeaf tauProgram 1536 innerPoint low s m c pathProgram
        (tableParts packing (constraints s) (foldedRow lagrange (constraints s))) := by
  rw [replayMaskedMessages, circuitPacking_eq]
  simp only [maskedFlock, maskedChecks, finishTables_eq, Bool.and_true, checkMaskedRepetition, checkMaskedWith,
    Switch.checkClaims_eq,
    checkHiddenWith, checkFrom_levels, checkMaskedTables_eq h, (show (1 : Fin 2) ≠ 0 by decide),
    Fin.isValue, ↓reduceIte, opened_eq sizedNode sizedLeaf 1536 pathProgram_agrees,
    FlockTyped.read, MaskedMessages.over, HiddenResponse.over, guarded_masked]

/-- The optimized verifier and the mathematical one give the same answer
on all challenge bits and reply lists. No prover or validity premise. -/
theorem masked_decision {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) :
    verifyMasked constraints s pathProgram tauProgram =
    decideMaskedSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing omega
      Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s := by
  simp only [verifyMasked, tauProgram_eq, ← Replies.maskedSession_eq]
  exact decideMaskedSession_tables lagrange skip pinned packing packing_facts omega sizedNode sizedLeaf 1536 low
    D commit constraints Flock.Zk.PAD_C sizedTau innerPoint s pathProgram_agrees numberCodec 128 digestCodec 512

/-- This equality also covers malformed challenge tapes and replies. -/
theorem verifyMaskedMessages_eq :
    verifyMaskedMessages (constraints s) = verifyMasked constraints s pathProgram tauProgram := by
  funext drawn ms
  unfold verifyMaskedMessages verifyMasked
  rw [wireNumber_eq,wireDigest_eq]
  apply decideFramed_eq (masked_width _) (maskedFraming _).correct
  intro m h c
  exact replayMaskedMessages_eq constraints s h c

theorem masked_messages_decision :
    verifyMaskedMessages (constraints s) =
      decideMaskedSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing
        omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s :=
  (verifyMaskedMessages_eq constraints s).trans (masked_decision D commit constraints s)

/-- The masked verifier already re-reads the challenge tape, so native
replay agrees for arbitrary challenges as well as arbitrary peers. -/
theorem projectedMaskedVerifier_native {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : MaskedSessionCoins F128 (constraints s)) :
    (Endpoint.runAgainst verifier prover (projectedMaskedVerifier (constraints s) limit c) p).any Prod.fst =
      (projectedMaskedReplies (constraints s) limit p c).any
        (verifyMasked constraints s nativePath sizedTau (maskedChallengeTape (constraints s) c)) := by
  rw [projectedMaskedVerifier_record,verifyMaskedMessages_eq constraints s,pathProgram_eq,tauProgram_eq]

/-- A fitting challenge vector fixes the final check on any collection of
replies. An interrupted receive and a failed parse both reject. -/
theorem verifyMaskedMessages_replay (c : MaskedSessionCoins F128 (constraints s)) (fit : c.Fit)
    (ms : Option (List Message)) :
    ms.any (verifyMaskedMessages (constraints s) (maskedChallengeTape (constraints s) c)) =
      ((ms.bind (Replies.all (Format.maskedSession numberCodec 128 digestCodec 512 (constraints s)).parse)).any fun r =>
        maskedFlock D commit constraints lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C
          sizedNode sizedLeaf sizedTau 1536 innerPoint low s r c) := by
  cases ms with
  | none => rfl
  | some xs =>
    simp only [Option.any_some,Option.bind_some,verifyMaskedMessages,wireNumber_eq,wireDigest_eq]
    rw [decideFramed_of_read (masked_width _) (maskedFraming _).correct
      (decode_maskedChallengeTape _ _ fit) xs (replayMaskedMessages _ xs)]
    refine any_parsed _ _ _ fun r h => ?_
    rw [replayMaskedMessages_eq constraints s h,tauProgram_eq]
    exact maskedFlock_tables lagrange skip pinned packing packing_facts omega sizedNode sizedLeaf 1536 low
      D commit constraints _root_.Flock.Zk.PAD_C sizedTau innerPoint s pathProgram_agrees r c

end Constructions.FlockTyped.Deployed
