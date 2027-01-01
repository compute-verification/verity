module

public import Proofs.Constructions.FlockTyped.WireReplay
public import constructions.FlockTyped.SwitchVerifier

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds
open _root_.Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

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

def replayMaskedMessages (S : Constraints) (ms : List Message)
    (m : MaskedSessionResponse (ByteDigest 64) F128 S) (c : MaskedSessionCoins F128 S) :=
  let finish := finishTables true ms (maskedIndices S ms) (hiddenSchedule S.m)
    c.first.opening.opening c.second.opening.opening
  maskedChecks m c finish fun w r k o =>
    checkMaskedWith lagrange skip pinned circuitPacking omega _root_.Flock.Zk.PAD_C
      sizedNode sizedLeaf tauProgram 1536 innerPoint low S w.val m.root (link S c.points) r k o
      (tableParts circuitPacking S (foldedRow lagrange S)) Wide.tabulate pathProgram (fun _ => true)
      (fun cs a b => Switch.checkClaims circuitPacking S a b cs (tableParts circuitPacking S (foldedRow lagrange S)).form)

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit)

theorem replayMaskedMessages_eq {ms : List Message} {m}
    (h : (readMaskedSession numberCodec 128 digestCodec 512 (constraints s)).all ms = some m)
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

theorem masked_width (S : Constraints) :
    Draws.Exact (Draws.maskedSession (Format.number numberCodec 128) S) (maskedChallengeBits S) := by
  rw [maskedChallengeBits_eq,← Draws.maskedSession_eq]
  exact Phase.challenges_exact _ (masked_session_exact S)

def verifyMaskedMessages (drawn : Message) (ms : List Message) : Bool :=
  let S := constraints s
  decideFramed (maskedChallengeBits S) (maskedFrames S).tests
    (Draws.maskedSession (Format.number wireNumber 128) S)
    (Format.maskedSession wireNumber 128 wireDigest 512 S).parse (replayMaskedMessages S ms) drawn ms

theorem masked_messages_decision :
    verifyMaskedMessages constraints s =
      decideMaskedSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing
        omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s := by
  rw [← masked_decision]
  funext drawn ms
  unfold verifyMaskedMessages verifyMasked
  dsimp only
  rw [wireNumber_eq,wireDigest_eq]
  apply decideFramed_eq (masked_width _) (maskedFrames _).correct
  intro m h c
  rw [← Replies.maskedSession_eq] at h
  exact replayMaskedMessages_eq constraints s h c

/-- A verifier with a per-reply budget. It reads the challenge bits from
the public request and rejects incomplete replies. -/
def projectedMaskedVerifier (limit : Nat) (c : MaskedSessionCoins F128 (constraints s)) :
    Endpoint Party Bool Bool :=
  projectedMaskedSession (constraints s) limit c >>= fun ms =>
    .done (ms.any (verifyMaskedMessages constraints s (maskedChallengeTape (constraints s) c)))

/-- Endpoint equality includes every interrupted delivery. It requires
only the public challenge lengths, with no condition on the prover. -/
theorem projectedMaskedVerifier_eq (limit : Nat) (c : MaskedSessionCoins F128 (constraints s)) (fit : c.Fit) :
    let S := constraints s
    let p := maskedSessionPhase numberCodec 128 digestCodec 512 S
    projectedMaskedVerifier constraints s limit c =
      (Phase.requestBits p.turns (p.frames limit) (p.draws c) >>= fun ms =>
        .done ((ms.bind (readMaskedSession numberCodec 128 digestCodec 512 S).all).any fun r =>
          maskedFlock D commit constraints lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C
            sizedNode sizedLeaf sizedTau 1536 innerPoint low s r c)) := by
  intro S p
  rw [projectedMaskedVerifier,← masked_session_endpoint _ _ c fit,Phase.Checks.endpoint_eq,
    maskedChallengeTape_eq _ _ fit,masked_messages_decision]
  apply congrArg (fun k => Phase.requestBits p.turns (p.frames limit) (p.draws c) >>= k)
  funext ms
  cases ms with
  | none => rfl
  | some xs =>
    unfold decideMaskedSession decideBy
    dsimp only [Option.any,Option.bind_some]
    rw [readMaskedSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back _ _ fit]
    cases (readMaskedSession numberCodec 128 digestCodec 512 (constraints s)).all xs <;> rfl

end Constructions.FlockTyped.Deployed
