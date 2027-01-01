module

public import Proofs.Constructions.FlockTyped.WireReplay

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds
open _root_.Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

private theorem masked_positions {E A D : Type} (low : E → Nat) (sch : List Level)
    (root : List D) (fs : List (Fold D A)) (c : OpeningCoins E) :
    let levels := checkedLevels low sch root (fs.modifyHead fun f => {f with rounds := []}) c
    sch.zip ((root :: fs.map (·.cap)).zip (levels.map (·.2.2))) = levels := by
  have e := checkedLevels_positions low sch root (fs.modifyHead fun f => {f with rounds := []}) c
  cases fs <;> exact e

def replayMaskedMessages (S : Constraints) (ms : List Message)
    (m : MaskedSessionResponse (ByteDigest 64) F128 S) (c : MaskedSessionCoins F128 S) :=
  maskedChecks m c checkEquations fun w r k o =>
    checkMaskedWith lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C
      sizedNode sizedLeaf tauProgram 1536 innerPoint low S w.val m.root (link S c.points) r k o
      (tableParts packing S (foldedRow lagrange S)) Wide.tabulate pathProgram fun levels =>
        checkMaskedTables S ms w (hiddenSchedule S.m) (levels.map (·.2.2))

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
  simp only [replayMaskedMessages, maskedFlock, maskedChecks, checkEquations_eq, checkMaskedRepetition, checkMaskedWith,
    checkHiddenWith, checkFrom_levels, checkMaskedTables_eq h, (show (1 : Fin 2) ≠ 0 by decide),
    Fin.isValue, ↓reduceIte, opened_eq sizedNode sizedLeaf 1536 pathProgram_agrees,
    FlockTyped.read, MaskedMessages.over, HiddenResponse.over, masked_positions]

def verifyMaskedMessages (drawn : Message) (ms : List Message) : Bool :=
  let S := constraints s
  decideFramed (maskedSessionPhase wireNumber 128 wireDigest 512 S) (maskedSessionChecks S).tests
    (fun m c => replayMaskedMessages S ms m c) drawn ms

theorem masked_messages_decision :
    verifyMaskedMessages constraints s =
      decideMaskedSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing
        omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s := by
  rw [← masked_decision]
  funext drawn ms
  unfold verifyMaskedMessages verifyMasked
  rw [wireNumber_eq, wireDigest_eq]
  apply decideFramed_eq (masked_session_exact (constraints s)) (maskedSessionChecks (constraints s))
  exact fun _ h c => replayMaskedMessages_eq constraints s h c

end Constructions.FlockTyped.Deployed
