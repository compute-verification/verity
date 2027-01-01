module

public import Proofs.Constructions.FlockTyped.WireRoute
public import constructions.FlockTyped.MaskedConversation

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds

local notation "num" => Format.number numberCodec 128
local notation "digests" => Format.fixedList digestCodec 512
local notation "maskedAt" => maskedRepetitionPhase numberCodec 128 digestCodec 512

/-- Each repetition adds the pads root, one pair of sums at the first
fold, and the four inner replies. -/
def maskedRepetitionCount (S : Constraints) := 1 + (repetitionCount S + 1) + 4

/-- Number of released replies through the pair of sums, before testing
the two blinding challenges. The next reply contains the blinded cap. -/
def beforeBlinding (S : Constraints) :=
  1 + (Network.frontLengths S).length + 2 + (lanesAt S.m 0 - 1) + 1

open Phase in
private theorem extra_pair (m : Nat) :
    sendCount (hiddenOpeningPhase numberCodec 128 digestCodec 512 m).turns =
      sendCount (openingPhase numberCodec 128 digestCodec 512 m).turns + 1 := by
  have h := levelsAt_ge m
  have levels : List.range (levelsAt m - 1) = 0 :: List.range' 1 (levelsAt m - 2) := by
    rw [List.range_eq_range',show levelsAt m - 1 = (levelsAt m - 2) + 1 by omega, List.range'_succ]
  simp only [hiddenOpeningPhase,openingPhase,levels,turns_via,turns_append,turns_list,
    List.flatMap_cons,sendCount_append,turns_send,turns_draw,sendCount_draw,sendCount_send,
    foldPhase,Nat.zero_add]
  simp only [show sendCount [] = 0 from rfl,closePhase,turns_append,turns_draw,turns_send,
    sendCount_append,sendCount_send,sendCount_draw]
  omega

open Phase in
theorem maskedRepetitionCount_eq (S : Constraints) :
    sendCount (maskedAt S).turns = maskedRepetitionCount S := by
  rw [maskedRepetitionCount,← repetitionCount_eq]
  unfold maskedRepetitionPhase repetitionPhase
  erw [turns_via,turns_via]
  have inner : sendCount (innerPhase numberCodec 128 digestCodec 512).turns = 4 := rfl
  simp only [turns_append,turns_send,sendCount_append,sendCount_send,extra_pair,inner,
    show sendCount [] = 0 from rfl]
  omega

/-- Start at the blinded cap. The two samples and batching reply
complete this fold, followed by the ordinary folds. -/
def maskedFolds {δ : Type} [Inhabited δ] (S : Constraints) (ms : List δ) :=
  let first := ms.drop (beforeBlinding S)
  first.headD default :: selectMessages (fun l => (Frame.foldBits 128 512 S.m l).length)
    (foldMessage S.m) (List.range' 1 (levelsAt S.m - 2)) (first.drop 4)

private theorem maskedFolds_eq {δ : Type} [Inhabited δ] (S : Constraints) (ms : List δ) :
    let m := S.m
    let xs := (ms.drop 1).drop (sendCount (frontPhase numberCodec 128 S).turns)
    let ys := ((xs.drop 1).drop 1).drop (sendCount (lanesPhase numberCodec 128 (lanesAt m 0)).turns)
    let first := ys.drop 1
    maskedFolds S ms = first.headD default :: selectMessages (fun l => (Frame.foldBits 128 512 m l).length)
      (foldMessage m) (List.range' 1 (levelsAt m - 2)) (first.drop 4) := by
  simp only [maskedFolds,beforeBlinding,frontCount,laneCount,List.drop_drop]

theorem maskedCaps_eq {S : Constraints} {ms rest : List Message} {r} {msg : Message} {root}
    (initial : (digests).codec.decode msg = some root)
    (h : (maskedAt S).reply ms = some (r, rest)) :
    capValues true msg (maskedFolds S ms) = some (root :: r.covered.opening.folds.map (·.cap)) := by
  obtain ⟨_, a, -⟩ := Phase.reply_append (Phase.readRight (Phase.readRight (Phase.reply_via h)))
  obtain ⟨y, _, b, c⟩ := bind_reads a
  have e := (pure_reads c).1
  change _ = r.covered.opening at e
  rw [← e]
  have t := Phase.readRight (Phase.readRight (Phase.readRight (Phase.readRight b)))
  have u := Phase.readRight (Phase.readRight (Phase.readRight (Phase.readRight t)))
  obtain ⟨_, first, -⟩ := Phase.reply_append u
  have d := Phase.readHead first
  obtain ⟨_, tail, -⟩ := Phase.reply_append (Phase.readRight u)
  have f := foldMessages_eq S.m tail
  rw [maskedFolds_eq]
  unfold capValues readCaps
  rw [initial]
  simp only [↓reduceIte]
  erw [d]
  unfold decodeFold at f
  simp only [Option.map_some]
  erw [f]
  rfl

open Constructions.FlockTyped.Frame

theorem maskedSlots (ms : List Message) (S : Constraints) (is : List Nat) :
    (maskedFolds S is).map (messageAt ms) = maskedFolds S (is.map (messageAt ms)) := by
  simp only [maskedFolds, List.map_cons, messageAt_head, foldSlots, List.map_drop]

def maskedIndices (S : Constraints) (ms : List Message) (w : Fin 2) :=
  (maskedFolds S (repetitionMessages (maskedRepetitionCount S) (slots ms) w),
    deferredMessage (maskedRepetitionCount S) (slots ms) w)

theorem checkMaskedTables_eq {S : Constraints} {ms : List Message} {r}
    (h : (readMaskedSession numberCodec 128 digestCodec 512 S).all ms = some r)
    (w : Fin 2) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128) :
    checkMessages true sch challenges ms (maskedIndices S ms w) =
      opened sizedNode sizedLeaf 1536 (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0)
        (sch.zip ((r.root :: (if w = 0 then r.first else r.second).covered.opening.folds.map (·.cap)).zip ((requests (levelChallenges sch challenges)).map Prod.snd)))
        (if w = 0 then r.openings.1 else r.openings.2).table := by
  unfold Replies.all at h
  split at h
  · rename_i y e
    cases h
    obtain ⟨a, ⟨_, b⟩, c⟩ := twiceMessages (Phase.reply_via e) w
    rw [maskedIndices, ← maskedRepetitionCount_eq, checkMessages_eq, maskedSlots, repetitionSlots, deferredSlot, maskedCaps_eq a b]
    simp only [↓reduceIte]
    rw [c]
    rfl
  · cases h

end Constructions.FlockTyped.Deployed
