module

public import Proofs.Constructions.FlockTyped.WireRoute
public import constructions.FlockTyped.MaskedFormats

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds

local notation "num" => Format.number numberCodec 128
local notation "digests" => Format.fixedList digestCodec 512
local notation "maskedAt" => Format.maskedRepetition numberCodec 128 digestCodec 512

def maskedRepetitionCount (S : Constraints) := (maskedRepFrames S).tests.length

/-- Number of released replies through the pair of sums, before testing
the two blinding challenges. The next reply contains the blinded cap. -/
def beforeBlinding (S : Constraints) :=
  1 + (Network.frontLengths S).length + 2 + (lanesAt S.m 0 - 1) + 1

/-- Start at the blinded cap. The two samples and batching reply
complete this fold, followed by the ordinary folds. -/
def maskedFolds {δ : Type} [Inhabited δ] (S : Constraints) (ms : List δ) :=
  let first := ms.drop (beforeBlinding S)
  first.headD default :: selectMessages (fun l => (foldFrames S.m l).tests.length)
    (foldMessage S.m) (List.range' 1 (levelsAt S.m - 2)) (first.drop 4)

theorem maskedCaps_eq {S : Constraints} {ms rest : List Message} {r} {msg : Message} {root}
    (initial : (digests).codec.decode msg = some root)
    (h : (maskedAt S).parse ms = some (r, rest)) :
    capValues true msg (maskedFolds S ms) = some (root :: r.covered.opening.folds.map (·.cap)) := by
  dsimp only [Format.maskedRepetition] at h
  obtain ⟨⟨_,_,_,_⟩,a,rfl⟩ := Format.parsed_map h
  have b := (front_takes S).right ((Takes.frame _).right a)
  obtain ⟨_,o,-⟩ := Format.parsed_pair b
  dsimp only [Format.hidden] at o
  obtain ⟨_,c,rfl⟩ := Format.parsed_map o
  have first := Takes.pair (Takes.frame num)
    (Takes.pair (Takes.frame (num).said) (Takes.frames (num).said (lanesAt S.m 0 - 1)))
  have close := (Takes.frame _).right (first.right c)
  have d := Format.parsed_head close
  have rest := (Takes.pair (.frames _ 2) (.frame _)).right ((Takes.frame _).right close)
  unfold Format.levels at rest
  obtain ⟨_,tail,-⟩ := Format.parsed_pair rest
  have f := foldMessages_eq S.m tail
  simp only [maskedFolds,beforeBlinding, List.drop_drop, ← Nat.add_assoc] at d f ⊢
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
    (h : Replies.all (Format.maskedSession numberCodec 128 digestCodec 512 S).parse ms = some r)
    (w : Fin 2) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128) :
    checkMessages true sch challenges ms (maskedIndices S ms w) =
      opened sizedNode sizedLeaf 1536 (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0)
        (sch.zip ((r.root :: (if w = 0 then r.first else r.second).covered.opening.folds.map (·.cap)).zip ((requests (levelChallenges sch challenges)).map Prod.snd)))
        (if w = 0 then r.openings.1 else r.openings.2).table := by
  unfold Replies.all at h
  split at h
  · rename_i y e
    cases h
    dsimp only [Format.maskedSession] at e
    obtain ⟨_,read,rfl⟩ := Format.parsed_map e
    obtain ⟨a, ⟨_, b⟩, c⟩ := twiceMessages (count := maskedRepetitionCount S) (maskedRepFrames S).correct.takes read w
    rw [maskedIndices, checkMessages_eq, maskedSlots, repetitionSlots, deferredSlot, maskedCaps_eq a b]
    simp only [↓reduceIte]
    rw [c]
    rfl
  · cases h

end Constructions.FlockTyped.Deployed
