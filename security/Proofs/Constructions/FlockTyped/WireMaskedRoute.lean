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

def maskedFolds {δ : Type} [Inhabited δ] (S : Constraints) (ms : List δ) :=
  let m := S.m
  let xs := (ms.drop 1).drop (sendCount (frontPhase numberCodec 128 S).turns)
  let ys := ((xs.drop 1).drop 1).drop (sendCount (lanesPhase numberCodec 128 (lanesAt m 0)).turns)
  let first := ys.drop 1
  let close := closePhase numberCodec 128 ((num).said.list.pair ((num).wide.pair
    ((num).wide.list.pair ((num).said.pair digests)))) (hiddenQueries m) (levelAt m 1).cols
  first.headD default :: Phase.selectMessages (foldPhase numberCodec 128 digestCodec 512 m)
    (foldMessage m) (List.range' 1 (levelsAt m - 2)) (first.drop (sendCount close.turns))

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
  unfold capValues readCaps maskedFolds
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

def checkMaskedTables (S : Constraints) (ms : List Message) (w : Fin 2) (sch : List Level)
    (challenges : OpeningCoins _root_.Flock.F128) :=
  checkMessages true sch challenges ms
    (maskedFolds S (repetitionMessages (maskedAt S) (slots ms) w)) (deferredMessage (maskedAt S) (slots ms) w)

theorem checkMaskedTables_eq {S : Constraints} {ms : List Message} {r}
    (h : (readMaskedSession numberCodec 128 digestCodec 512 S).all ms = some r)
    (w : Fin 2) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128) :
    checkMaskedTables S ms w sch challenges =
      opened sizedNode sizedLeaf 1536 (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0)
        (sch.zip ((r.root :: (if w = 0 then r.first else r.second).covered.opening.folds.map (·.cap)).zip ((requests (levelChallenges sch challenges)).map Prod.snd)))
        (if w = 0 then r.openings.1 else r.openings.2).table := by
  unfold Replies.all at h
  split at h
  · rename_i y e
    cases h
    obtain ⟨a, ⟨_, b⟩, c⟩ := twiceMessages (Phase.reply_via e) w
    rw [checkMaskedTables, checkMessages_eq, maskedSlots, repetitionSlots, deferredSlot, maskedCaps_eq a b]
    simp only [↓reduceIte]
    rw [c]
    rfl
  · cases h

end Constructions.FlockTyped.Deployed
