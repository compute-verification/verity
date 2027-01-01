module

public import Proofs.Constructions.FlockTyped.LevelChallenges
public import Proofs.Constructions.FlockTyped.PhaseLaw

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

namespace Phase
variable {α β R C U V : Type} {ms rest : List Message}

theorem readRight {p : Phase R C} {q : Phase U V} {x : R × U}
    (h : (p.append q).reply ms = some (x, rest)) :
    q.reply (ms.drop (sendCount p.turns)) = some (x.2, rest) := by
  obtain ⟨_, a, b⟩ := reply_append h
  obtain ⟨-, rfl⟩ := p.takes _ _ _ a
  exact b

theorem readHead {f : Format R} {q : Phase U V} {x : R × U}
    (h : ((send f).append q).reply ms = some (x, rest)) :
    f.codec.decode (ms.headD []) = some x.1 := by
  obtain ⟨_, a, -⟩ := reply_append h
  obtain ⟨_, rfl, d⟩ := next_reads a
  exact d

def selectMessages (p : α → Phase R C) (pick : α → List Message → Message) :
    List α → List Message → List Message
  | [], _ => []
  | i :: is, xs => pick i xs :: selectMessages p pick is (xs.drop (sendCount (p i).turns))

theorem selectMessages_eq (p : α → Phase R C) (pick : α → List Message → Message)
    (decode : Message → Option β) (field : R → β)
    (one : ∀ i xs r t, (p i).reply xs = some (r, t) → decode (pick i xs) = some (field r))
    {is : List α} {rs : List R} (h : (list is p).reply ms = some (rs, rest)) :
    (selectMessages p pick is ms).mapM decode = some (rs.map field) := by
  rw [reply] at h
  induction is generalizing ms rs with
  | nil =>
    rw [List.mapM_nil] at h
    obtain ⟨rfl, -⟩ := pure_reads h
    simp [selectMessages]
  | cons i is ih =>
    rw [List.mapM_cons] at h
    obtain ⟨r, t, a, h⟩ := bind_reads h
    obtain ⟨ys, _, b, h⟩ := bind_reads h
    obtain ⟨rfl, rfl⟩ := pure_reads h
    obtain ⟨-, rfl⟩ := (p i).takes _ _ _ a
    simp [selectMessages, List.mapM_cons, one i _ _ _ a, ih b]
end Phase

namespace Deployed

local notation "num" => Format.number numberCodec 128
local notation "digests" => Format.fixedList digestCodec 512
local notation "foldAt" => foldPhase numberCodec 128 digestCodec 512

def foldMessage (m l : Nat) (ms : List Message) :=
  (ms.drop (sendCount (lanesPhase numberCodec 128 (lanesAt m l)).turns)).headD []

def decodeFold (msg : Message) :=
  (((num).said.list.pair digests).codec.decode msg).map Prod.snd

theorem foldMessages_eq (m : Nat) {is : List Nat} {ms rest : List Message} {rs}
    (h : (Phase.list is (foldAt m)).reply ms = some (rs, rest)) :
    (Phase.selectMessages (foldAt m) (foldMessage m) is ms).mapM decodeFold =
      some (rs.map (·.cap)) := by
  refine Phase.selectMessages_eq _ _ _ _ ?_ h
  intro i xs r t a
  have e := Phase.readHead (Phase.readRight (Phase.reply_via a))
  exact congrArg (Option.map Prod.snd) e

def plainFolds (S : Constraints) (ms : List Message) :=
  let xs := ms.drop (sendCount (frontPhase numberCodec 128 S).turns)
  Phase.selectMessages (foldAt S.m) (foldMessage S.m) (List.range (levelsAt S.m - 1))
    ((xs.drop 1).drop 1)

theorem plainFolds_eq {S : Constraints} {ms rest : List Message} {r}
    (h : (repetitionPhase numberCodec 128 digestCodec 512 S).reply ms = some (r, rest)) :
    (plainFolds S ms).mapM decodeFold = some (r.opening.folds.map (·.cap)) := by
  have a := Phase.reply_via (Phase.readRight (Phase.reply_via h))
  obtain ⟨_, e, -⟩ := Phase.reply_append
    (Phase.readRight (Phase.readRight (Phase.readRight (Phase.readRight a))))
  exact foldMessages_eq S.m e

theorem plainCaps_eq {S : Constraints} {ms rest : List Message} {r} {msg : Message} {root}
    (initial : (digests).codec.decode msg = some root)
    (h : (repetitionPhase numberCodec 128 digestCodec 512 S).reply ms = some (r, rest)) :
    capValues false msg (plainFolds S ms) = some (root :: r.opening.folds.map (·.cap)) := by
  have e := plainFolds_eq h
  generalize plainFolds S ms = xs at e ⊢
  suffices capValues false msg xs = (xs.mapM decodeFold).map (root :: ·) by rw [this, e]; rfl
  unfold decodeFold
  cases xs <;> simp [capValues, readCaps, initial, List.mapM_cons, Option.map_eq_bind, Option.bind_assoc]

variable {R C O : Type}

def repetitionMessages (p : Phase R C) (ms : List Message) (w : Fin 2) :=
  if w = 0 then ms.tail else ms.tail.drop (sendCount p.turns)

def deferredMessage (p : Phase R C) (ms : List Message) (w : Fin 2) :=
  let xs := (ms.tail.drop (sendCount p.turns)).drop (sendCount p.turns)
  (if w = 0 then xs else xs.tail).headD []

theorem twiceMessages {S : Constraints} {p : Phase R C} {f : Format O}
    {ms rest : List Message} {x}
    (h : (twicePhase numberCodec 128 digestCodec 512 S p f).reply ms = some (x, rest))
    (w : Fin 2) :
    (digests).codec.decode (ms.headD []) = some x.1 ∧
    (∃ t, p.reply (repetitionMessages p ms w) = some ((if w = 0 then x.2.2.1 else x.2.2.2.1), t)) ∧
    f.codec.decode (deferredMessage p ms w) =
      some (if w = 0 then x.2.2.2.2.1 else x.2.2.2.2.2) := by
  refine ⟨Phase.readHead h, ?_⟩
  obtain ⟨_, a, b⟩ := Phase.reply_append h
  obtain ⟨_, rfl, -⟩ := next_reads a
  obtain ⟨_, c, b⟩ := Phase.reply_append b
  obtain ⟨-, rfl⟩ := pure_reads c
  obtain ⟨_, d, b⟩ := Phase.reply_append b
  obtain ⟨-, rfl⟩ := p.takes _ _ _ d
  obtain ⟨_, e, b⟩ := Phase.reply_append b
  obtain ⟨-, rfl⟩ := p.takes _ _ _ e
  obtain ⟨_, g, j⟩ := Phase.reply_append b
  obtain ⟨_, u, g⟩ := next_reads g
  obtain ⟨_, v, j⟩ := next_reads j
  rw [v] at u
  unfold repetitionMessages deferredMessage
  simp only [List.tail_cons]
  by_cases hw : w = 0
  · simp only [hw]
    exact ⟨⟨_, d⟩, by rw [u]; exact g⟩
  · simp only [hw]
    exact ⟨⟨_, e⟩, by rw [u]; exact j⟩

open Constructions.FlockTyped.Frame

def messageWidth (ms : List Message) := ms.foldr (fun x n => max x.length n) 0

theorem messageWidth_ge {m : Message} {ms : List Message} (h : m ∈ ms) :
    m.length ≤ messageWidth ms := by
  induction ms with
  | nil => cases h
  | cons x xs ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

def checkMessages (masked : Bool) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128)
    (root : Message) (folds : List Message) (reply : Message) :=
  let n := messageWidth (root :: reply :: folds)
  let ms := capMessages n masked (delivered n root) (folds.map (delivered n))
  let rs := levelChallenges sch challenges
  runTables masked ms rs (delivered n reply)

theorem checkMessages_eq (masked : Bool) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128)
    (root : Message) (folds : List Message) (reply : Message) :
    checkMessages masked sch challenges root folds reply =
    (capValues masked root folds).any fun roots =>
      let levels := sch.zip (roots.zip ((requests (levelChallenges sch challenges)).map Prod.snd))
      if masked then
        ((Format.maskedReply numberCodec 128 digestCodec 512).codec.decode reply).any fun o =>
          opened sizedNode sizedLeaf 1536
            (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0) levels o.table
      else
        ((Format.queries digestCodec 512).codec.decode reply).any fun o =>
          opened sizedNode sizedLeaf 1536 (fun _ lv => 2^lv.lanes) levels o := by
  unfold checkMessages
  rw [runTables_eq]
  have eq := fieldTables_eq (n := messageWidth (root :: reply :: folds)) masked
    (levelChallenges sch challenges) root folds reply (messageWidth_ge (by simp))
    (fun _ h => messageWidth_ge (by simp [h])) (messageWidth_ge (by simp))
  dsimp only at eq
  rw [requests_schedule] at eq
  exact eq

local notation "plainAt" => repetitionPhase numberCodec 128 digestCodec 512

def checkPlainTables (S : Constraints) (ms : List Message) (w : Fin 2) (sch : List Level)
    (challenges : OpeningCoins _root_.Flock.F128) :=
  checkMessages false sch challenges (ms.headD [])
    (plainFolds S (repetitionMessages (plainAt S) ms w)) (deferredMessage (plainAt S) ms w)

theorem checkPlainTables_eq {S : Constraints} {ms : List Message} {r}
    (h : (readSession numberCodec 128 digestCodec 512 S).all ms = some r)
    (w : Fin 2) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128) :
    checkPlainTables S ms w sch challenges =
      opened sizedNode sizedLeaf 1536 (fun _ lv => 2^lv.lanes)
        (sch.zip ((r.root :: (if w = 0 then r.first else r.second).opening.folds.map (·.cap)).zip ((requests (levelChallenges sch challenges)).map Prod.snd)))
        (if w = 0 then r.openings.1 else r.openings.2) := by
  unfold Replies.all at h
  split at h
  · rename_i y e
    cases h
    obtain ⟨a, ⟨_, b⟩, c⟩ := twiceMessages (Phase.reply_via e) w
    rw [checkPlainTables, checkMessages_eq, plainCaps_eq a b]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [c]
    rfl
  · cases h

end Deployed
end Constructions.FlockTyped
