module

public import Proofs.Constructions.FlockTyped.TableWiring
public import Proofs.Constructions.FlockTyped.PhaseLaw
public import constructions.FlockTyped.FrameSizes

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

def selectMessages {α δ : Type} (count : α → Nat) (pick : α → List δ → δ) :
    List α → List δ → List δ
  | [], _ => []
  | i :: is, xs => pick i xs :: selectMessages count pick is (xs.drop (count i))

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

theorem selectMessages_eq (p : α → Phase R C) (pick : α → List Message → Message)
    (decode : Message → Option β) (field : R → β)
    (one : ∀ i xs r t, (p i).reply xs = some (r, t) → decode (pick i xs) = some (field r))
    {is : List α} {rs : List R} (h : (list is p).reply ms = some (rs, rest)) :
    (selectMessages (fun i => sendCount (p i).turns) pick is ms).mapM decode = some (rs.map field) := by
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

open Phase in
theorem laneCount (k : Nat) :
    sendCount (lanesPhase numberCodec 128 k).turns = k - 1 := by
  simp only [lanesPhase, turns_via, Phase.rounds, turns_append, turns_draw, turns_each, turns_send,
    List.singleton_append, flatten_rounds, sendCount_draw, sendCount_rounds]

open Phase in
theorem foldCount (m l : Nat) :
    sendCount (foldAt m l).turns = (Frame.foldBits 128 512 m l).length := by
  simp [foldPhase, turns_via, turns_append, sendCount_append, laneCount, Frame.foldBits, Frame.foldFrames]
  rfl

open Phase in
theorem frontCount (S : Constraints) :
    sendCount (frontPhase numberCodec 128 S).turns = (Network.frontLengths S).length := by
  simp only [frontPhase,zerocheckPhase,lincheckPhase,ringSwitchPhase,Phase.rounds,
    turns_via, turns_append, turns_draw, turns_each, turns_send, sendCount_append,
    List.singleton_append, flatten_rounds, sendCount_draw, sendCount_send, sendCount_rounds,
    Network.frontLengths,List.length_append,List.length_cons,List.length_nil,List.length_replicate]
  simp only [show sendCount [] = 0 from rfl]
  omega

private theorem countFolds (m : Nat) (ls : List Nat) :
    sendCount (Phase.list ls (foldAt m)).turns = (ls.flatMap (Frame.foldBits 128 512 m)).length := by
  rw [Phase.turns_list]
  induction ls with
  | nil => rfl
  | cons i is ih => rw [List.flatMap_cons,List.flatMap_cons,List.length_append,sendCount_append,foldCount,ih]

def repetitionCount (S : Constraints) :=
  (Network.frontLengths S).length + (Frame.openingBits 128 512 S.m).length

open Phase in
theorem repetitionCount_eq (S : Constraints) :
    sendCount (repetitionPhase numberCodec 128 digestCodec 512 S).turns = repetitionCount S := by
  simp only [repetitionPhase, openingPhase, lastPhase, turns_via, turns_append, sendCount_append,
    frontCount, countFolds, laneCount, turns_draw, turns_send, sendCount_draw, sendCount_send,
    repetitionCount,Frame.openingBits,Frame.openingFrames,List.length_append,List.length_cons,
    List.length_nil,List.length_replicate,
    show Frame.foldBits 128 512 S.m = Frame.foldFrames id (Frame.tailBits 128) 128 512 S.m from rfl]
  simp only [show sendCount [] = 0 from rfl]
  omega

def foldMessage {δ : Type} [Inhabited δ] (m l : Nat) (ms : List δ) :=
  (ms.drop (lanesAt m l - 1)).headD default

def decodeFold (msg : Message) :=
  (((num).said.list.pair digests).codec.decode msg).map Prod.snd

theorem foldMessages_eq (m : Nat) {is : List Nat} {ms rest : List Message} {rs}
    (h : (Phase.list is (foldAt m)).reply ms = some (rs, rest)) :
    (selectMessages (fun l => (Frame.foldBits 128 512 m l).length) (foldMessage m) is ms).mapM decodeFold =
      some (rs.map (·.cap)) := by
  simp only [← foldCount]
  refine Phase.selectMessages_eq _ _ _ _ ?_ h
  intro i xs r t a
  have e := Phase.readHead (Phase.readRight (Phase.reply_via a))
  rw [laneCount] at e
  exact congrArg (Option.map Prod.snd) e

def plainFolds {δ : Type} [Inhabited δ] (S : Constraints) (ms : List δ) :=
  let xs := ms.drop (Network.frontLengths S).length
  selectMessages (fun l => (Frame.foldBits 128 512 S.m l).length) (foldMessage S.m) (List.range (levelsAt S.m - 1))
    ((xs.drop 1).drop 1)

theorem plainFolds_eq {S : Constraints} {ms rest : List Message} {r}
    (h : (repetitionPhase numberCodec 128 digestCodec 512 S).reply ms = some (r, rest)) :
    (plainFolds S ms).mapM decodeFold = some (r.opening.folds.map (·.cap)) := by
  have a := Phase.reply_via (Phase.readRight (Phase.reply_via h))
  obtain ⟨_, e, -⟩ := Phase.reply_append
    (Phase.readRight (Phase.readRight (Phase.readRight (Phase.readRight a))))
  rw [frontCount] at e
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

def repetitionMessages {δ : Type} (count : Nat) (ms : List δ) (w : Fin 2) :=
  if w = 0 then ms.tail else ms.tail.drop count

def deferredMessage {δ : Type} [Inhabited δ] (count : Nat) (ms : List δ) (w : Fin 2) :=
  let xs := (ms.tail.drop count).drop count
  (if w = 0 then xs else xs.tail).headD default

theorem twiceMessages {S : Constraints} {p : Phase R C} {f : Format O}
    {ms rest : List Message} {x}
    (h : (twicePhase numberCodec 128 digestCodec 512 S p f).reply ms = some (x, rest))
    (w : Fin 2) :
    (digests).codec.decode (ms.headD []) = some x.1 ∧
    (∃ t, p.reply (repetitionMessages (sendCount p.turns) ms w) = some ((if w = 0 then x.2.2.1 else x.2.2.2.1), t)) ∧
    f.codec.decode (deferredMessage (sendCount p.turns) ms w) =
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

theorem messageAt_head (ms : List Message) (is : List Nat) :
    messageAt ms (is.headD default) = (is.map (messageAt ms)).headD default := by
  cases is <;> rfl

theorem foldSlots (ms : List Message) (m : Nat) (ls is : List Nat) :
    (selectMessages (fun l => (Frame.foldBits 128 512 m l).length) (foldMessage m) ls is).map (messageAt ms) =
      selectMessages (fun l => (Frame.foldBits 128 512 m l).length) (foldMessage m) ls (is.map (messageAt ms)) := by
  induction ls generalizing is with
  | nil => rfl
  | cons l ls ih =>
    simp only [selectMessages, List.map_cons, foldMessage, messageAt_head, ih, List.map_drop]

theorem plainSlots (ms : List Message) (S : Constraints) (is : List Nat) :
    (plainFolds S is).map (messageAt ms) = plainFolds S (is.map (messageAt ms)) := by
  simp only [plainFolds, foldSlots, List.map_drop]

def slots (ms : List Message) := List.range' 1 ms.length

theorem repetitionSlots (ms : List Message) (p : Nat) (w : Fin 2) :
    (repetitionMessages p (slots ms) w).map (messageAt ms) = repetitionMessages p ms w := by
  unfold repetitionMessages slots
  split <;> simp only [List.map_drop, List.map_tail, messageAt_slots]

theorem deferredSlot (ms : List Message) (p : Nat) (w : Fin 2) :
    messageAt ms (deferredMessage p (slots ms) w) = deferredMessage p ms w := by
  unfold deferredMessage slots
  dsimp only
  split <;> simp only [messageAt_head, List.map_drop, List.map_tail, messageAt_slots]

theorem messageAt_width (ms : List Message) (j : Nat) :
    (messageAt ms j).length ≤ messageWidth ms := by
  unfold messageAt
  cases j with
  | zero => exact Nat.zero_le _
  | succ j =>
    change (ms.getD j []).length ≤ _
    rw [List.getD_eq_getElem?_getD]
    by_cases h : j < ms.length
    · rw [List.getElem?_eq_getElem h, Option.getD_some]
      exact messageWidth_ge (List.getElem_mem h)
    · simp [List.getElem?_eq_none (Nat.le_of_not_gt h)]

def checkMessages (masked : Bool) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128)
    (ms : List Message) (indices : List Nat × Nat) :=
  fromTranscript (messageWidth ms) ms masked (levelChallenges sch challenges) indices.1 indices.2

theorem checkMessages_eq (masked : Bool) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128)
    (ms : List Message) (folds : List Nat) (reply : Nat) :
    checkMessages masked sch challenges ms (folds,reply) =
    (capValues masked (ms.headD []) (folds.map (messageAt ms))).any fun roots =>
      let levels := sch.zip (roots.zip ((requests (levelChallenges sch challenges)).map Prod.snd))
      if masked then
        ((Format.maskedReply numberCodec 128 digestCodec 512).codec.decode (messageAt ms reply)).any fun o =>
          opened sizedNode sizedLeaf 1536
            (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0) levels o.table
      else
        ((Format.queries digestCodec 512).codec.decode (messageAt ms reply)).any fun o =>
          opened sizedNode sizedLeaf 1536 (fun _ lv => 2^lv.lanes) levels o := by
  rw [checkMessages, fromTranscript_eq]
  have hr : (ms.headD []).length ≤ messageWidth ms := by
    cases ms with
    | nil => exact Nat.zero_le _
    | cons x xs => exact messageWidth_ge (List.mem_cons_self ..)
  have hf : ∀ m ∈ folds.map (messageAt ms), m.length ≤ messageWidth ms := by
    intro m hm
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hm
    exact messageAt_width ms i
  have eq := fieldTables_eq masked (levelChallenges sch challenges) _ _ _ hr hf
    (messageAt_width ms reply)
  dsimp only at eq
  rw [requests_schedule] at eq
  exact eq

def plainIndices (S : Constraints) (ms : List Message) (w : Fin 2) :=
  (plainFolds S (repetitionMessages (repetitionCount S) (slots ms) w), deferredMessage (repetitionCount S) (slots ms) w)

theorem checkPlainTables_eq {S : Constraints} {ms : List Message} {r}
    (h : (readSession numberCodec 128 digestCodec 512 S).all ms = some r)
    (w : Fin 2) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128) :
    checkMessages false sch challenges ms (plainIndices S ms w) =
      opened sizedNode sizedLeaf 1536 (fun _ lv => 2^lv.lanes)
        (sch.zip ((r.root :: (if w = 0 then r.first else r.second).opening.folds.map (·.cap)).zip ((requests (levelChallenges sch challenges)).map Prod.snd)))
        (if w = 0 then r.openings.1 else r.openings.2) := by
  unfold Replies.all at h
  split at h
  · rename_i y e
    cases h
    obtain ⟨a, ⟨_, b⟩, c⟩ := twiceMessages (Phase.reply_via e) w
    rw [plainIndices, ← repetitionCount_eq, checkMessages_eq, plainSlots, repetitionSlots, deferredSlot, plainCaps_eq a b]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [c]
    rfl
  · cases h

end Deployed
end Constructions.FlockTyped
