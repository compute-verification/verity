module

public import Proofs.Constructions.FlockTyped.TableWiring
public import Proofs.Constructions.FlockTyped.SessionChecks

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

def selectMessages {α δ : Type} (count : α → Nat) (pick : α → List δ → δ) :
    List α → List δ → List δ
  | [], _ => []
  | i :: is, xs => pick i xs :: selectMessages count pick is (xs.drop (count i))

section
variable {α β R U : Type} {ms rest : List Message} {p : Format R Message}
  {q : Format U Message} {pack : R → U} {back : U → R} {a b : Nat}

/-- Reading a pair leaves exactly the suffix consumed by the right parser. -/
theorem Format.parsed_pair {z : R × U}
    (h : (p.pair q).parse ms = some (z, rest)) :
    ∃ t, p.parse ms = some (z.1,t) ∧ q.parse t = some (z.2,rest) := by
  rw [parse_pair] at h
  obtain ⟨x, t, e, h⟩ := bind_reads h
  obtain ⟨y, _, f, h⟩ := bind_reads h
  obtain ⟨rfl, rfl⟩ := pure_reads h
  exact ⟨t,e,f⟩

theorem Format.parsed_map {y : U} (h : (p.map pack back).parse ms = some (y,rest)) :
    ∃ x, p.parse ms = some (x,rest) ∧ pack x = y := by
  rw [parse_map] at h
  obtain ⟨x, _, e, h⟩ := bind_reads h
  obtain ⟨rfl, rfl⟩ := pure_reads h
  exact ⟨x,e,rfl⟩

theorem Takes.pair (left : Takes p.parse a) (right : Takes q.parse b) :
    Takes (p.pair q).parse (a + b) := by
  rw [Format.parse_pair]
  exact takes_bind left fun _ => by
    rw [← Nat.add_zero b]
    exact takes_bind right fun _ => takes_pure _

theorem Takes.frame (f : Format R) : Takes f.frame.parse 1 := takes_next f

theorem Takes.frames (f : Format R) (n : Nat) : Takes (f.frames n).parse n := by
  rw [Format.parse_frames]
  simpa only [Nat.mul_one] using takes_vectorM (takes_next f) n

/-- A successful parse consumes one reply per framing test, even on
messages that the encoder never produces. -/
theorem Replies.Checks.takes {r : Replies R} {tests : List Frame.Check}
    (h : Checks r tests) : Takes r tests.length := by
  intro ms x rest ok
  have pass : Frame.consume tests ms = some rest := by rw [← h,ok]; rfl
  clear h ok
  induction tests generalizing ms with
  | nil =>
    rw [Frame.consume,Option.some.injEq] at pass
    simp [pass]
  | cons t ts ih =>
    cases ms with
    | nil => cases pass
    | cons m ms =>
      rw [Frame.consume] at pass
      split at pass
      · simpa using ih ms pass
      · contradiction

theorem Takes.right (left : Takes p.parse a) {z : R × U}
    (h : (p.pair q).parse ms = some (z,rest)) :
    q.parse (ms.drop a) = some (z.2,rest) := by
  obtain ⟨_, e, t⟩ := Format.parsed_pair h
  obtain ⟨-, rfl⟩ := left _ _ _ e
  exact t

theorem Format.parsed_head {f : Format R} {z : R × U}
    (h : (f.frame.pair q).parse ms = some (z,rest)) :
    f.codec.decode (ms.headD []) = some z.1 := by
  obtain ⟨_, e, -⟩ := parsed_pair h
  obtain ⟨_, rfl, d⟩ := next_reads e
  exact d

theorem selectMessages_eq {p : α → Format R Message} {count : α → Nat}
    (size : ∀ i, Takes (p i).parse (count i)) (pick : α → List Message → Message)
    (decode : Message → Option β) (field : R → β)
    (one : ∀ i xs r t, (p i).parse xs = some (r, t) → decode (pick i xs) = some (field r))
    {is : List α} {rs : List R} (h : (Format.indexed is p).parse ms = some (rs, rest)) :
    (selectMessages count pick is ms).mapM decode = some (rs.map field) := by
  rw [Format.parse_indexed] at h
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
    obtain ⟨-, rfl⟩ := size i _ _ _ a
    simp [selectMessages, List.mapM_cons, one i _ _ _ a, ih b]
end

namespace Deployed

local notation "num" => Format.number numberCodec 128
local notation "digests" => Format.fixedList digestCodec 512
local notation "foldAt" => Format.fold num digests

def repetitionCount (S : Constraints) := (plainRepFrames S).tests.length

def foldMessage {δ : Type} [Inhabited δ] (m l : Nat) (ms : List δ) :=
  (ms.drop (lanesAt m l - 1)).headD default

def decodeFold (msg : Message) :=
  (((num).said.list.pair digests).codec.decode msg).map Prod.snd

theorem front_takes (S : Constraints) :
    Takes (Format.front num S).parse (Network.frontLengths S).length := by
  simpa only [front_tests,List.length_map] using (frontFrames S).correct.takes

theorem foldMessages_eq (m : Nat) {is : List Nat} {ms rest : List Message} {rs}
    (h : (Format.indexed is (foldAt m)).parse ms = some (rs, rest)) :
    (selectMessages (fun l => (foldFrames m l).tests.length) (foldMessage m) is ms).mapM decodeFold =
      some (rs.map (·.cap)) := by
  refine selectMessages_eq (fun i => (foldFrames m i).correct.takes) _ _ _ ?_ h
  intro i xs r t a
  dsimp only [Format.fold,Format.lanes] at a
  obtain ⟨_,b,rfl⟩ := Format.parsed_map a
  obtain ⟨_,c,-⟩ := Format.parsed_pair b
  have e := (Takes.frames _ _).right c
  obtain ⟨_,eq,d⟩ := next_reads e
  unfold foldMessage decodeFold
  rw [eq]
  exact congrArg (Option.map Prod.snd) d

def plainFolds {δ : Type} [Inhabited δ] (S : Constraints) (ms : List δ) :=
  let xs := ms.drop (Network.frontLengths S).length
  selectMessages (fun l => (foldFrames S.m l).tests.length) (foldMessage S.m) (List.range (levelsAt S.m - 1))
    ((xs.drop 1).drop 1)

theorem plainFolds_eq {S : Constraints} {ms rest : List Message} {r}
    (h : (Format.repetition numberCodec 128 digestCodec 512 S).parse ms = some (r, rest)) :
    (plainFolds S ms).mapM decodeFold = some (r.opening.folds.map (·.cap)) := by
  obtain ⟨⟨_,_⟩,a,rfl⟩ := Format.parsed_map h
  dsimp only [Format.opening] at a
  obtain ⟨_,b,rfl⟩ := Format.parsed_map ((front_takes S).right a)
  have c := (Takes.frame _).right ((Takes.frame _).right b)
  unfold Format.levels at c
  obtain ⟨_,e,-⟩ := Format.parsed_pair c
  exact foldMessages_eq S.m e

private theorem plainCaps_eq {msg : Message} {root}
    (initial : (digests).codec.decode msg = some root) (xs : List Message) :
    capValues false msg xs = (xs.mapM decodeFold).map (root :: ·) := by
  unfold decodeFold
  cases xs <;> simp [capValues, readCaps, initial, List.mapM_cons, Option.map_eq_bind, Option.bind_assoc]

variable {R O : Type}

def repetitionMessages {δ : Type} (count : Nat) (ms : List δ) (w : Fin 2) :=
  if w = 0 then ms.tail else ms.tail.drop count

/-- The table check reserves slot zero for the empty message. -/
def capSlots (S : Constraints) (w : Fin 2) : List Nat :=
  let frames := List.range' 1 (plainFraming S).tests.length
  plainFolds S (repetitionMessages (repetitionCount S) frames w)

/-- The number of replies before the corresponding commitment. -/
def capFrame (S : Constraints) (w : Fin 2) (i : Nat) : Nat :=
  (capSlots S w).getD i 0 - 1

private theorem selectMessages_at {α δ : Type} (count : α → Nat) (pick : α → List δ → δ)
    (is : List α) (xs : List δ) {i : Nat} {a : α} (h : is[i]? = some a) :
    (selectMessages count pick is xs)[i]? = some (pick a (xs.drop ((is.take i).map count).sum)) := by
  induction is generalizing i xs with
  | nil => simp at h
  | cons j is ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at h
      simp [selectMessages,h]
    | succ i =>
      rw [List.getElem?_cons_succ] at h
      rw [selectMessages,List.getElem?_cons_succ,ih _ h,List.drop_drop,
        List.take_succ_cons,List.map_cons,List.sum_cons]

theorem capFrame_eq (S : Constraints) (w : Fin 2) (i n : Nat) (hi : i < levelsAt S.m - 1)
    (hn : n < (plainFraming S).tests.length)
    (offset : n = 1 + w.val * repetitionCount S + (Network.frontLengths S).length +
      (2 + ((List.range i).flatMap fun j => (foldFrames S.m j).tests).length + (lanesAt S.m i - 1))) :
    capFrame S w i = n := by
  have rep (xs : List Nat) :
      repetitionMessages (repetitionCount S) xs w = xs.drop (1 + w.val * repetitionCount S) := by
    fin_cases w <;> simp [repetitionMessages,← List.drop_one,List.drop_drop]
  have valid : (List.range (levelsAt S.m - 1))[i]? = some i := by simp [hi]
  unfold capFrame capSlots plainFolds
  simp only [rep,List.getD_eq_getElem?_getD,selectMessages_at _ _ _ _ valid,Option.getD_some,
    List.take_range,Nat.min_eq_left hi.le,foldMessage,List.drop_drop,List.headD_eq_head?_getD,List.head?_drop]
  rw [List.length_flatMap] at offset
  rw [show 1 + w.val * repetitionCount S + (Network.frontLengths S).length + 1 + 1 +
      ((List.range i).map fun j => (foldFrames S.m j).tests.length).sum + (lanesAt S.m i - 1) = n by omega,
    List.getElem?_eq_getElem (by rw [List.length_range']; exact hn),List.getElem_range',Option.getD_some]
  omega

def deferredMessage {δ : Type} [Inhabited δ] (count : Nat) (ms : List δ) (w : Fin 2) :=
  let xs := (ms.tail.drop count).drop count
  (if w = 0 then xs else xs.tail).headD default

/-- Each repetition uses the same root and its own deferred opening. -/
theorem twiceMessages {p : Format R Message} {f : Format O} {count : Nat}
    (size : Takes p.parse count)
    {ms rest : List Message} {x}
    (h : (Format.twice digests p f).parse ms = some (x, rest))
    (w : Fin 2) :
    (digests).codec.decode (ms.headD []) = some x.1 ∧
    (∃ t, p.parse (repetitionMessages count ms w) = some ((if w = 0 then x.2.1 else x.2.2.1), t)) ∧
    f.codec.decode (deferredMessage count ms w) =
      some (if w = 0 then x.2.2.2.1 else x.2.2.2.2) := by
  refine ⟨Format.parsed_head h, ?_⟩
  obtain ⟨_, a, b⟩ := Format.parsed_pair h
  obtain ⟨_, rfl, -⟩ := next_reads a
  obtain ⟨_, d, b⟩ := Format.parsed_pair b
  obtain ⟨-, rfl⟩ := size _ _ _ d
  obtain ⟨_, e, b⟩ := Format.parsed_pair b
  obtain ⟨-, rfl⟩ := size _ _ _ e
  obtain ⟨_, g, j⟩ := Format.parsed_pair b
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
    (selectMessages (fun l => (foldFrames m l).tests.length) (foldMessage m) ls is).map (messageAt ms) =
      selectMessages (fun l => (foldFrames m l).tests.length) (foldMessage m) ls (is.map (messageAt ms)) := by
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

/-- The table checker reads exactly the initial commitment, the fold
commitments and the final opening selected by the parser. -/
theorem plainIndices_spec {S : Constraints} {ms : List Message} {r}
    (h : Replies.all (Format.session numberCodec 128 digestCodec 512 S).parse ms = some r)
    (w : Fin 2) :
    ms.length = (plainFraming S).tests.length ∧
    (digests).codec.decode (ms.headD []) = some r.root ∧
    ((capSlots S w).map (messageAt ms)).mapM decodeFold =
      some ((if w = 0 then r.first else r.second).opening.folds.map (·.cap)) ∧
    (Format.queries digestCodec 512).codec.decode (deferredMessage (repetitionCount S) ms w) =
      some (if w = 0 then r.openings.1 else r.openings.2) := by
  unfold Replies.all at h
  split at h
  · rename_i y e
    cases h
    obtain ⟨le, rest⟩ := (plainFraming S).correct.takes _ _ _ e
    have len := Nat.le_antisymm (List.drop_eq_nil_iff.mp rest.symm) le
    dsimp only [Format.session] at e
    obtain ⟨_,read,rfl⟩ := Format.parsed_map e
    obtain ⟨a, ⟨_, b⟩, c⟩ := twiceMessages (count := repetitionCount S) (plainRepFrames S).correct.takes read w
    refine ⟨len, a, ?_, c⟩
    unfold capSlots
    rw [← len, plainSlots]
    change (plainFolds S ((repetitionMessages _ (slots ms) w).map (messageAt ms))).mapM _ = _
    rw [repetitionSlots]
    exact plainFolds_eq b
  · cases h

theorem checkPlainTables_eq {S : Constraints} {ms : List Message} {r}
    (h : Replies.all (Format.session numberCodec 128 digestCodec 512 S).parse ms = some r)
    (w : Fin 2) (sch : List Level) (challenges : OpeningCoins _root_.Flock.F128) :
    checkMessages false sch challenges ms (plainIndices S ms w) =
      opened sizedNode sizedLeaf 1536 (fun _ lv => 2^lv.lanes)
        (sch.zip ((r.root :: (if w = 0 then r.first else r.second).opening.folds.map (·.cap)).zip ((requests (levelChallenges sch challenges)).map Prod.snd)))
        (if w = 0 then r.openings.1 else r.openings.2) := by
  obtain ⟨len,root,folds,last⟩ := plainIndices_spec h w
  have slots_eq : (plainIndices S ms w).1 = capSlots S w := by
    simp only [plainIndices, capSlots, slots, len]
  rw [checkMessages_eq,slots_eq,plainCaps_eq root,folds]
  simp only [plainIndices, deferredSlot, Bool.false_eq_true, ↓reduceIte, last]
  rfl

end Deployed
end Constructions.FlockTyped
