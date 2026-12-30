import Proofs.Constructions.FlockTyped.OpeningReads
import Proofs.Constructions.FlockTyped.OpeningFoldsMiss

/-! Level l's lane messages at any prover's run of the conversation: each is read at its move from the run with level
l's lane coins a draw (`laneMsg`), so it reads only the lane coins before it (`laneMsg_causal`), and where the run
reads it is the response's (`laneMsg_response`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ## Where a lane message is -/

section turns
variable (numberBits : Nat)

/-- The opening's moves before level l's lane message k: the lanes' before, its first coins and k rounds. -/
def laneMsgBefore (m l k : Nat) : List Move :=
  lanesBefore m numberBits l ++ .draw (2 * numberBits) :: rounds k (2 * numberBits)

theorem shape_laneMsg (m l k : Nat) (hl : l ≤ levelsAt m - 1) (hk : k < lanesAt m l - 1) :
    ∃ Ys, openingTurns m numberBits = laneMsgBefore numberBits m l k ++ .send :: Ys := by
  obtain ⟨Y, shape⟩ := shape_lanes m numberBits l hl
  refine ⟨.draw (2 * numberBits) :: rounds (lanesAt m l - 1 - k - 1) (2 * numberBits) ++ Y, ?_⟩
  rw [shape, laneTurns, rounds_split _ _ k hk, laneMsgBefore]
  simp

theorem sends_laneTurns (m l : Nat) : sendCount (laneTurns m l numberBits) = lanesAt m l - 1 := by
  have := sendCount_rounds (lanesAt m l - 1) (2 * numberBits)
  simp only [sendCount] at this ⊢
  rw [laneTurns, List.countP_cons, this]
  rfl

theorem sends_lanesBefore (m l : Nat) :
    sendsIn (lanesBefore m numberBits l) (lanesBefore m numberBits l).length = foldAt m l := by
  have lane := sends_laneTurns numberBits m
  simp only [sendCount] at lane
  unfold sendsIn
  rw [List.take_length, lanesBefore, List.countP_append, List.countP_flatMap]
  simp only [Function.comp_def, List.countP_append, lane]
  simp only [foldAt, foldTurns, closeTurns]
  rw [show (List.range l).map (foldSends m) = (List.range l).map fun i => (lanesAt m i - 1) + 4 from rfl,
    List.sum_map_add]
  simp [Move.isDraw]

theorem counts_laneMsg (m l k : Nat) :
    (laneMsgBefore numberBits m l k).length = (lanesBefore m numberBits l).length + 1 + 2 * k ∧
      sendsIn (laneMsgBefore numberBits m l k) (laneMsgBefore numberBits m l k).length = foldAt m l + k ∧
      drawCount (laneMsgBefore numberBits m l k) = drawCount (lanesBefore m numberBits l) + 1 + k := by
  have sr := sendCount_rounds k (2 * numberBits)
  simp only [sendCount] at sr
  have dr := drawCount_rounds k (2 * numberBits)
  have sb := sends_lanesBefore numberBits m l
  simp only [sendsIn, List.take_length] at sb
  refine ⟨by simp [laneMsgBefore, length_rounds]; omega, ?_, ?_⟩
  · simp only [laneMsgBefore, sendsIn, List.take_length, List.countP_append, List.countP_cons, sr, sb]
    simp [Move.isDraw]
  · simp only [laneMsgBefore, drawCount_append]
    simp only [drawCount] at dr ⊢
    rw [List.countP_cons, dr]
    simp [Move.isDraw]
    omega

/-- **A move of the opening in the session**: where the opening is Xs then a message of the prover's, repetition w's
    move after its front and Xs is the prover's, its message past the cap, the repetitions before, the front's and
    Xs's. -/
theorem opening_move (S : Constraints) (w : Fin 2) (Xs Ys : List Move)
    (shape : openingTurns S.m numberBits = Xs ++ .send :: Ys) :
    (sessionTurns S numberBits)[repetitionMove S numberBits w + (frontTurns S numberBits).length + Xs.length]? =
      some .send ∧ sendsIn (sessionTurns S numberBits)
        (repetitionMove S numberBits w + (frontTurns S numberBits).length + Xs.length) =
      1 + w.val * sendsIn (repetitionTurns S numberBits)
      (repetitionTurns S numberBits).length + sendsIn (frontTurns S numberBits) (frontTurns S numberBits).length +
        sendsIn Xs Xs.length := by
  obtain ⟨P, R, eq, len, -, sends⟩ := session_opening numberBits S w
  have whole : sessionTurns S numberBits = (P ++ frontTurns S numberBits ++ Xs) ++ .send :: (Ys ++ R) := by
    rw [eq, shape]; simp
  obtain ⟨a, b, -⟩ := send_after (P ++ frontTurns S numberBits ++ Xs) (Ys ++ R)
  have hT : repetitionMove S numberBits w + (frontTurns S numberBits).length + Xs.length =
      (P ++ frontTurns S numberBits ++ Xs).length := by simp [len, Nat.add_assoc]
  refine ⟨by rw [hT, whole]; exact a, ?_⟩
  rw [hT, whole, b, ← sends]
  simp only [sendsIn, List.take_length, List.countP_append]

/-! ## The opening's head at any prover's run -/

theorem send_index (ts : List Move) : ∀ (t j : Nat), j < sendsIn ts t →
    ∃ T < t, ts[T]? = some .send ∧ sendsIn ts T = j
  | 0, j, h => by simp [sendsIn] at h
  | t + 1, j, h => by
    rcases e : ts[t]? with _ | mv
    · have : sendsIn ts (t + 1) = sendsIn ts t := by
        simp only [sendsIn, List.take_add_one, e, Option.toList_none, List.append_nil]
      obtain ⟨T, hT, s, eq⟩ := send_index ts t j (this ▸ h)
      exact ⟨T, by omega, s, eq⟩
    · have step : sendsIn ts (t + 1) = sendsIn ts t + (if mv.isDraw then 0 else 1) := by
        simp only [sendsIn, List.take_add_one, e, Option.toList_some, List.countP_append, List.countP_singleton]
        cases mv.isDraw <;> rfl
      by_cases lt : j < sendsIn ts t
      · obtain ⟨T, hT, s, eq⟩ := send_index ts t j lt
        exact ⟨T, by omega, s, eq⟩
      · cases mv with
        | send => exact ⟨t, by omega, e, by simp [Move.isDraw] at step; omega⟩
        | draw b => simp [Move.isDraw] at step; omega

/-- **The sends before a move are fixed by the run's messages before it**: two responses read from runs that agree
    before move t were read from sends that agree on their first `sendsIn ts t`. -/
theorem sends_take (ts : List Move) (ms ms' : List (Option Message)) (sends sends' : List Message) (t : Nat)
    (same : ms.take t = ms'.take t)
    (hs : ∀ T, ts[T]? = some .send → (ms[T]?).join = sends[sendsIn ts T]?)
    (hs' : ∀ T, ts[T]? = some .send → (ms'[T]?).join = sends'[sendsIn ts T]?) :
    sends.take (sendsIn ts t) = sends'.take (sendsIn ts t) := by
  refine List.ext_getElem? fun j => ?_
  by_cases hj : j < sendsIn ts t
  · obtain ⟨T, hT, s, rfl⟩ := send_index ts t j hj
    rw [List.getElem?_take_of_lt hj, List.getElem?_take_of_lt hj, ← hs T s, ← hs' T s]
    have := congrArg (·[T]?) same
    simp only [List.getElem?_take_of_lt hT] at this
    rw [this]
  · rw [List.getElem?_take_eq_none (by omega), List.getElem?_take_eq_none (by omega)]

theorem sendsIn_le_length (ts : List Move) (t : Nat) : sendsIn ts t ≤ sendsIn ts ts.length := by
  simp only [sendsIn, List.take_length]
  exact (List.take_sublist t ts).countP_le

/-- The sends before repetition w's opening's moves Xs: the cap's, the repetitions' before, the front's and Xs's. -/
theorem opening_sends (S : Constraints) (w : Fin 2) (Xs Ys : List Move)
    (shape : openingTurns S.m numberBits = Xs ++ Ys) :
    sendsIn (sessionTurns S numberBits) (repetitionMove S numberBits w + (frontTurns S numberBits).length + Xs.length) =
      1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length +
        sendsIn (frontTurns S numberBits) (frontTurns S numberBits).length + sendsIn Xs Xs.length := by
  obtain ⟨P, R, eq, len, -, sends⟩ := session_opening numberBits S w
  have whole : sessionTurns S numberBits = (P ++ frontTurns S numberBits ++ Xs) ++ (Ys ++ R) := by
    rw [eq, shape]; simp
  have hT : repetitionMove S numberBits w + (frontTurns S numberBits).length + Xs.length =
      (P ++ frontTurns S numberBits ++ Xs).length := by simp [len, Nat.add_assoc]
  rw [hT, whole, ← sends]
  simp only [sendsIn, List.take_length, List.take_left', List.countP_append]

end turns

/-! ## Where the lane coins are drawn -/

section draws
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)
local notation "num" => Format.number coin numberBits

/-- The opening's draws before level l's lanes, of the coins p: its point, batch and levels below l. -/
def headDraws (oc : OpeningCoins E) (l : Nat) : List Message :=
  [(Format.count num oc.point.length).write oc.point, (num).write oc.batch] ++
    (oc.folds.take l).flatMap (foldDraws coin numberBits)

/-- **Level l's lane coins among the opening's draws**: past the draws before its lanes, which the lane coins do not
    change. Of the draws: the coins have the schedule's lengths. -/
theorem openingDraws_setLanes (S : Constraints) (l : Nat) (hl : l ≤ lastIndex S.m) (p : RepetitionCoins E S)
    (q : List (Wide E)) (fit : (setLanes S l p q).opening.Fit S) :
    ∃ B, openingDraws coin numberBits (setLanes S l p q).opening =
      headDraws coin numberBits p.opening l ++ (q.map (num).wide.write ++ B) ∧
      (headDraws coin numberBits p.opening l).length = drawCount (lanesBefore S.m numberBits l) := by
  have hl' : l ≤ levelsAt S.m - 1 := by simpa [lastIndex, length_schedule] using hl
  have folds := folds_lengths S _ fit
  have ff : (setLanes S l p q).opening.folds.length = levelsAt S.m - 1 := by
    simpa using congrArg List.length folds
  have len : (headDraws coin numberBits (setLanes S l p q).opening l).length =
      drawCount (lanesBefore S.m numberBits l) := by
    have ft := congrArg (List.take l) folds
    simp only [← List.map_take, List.take_range, Nat.min_eq_left hl'] at ft
    rw [drawCount_lanesBefore, headDraws, List.length_append, length_foldsDraws, ft]
    simp
  have hd : headDraws coin numberBits (setLanes S l p q).opening l = headDraws coin numberBits p.opening l := by
    unfold setLanes headDraws
    split_ifs
    · simp [List.take_set, List.set_eq_of_length_le (List.length_take_le l _)]
    · simp
  suffices key : ∃ B, openingDraws coin numberBits (setLanes S l p q).opening =
      headDraws coin numberBits p.opening l ++ (q.map (num).wide.write ++ B) by
    obtain ⟨B, hB⟩ := key
    exact ⟨B, hB, hd ▸ len⟩
  clear len hd
  by_cases h : l < lastIndex S.m
  · have ff' : p.opening.folds.length = levelsAt S.m - 1 := by simpa [setLanes, h] using ff
    have hlt : l < p.opening.folds.length := by simp only [lastIndex, length_schedule] at h; omega
    refine ⟨tailDraws coin numberBits (foldCoinsAt p.opening l).samples (foldCoinsAt p.opening l).query ++
      ((p.opening.folds.drop (l + 1)).flatMap (foldDraws coin numberBits) ++
        (p.opening.rounds.map (num).wide.write ++ queryDraws coin numberBits p.opening.query)), ?_⟩
    simp only [setLanes, h, ↓reduceIte, openingDraws, headDraws, List.set_eq_take_append_cons_drop, hlt,
      List.flatMap_append, List.flatMap_cons, foldDraws, List.append_assoc]
  · have ff' : p.opening.folds.length = levelsAt S.m - 1 := by simpa [setLanes, h] using ff
    have hll : p.opening.folds.length ≤ l := by simp only [lastIndex, length_schedule] at h hl; omega
    refine ⟨queryDraws coin numberBits p.opening.query, ?_⟩
    simp [setLanes, h, openingDraws, headDraws, List.take_of_length_le hll]

end draws

/-! ## The front's messages -/

section front
variable {E : Type} [Add E] [Mul E] [OfNat E 0] (coin : Codec E) (numberBits : Nat) {Digest : Type}
  (digest : Codec Digest) (digestBits : Nat)

omit [Add E] [Mul E] [OfNat E 0] in
theorem takes_readFront (S : Constraints) :
    Takes (readFront coin numberBits S : Replies (ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S))
      (sendsIn (frontTurns S numberBits) (frontTurns S numberBits).length) := by
  have h : Takes (readFront coin numberBits S : Replies (ZerocheckResponse E S × LincheckResponse E S ×
      RingSwitchResponse E S)) (1 + ((S.m - 6) * 1 + (1 + ((S.kLog - 6) * 1 + (1 + (S.claims * 1 + 0)))))) := by
    unfold readFront
    repeat takes_step
  have sr := fun n bits => sendCount_rounds n bits
  simp only [sendCount] at sr
  convert h using 1
  simp only [frontTurns, sendsIn, List.take_length, List.countP_append, sr]
  simp [Move.isDraw]
  omega

omit [Add E] [Mul E] [OfNat E 0] in
/-- **Where repetition w's opening is read**: past the cap, the repetitions before and its front. -/
theorem readSession_opening (S : Constraints) (sends : List Message) (m : SessionResponse Digest E E S)
    (h : (readSession coin numberBits digest digestBits S).all sends = some m)
    (len : sends.length = sendsIn (sessionTurns S numberBits) (sessionTurns S numberBits).length) (w : Fin 2) :
    ∃ rest, readOpening coin numberBits digest digestBits S.m
      (sends.drop (1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length +
        sendsIn (frontTurns S numberBits) (frontTurns S numberBits).length)) = some ((m.rep w).opening, rest) := by
  obtain ⟨rest, e⟩ := readSession_rep coin numberBits digest digestBits S sends m h len w
  unfold readRepetition at e
  obtain ⟨⟨z, l, rs⟩, ms', e₁, h₁⟩ := bind_reads e
  dsimp only at h₁
  obtain ⟨op, ms'', e₂, h₂⟩ := bind_reads h₁
  obtain ⟨hr, -⟩ := pure_reads h₂
  obtain ⟨-, rfl⟩ := takes_readFront coin numberBits S _ _ _ e₁
  rw [List.drop_drop] at e₂
  refine ⟨ms'', ?_⟩
  rw [← hr]
  convert e₂ using 3

end front

/-! ## Any prover's lane messages -/

section bridge
variable {E Digest : Type} [Field E]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
local notation "num" => Format.number coin numberBits
local notation "run" c => chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)

variable (w : Fin 2) (c₀ : SessionCoins E (constraints s)) (l : Nat) (p : RepetitionCoins E (constraints s))

/-- The coins c₀ with repetition w's p's, level l's lane coins q. -/
def lanesCoins (q : List (Wide E)) : SessionCoins E (constraints s) := c₀.put w (setLanes (constraints s) l p q)

/-- Repetition w's level-l lane message k's move. -/
def laneMsgMove (k : Nat) : Nat :=
  repetitionMove (constraints s) numberBits w + (frontTurns (constraints s) numberBits).length +
    (laneMsgBefore numberBits (constraints s).m l k).length

/-- **Level l's lane message k of any prover σ**, at lane coins q: read at its move, (0, 0) where it does not read. -/
def laneMsg (q : List (Wide E)) (k : Nat) : Said E :=
  readAt (num).said (0, 0) (laneMsgMove numberBits D commit constraints s w l k)
    (run (lanesCoins D commit constraints s w c₀ l p q))

/-- **A lane message at two coins agreeing before it**: at coins c, c' agreeing as `opening_order` asks, and on level
    l's lane coins to coin k, the message at lane message k's move is the same. -/
theorem laneMsg_order (hl : l ≤ lastIndex (constraints s).m) (k : Nat) (hk : k < lanesAt (constraints s).m l - 1)
    (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit (constraints s)) (q q' : List (Wide E))
    (rep : c.rep w = setLanes (constraints s) l p q) (rep' : c'.rep w = setLanes (constraints s) l p q')
    (fq : (setLanes (constraints s) l p q).opening.Fit (constraints s))
    (fq' : (setLanes (constraints s) l p q').opening.Fit (constraints s))
    (lq : k + 1 ≤ q.length) (lq' : k + 1 ≤ q'.length) (same : q.take (k + 1) = q'.take (k + 1)) :
    readAt (num).said (0, 0) (laneMsgMove numberBits D commit constraints s w l k) (run c) =
      readAt (num).said (0, 0) (laneMsgMove numberBits D commit constraints s w l k) (run c') := by
  have hl' : l ≤ levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨Ys, shape⟩ := shape_laneMsg numberBits _ l k hl' hk
  obtain ⟨-, -, dc⟩ := counts_laneMsg numberBits (constraints s).m l k
  obtain ⟨B, eB, lB⟩ := openingDraws_setLanes coin numberBits _ l hl p q fq
  obtain ⟨B', eB', -⟩ := openingDraws_setLanes coin numberBits _ l hl p q' fq'
  refine opening_order coin numberBits _ σ w (num).said (0, 0) _ Ys shape c c' pts first fit (by rw [rep]; exact fq)
    (by rw [rep']; exact fq') (by rw [rep, rep']; rfl) ?_
  rw [rep, rep', eB, eB', dc, ← lB, Nat.add_assoc, Nat.add_comm 1 k, List.take_length_add_append, List.take_length_add_append,
    List.take_append_of_le_length (by simpa using lq), List.take_append_of_le_length (by simpa using lq'),
    ← List.map_take, ← List.map_take, same]

/-- **Any prover's lane message reads only the lane coins before it.** Of the draws: the coins have the schedule's
    lengths, and at w = 1 the first repetition's opening coins. -/
theorem laneMsg_causal (hl : l ≤ lastIndex (constraints s).m) (k : Nat) (hk : k < lanesAt (constraints s).m l - 1)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (q q' : List (Wide E))
    (fq : (setLanes (constraints s) l p q).opening.Fit (constraints s))
    (fq' : (setLanes (constraints s) l p q').opening.Fit (constraints s))
    (lq : k + 1 ≤ q.length) (lq' : k + 1 ≤ q'.length) (same : q.take (k + 1) = q'.take (k + 1)) :
    laneMsg coin numberBits D commit constraints s σ w c₀ l p q k =
      laneMsg coin numberBits D commit constraints s σ w c₀ l p q' k :=
  laneMsg_order coin numberBits D commit constraints s σ w l p hl k hk _ _ (by rw [lanesCoins, lanesCoins, put_points,
    put_points]) (fun h => by rw [lanesCoins, lanesCoins, put_first _ _ _ h, put_first _ _ _ h])
    (fun h => by rw [lanesCoins, put_first _ _ _ h]; exact fit h) q q' (put_rep _ _ _) (put_rep _ _ _) fq fq' lq lq' same

/-- **Any prover's lane message, read**: where the run at c' reads, with c' agreeing with the lane coins q up to
    repetition w, its level-l lane message k is `laneMsg`'s at q. Of the draws: the coins have the schedule's lengths,
    and at w = 1 the first repetition's opening coins. -/
theorem laneMsg_response (hl : l ≤ lastIndex (constraints s).m) (k : Nat) (hk : k < lanesAt (constraints s).m l - 1)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (q : List (Wide E))
    (fq : (setLanes (constraints s) l p q).opening.Fit (constraints s)) (lq : k + 1 ≤ q.length)
    (c' : SessionCoins E (constraints s)) (agree : Agree w (lanesCoins D commit constraints s w c₀ l p q) c')
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c' = some m) :
    laneMsg coin numberBits D commit constraints s σ w c₀ l p q k =
      (laneMessages (constraints s) (m.rep w).opening l).getD k (0, 0) := by
  obtain ⟨pts, first, rep⟩ := agree_rep agree
  have hl' : l ≤ levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  rw [laneMsg, laneMsg_order coin numberBits D commit constraints s σ w l p hl k hk
    (lanesCoins D commit constraints s w c₀ l p q) c'
    ((put_points _ _ _).trans pts.symm) (fun h => (put_first _ _ _ h).trans (first h).symm) (fun h => by simpa [lanesCoins, put_first _ _ _ h] using fit h) q q
    (put_rep _ _ _) rep fq fq lq lq rfl]
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c' m hm
  obtain ⟨Ys, shape⟩ := shape_laneMsg numberBits _ l k hl' hk
  obtain ⟨-, sc, -⟩ := counts_laneMsg numberBits (constraints s).m l k
  obtain ⟨slot, hj⟩ := opening_move numberBits (constraints s) w _ Ys shape
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨folds, ⟨head, tail, rest₁, eh, ht⟩⟩ := readOpening_lanes coin numberBits digest digestBits _ _ _ _ ho
  unfold readAt
  rw [laneMsgMove, hs _ slot]
  simp only [List.drop_drop] at eh
  have read : ∀ (p₀ : Nat) (head : List (Said E)) (rest : List Message),
      listM (Replies.next (num).said) (lanesAt (constraints s).m l - 1) (sends.drop p₀) = some (head, rest) →
      ∀ A, A = p₀ + k → ((sends[A]?).bind (num).said.codec.decode).getD (0, 0) = head.getD k (0, 0) ∧
        k < head.length := fun p₀ head rest e A hA => by
    obtain ⟨-, lh, at_⟩ := listM_drop (num).said sends _ p₀ head rest e
    rw [hA, at_ k hk, List.getD_eq_getElem?_getD]
    exact ⟨rfl, by omega⟩
  by_cases last : l < lastIndex (constraints s).m
  · have hlt : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using last
    obtain ⟨rest₂, ef⟩ := folds l hlt
    obtain ⟨head', tail', rest₃, eh', ht'⟩ := readFold_head coin numberBits digest digestBits _ l _ _ _ ef
    simp only [List.drop_drop] at eh'
    have r₂ := (read _ head' rest₃ eh' _ rfl).2
    refine (read _ head' rest₃ eh' _ (by rw [hj, sc]; omega)).1.trans ?_
    have lm : laneMessages (constraints s) (m.rep w).opening l = (foldMessagesAt (m.rep w).opening l).rounds := by
      simp [laneMessages, last]
    rw [lm, foldMessagesAt, ht', List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
      List.getElem?_append_left r₂]
  · have hll : l = levelsAt (constraints s).m - 1 := by simp [lastIndex, length_schedule] at last hl; omega
    subst hll
    have r₂ := (read _ head rest₁ eh _ rfl).2
    refine (read _ head rest₁ eh _ (by rw [hj, sc]; omega)).1.trans ?_
    have lm : laneMessages (constraints s) (m.rep w).opening (levelsAt (constraints s).m - 1) = (m.rep w).opening.last := by
      simp [laneMessages, last]
    rw [lm, ht, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
      List.getElem?_append_left r₂]

omit [Field E] in
/-- **The opening's head is fixed by the coins before level l's lanes**, for any prover: at two coins agreeing as
    `lanes_coinsBefore` asks, the responses, where they read, have repetition w's value, first message and levels below
    l the same. Of the draws: repetition w's opening coins, and at w = 1 the first repetition's, have the schedule's
    lengths. -/
theorem head_fixed (hl : l ≤ lastIndex (constraints s).m) (c c' : SessionCoins E (constraints s))
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s))
    (fitW : (c.rep w).opening.Fit (constraints s)) (fitW' : (c'.rep w).opening.Fit (constraints s))
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds.take l = (c'.rep w).opening.folds.take l)
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (m.rep w).opening.value = (m'.rep w).opening.value ∧ (m.rep w).opening.first = (m'.rep w).opening.first ∧
      (m.rep w).opening.folds.take l = (m'.rep w).opening.folds.take l := by
  have hl' : l ≤ levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  have cb := lanes_coinsBefore coin numberBits _ w l hl c c' pts first fit fitW fitW' hz hlc hr point batch folds
  have msgs := messages_of_coinsBefore coin numberBits _ σ c c' _ cb
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨sends', hall', len', hs'⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c' m' hm'
  have take := sends_take _ _ _ sends sends' _ msgs hs hs'
  obtain ⟨Y, shape⟩ := shape_lanes (constraints s).m numberBits l hl'
  rw [lanesMove, opening_sends numberBits _ w _ _ shape, sends_lanesBefore] at take
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨rest', ho'⟩ := readSession_opening coin numberBits digest digestBits _ sends' m' hall' len' w
  have hl'' : l < levelsAt (constraints s).m := by
    have : 3 ≤ levelsAt (constraints s).m := by unfold levelsAt; split_ifs <;> omega
    omega
  obtain ⟨⟨r₁, e₁, -⟩, -⟩ := readOpening_head coin numberBits digest digestBits _ l hl'' _ _ _ ho
  obtain ⟨⟨r₂, e₂, -⟩, -⟩ := readOpening_head coin numberBits digest digestBits _ l hl'' _ _ _ ho'
  have same := (fixed_readHead coin numberBits digest digestBits (E := E) (Digest := Digest) _ l).2 _ _ _ _ _ _ e₁ e₂
    (by
      have := congrArg (List.drop (1 + w.val * sendsIn (repetitionTurns (constraints s) numberBits)
        (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
          (frontTurns (constraints s) numberBits).length)) take
      rw [List.drop_take, List.drop_take] at this
      simpa using this)
  simp only [Prod.mk.injEq] at same
  exact same

end bridge

end Constructions.FlockTyped
