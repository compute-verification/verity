import Proofs.Constructions.FlockTyped.OpeningLanesSum
import Proofs.Constructions.FlockTyped.OpeningSamplesCount

/-! Level l's samples at any prover's run of the conversation: with the level's sample coins a draw (`setSamples`),
the coins before the next table's first point are the same at every draw (`samples_coinsBefore`), so are the claim
after the lanes and the word above; the value sent at each point is read at its move (`sampleMsg`), so it reads only
the sample coins before it (`sampleMsg_causal`), and where the run reads it is the response's (`sampleMsg_response`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ## Where a sample's value is -/

section turns
variable (numberBits : Nat)

/-- The opening's moves before level l's close: the lanes' before, and its lanes. -/
def closeBefore (m l : Nat) : List Move := lanesBefore m numberBits l ++ laneTurns m l numberBits

theorem shape_close (m l : Nat) (hl : l < levelsAt m - 1) :
    ∃ Y, openingTurns m numberBits = closeBefore numberBits m l ++ (foldTurns m l numberBits ++ Y) := by
  obtain ⟨k, hk⟩ : ∃ k, levelsAt m - 1 = l + (k + 1) := ⟨levelsAt m - 1 - l - 1, by omega⟩
  refine ⟨((List.range k).map (l + 1 + ·)).flatMap
      (fun l' => laneTurns m l' numberBits ++ foldTurns m l' numberBits) ++
        (laneTurns m (l + 1 + k) numberBits ++ lastTurns m numberBits), ?_⟩
  rw [openingTurns, hk, show l + (k + 1) = l + 1 + k by omega, List.range_add, List.range_succ, List.flatMap_append]
  simp [closeBefore, lanesBefore, Nat.add_assoc]

/-- The opening's moves before the value at level l's sample point k (k < 2): the close's before, its message, and
    the sample coins before it. -/
def sampleBefore (m l k : Nat) : List Move := closeBefore numberBits m l ++ (foldTurns m l numberBits).take (2 + 3 * k)

theorem shape_sample (m l k : Nat) (hl : l < levelsAt m - 1) (hk : k < 2) :
    ∃ Ys, openingTurns m numberBits = sampleBefore numberBits m l k ++ .send :: Ys := by
  obtain ⟨Y, shape⟩ := shape_close numberBits m l hl
  refine ⟨(foldTurns m l numberBits).drop (3 + 3 * k) ++ Y, ?_⟩
  rw [shape, sampleBefore, List.append_assoc]
  congr 1
  rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl <;> simp [foldTurns, closeTurns]

theorem counts_sample (m l k : Nat) (hk : k < 2) :
    (sampleBefore numberBits m l k).length = (closeBefore numberBits m l).length + (2 + 3 * k) ∧
      sendsIn (sampleBefore numberBits m l k) (sampleBefore numberBits m l k).length =
        foldAt m l + (lanesAt m l - 1) + 1 + k ∧
      drawCount (sampleBefore numberBits m l k) =
        drawCount (lanesBefore m numberBits l) + lanesAt m l + (1 + 2 * k) := by
  have sl := sends_lanesBefore numberBits m l
  have st := sends_laneTurns numberBits m l
  have dl : drawCount (laneTurns m l numberBits) = lanesAt m l := by
    simp only [laneTurns]
    rw [show (Move.draw (2 * numberBits) :: rounds (lanesAt m l - 1) (2 * numberBits)) =
      [Move.draw (2 * numberBits)] ++ rounds (lanesAt m l - 1) (2 * numberBits) from rfl, drawCount_append,
      drawCount_rounds]
    have := lanesAt_pos m l
    simp [drawCount, Move.isDraw, List.countP_cons]; omega
  simp only [sendsIn, List.take_length, sendCount] at sl st ⊢
  rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl
  all_goals
    refine ⟨by simp [sampleBefore, foldTurns, closeTurns], ?_, ?_⟩
    · rw [sampleBefore, closeBefore, List.countP_append, List.countP_append, sl, st]
      simp [foldTurns, closeTurns, Move.isDraw]
    · rw [sampleBefore, closeBefore, drawCount_append, drawCount_append, dl]
      simp [foldTurns, closeTurns, drawCount, Move.isDraw, List.countP_cons]

end turns

/-! ## Where the sample coins are drawn -/

section draws
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)
local notation "num" => Format.number coin numberBits

/-- The draws of a level's sample coins. -/
def sampleDrawsOf (ss : List (List E × E)) : List Message :=
  ss.flatMap fun (z, β) => [(Format.count num z.length).write z, (num).write β]

/-- **Repetition coins with level l's sample coins ss**, l below the last. -/
def setSamples (S : Constraints) (l : Nat) (rc : RepetitionCoins E S) (ss : List (List E × E)) : RepetitionCoins E S :=
  { rc with opening := { rc.opening with
      folds := rc.opening.folds.set l { foldCoinsAt rc.opening l with samples := ss } } }

theorem setSamples_before (S : Constraints) (l : Nat) (rc : RepetitionCoins E S) (ss : List (List E × E)) :
    let rc' := setSamples S l rc ss
    rc'.zerocheck = rc.zerocheck ∧ rc'.lincheck = rc.lincheck ∧ rc'.ringSwitch = rc.ringSwitch ∧
      rc'.opening.point = rc.opening.point ∧ rc'.opening.batch = rc.opening.batch ∧
        rc'.opening.folds.take l = rc.opening.folds.take l := by
  simp [setSamples, List.take_set, List.set_eq_of_length_le (List.length_take_le l _)]

theorem foldCoinsAt_setSamples (S : Constraints) (l : Nat) (rc : RepetitionCoins E S) (ss : List (List E × E))
    (hl : l < rc.opening.folds.length) :
    foldCoinsAt (setSamples S l rc ss).opening l = { foldCoinsAt rc.opening l with samples := ss } := by
  simp [setSamples, foldCoinsAt, List.getD_eq_getElem?_getD, hl]

/-- **Level l's sample coins among the opening's draws**: past the draws before its lanes and its lane coins, which
    the sample coins do not change, and before draws they do not change either. -/
theorem openingDraws_setSamples (S : Constraints) (l : Nat) (p : RepetitionCoins E S)
    (hlt : l < p.opening.folds.length) : ∃ B, ∀ ss : List (List E × E),
      openingDraws coin numberBits (setSamples S l p ss).opening =
        headDraws coin numberBits p.opening l ++ ((foldCoinsAt p.opening l).rounds.map (num).wide.write ++
            (sampleDrawsOf coin numberBits ss ++ B)) :=
  ⟨queryDraws coin numberBits (foldCoinsAt p.opening l).query ++
    ((p.opening.folds.drop (l + 1)).flatMap (foldDraws coin numberBits) ++
      (p.opening.rounds.map (num).wide.write ++ queryDraws coin numberBits p.opening.query)), fun ss => by
    simp only [setSamples, openingDraws, headDraws, List.set_eq_take_append_cons_drop, hlt, ↓reduceIte,
      List.flatMap_append, List.flatMap_cons, foldDraws, tailDraws, List.append_assoc, foldCoinsAt, sampleDrawsOf,
      List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt, Option.getD_some]⟩

/-- At coins of the schedule's lengths, the draws before level l's lanes are as many as their moves' draws, and its
    lane coins number its lanes. -/
theorem setSamples_lengths (S : Constraints) (l : Nat) (hl : l < lastIndex S.m) (p : RepetitionCoins E S)
    (ss : List (List E × E)) (fit : (setSamples S l p ss).opening.Fit S) :
    l < p.opening.folds.length ∧
      (headDraws coin numberBits p.opening l).length = drawCount (lanesBefore S.m numberBits l) ∧
      (foldCoinsAt p.opening l).rounds.length = lanesAt S.m l := by
  have hl' : l < levelsAt S.m - 1 := by simpa [lastIndex, length_schedule] using hl
  have folds := folds_lengths S _ fit
  have ff : (setSamples S l p ss).opening.folds.length = levelsAt S.m - 1 := by
    simpa using congrArg List.length folds
  have hlt : l < p.opening.folds.length := by simp only [setSamples, List.length_set] at ff; omega
  have hd : headDraws coin numberBits (setSamples S l p ss).opening l = headDraws coin numberBits p.opening l := by
    simp [setSamples, headDraws, List.take_set, List.set_eq_of_length_le (List.length_take_le l _)]
  refine ⟨hlt, ?_, ?_⟩
  · rw [← hd]
    have ft := congrArg (List.take l) folds
    simp only [← List.map_take, List.take_range, Nat.min_eq_left hl'.le] at ft
    rw [drawCount_lanesBefore, headDraws, List.length_append, length_foldsDraws, ft]
    simp
  · have h := (fit.2.2.1 l (by omega)).1
    simp only [setSamples, List.get_eq_getElem, List.getElem_set_self] at h
    rw [lanesAt, ← schedule_getD S.m l (by omega)]
    exact h

end draws

/-! ## A level's lanes and samples, read -/

section reads
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
  (digestBits : Nat)
local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

/-- A level's lane messages, read: the first `lanesAt − 1`, then the close's. -/
def readLanes (m l : Nat) : Replies (List (Said E)) := do
  let head ← listM (Replies.next (num).said) (lanesAt m l - 1)
  let (tail, _) ← Replies.next ((Format.list (num).said).pair (Format.list dig))
  pure (head ++ tail)

omit [OfNat E 0] in
theorem fixed_readLanes (m l : Nat) :
    Fixed (readLanes coin numberBits digest digestBits m l : Replies (List (Said E))) (lanesAt m l) := by
  have h : Fixed (readLanes coin numberBits digest digestBits m l : Replies (List (Said E)))
      ((lanesAt m l - 1) * 1 + (1 + 0)) := by
    unfold readLanes
    refine fixed_bind (fixed_listM (fixed_next _) _) fun head => fixed_bind (fixed_next _) fun tc => ?_
    rcases tc with ⟨tail, cap⟩
    exact fixed_pure _
  have := lanesAt_pos m l
  simpa [show lanesAt m l - 1 + 1 = lanesAt m l by omega] using h

omit [OfNat E 0] in
/-- **A level's lanes and samples, read**: its lane messages are `readLanes`'s, and its two samples are the two
    messages after them. -/
theorem readFold_lanes (m l : Nat) (ms rest : List Message) (f : Fold Digest E)
    (h : readFold coin numberBits digest digestBits m l ms = some (f, rest)) :
    (∃ rest', readLanes coin numberBits digest digestBits m l ms = some (f.rounds, rest')) ∧
      ∃ s₀ s₁, f.samples = [s₀, s₁] ∧ (ms[lanesAt m l]?).bind ((num).pair (num).said).codec.decode = some s₀ ∧
        (ms[lanesAt m l + 1]?).bind ((num).pair (num).said).codec.decode = some s₁ := by
  have pos := lanesAt_pos m l
  unfold readFold at h
  obtain ⟨head, ms₁, e₁, h₁⟩ := bind_reads h
  obtain ⟨tc, ms₂, e₂, h₂⟩ := bind_reads h₁
  obtain ⟨s₀, ms₃, e₃, h₃⟩ := bind_reads h₂
  obtain ⟨s₁, ms₄, e₄, h₄⟩ := bind_reads h₃
  obtain ⟨_, ms₅, -, h₅⟩ := bind_reads h₄
  obtain ⟨rfl, -⟩ := pure_reads h₅
  obtain ⟨r₁, -, -⟩ := listM_drop (num).said ms _ 0 head ms₁ (by simpa using e₁)
  simp only [Nat.zero_add] at r₁
  subst r₁
  obtain ⟨r₂, -⟩ := next_drop e₂
  subst r₂
  obtain ⟨r₃, d₃⟩ := next_drop e₃
  subst r₃
  obtain ⟨-, d₄⟩ := next_drop e₄
  refine ⟨⟨ms.drop (lanesAt m l - 1 + 1), ?_⟩, s₀, s₁, rfl, ?_, ?_⟩
  · unfold readLanes
    rw [bind_of_reads (by simpa using e₁), bind_of_reads e₂]
    rfl
  · rwa [show lanesAt m l - 1 + 1 = lanesAt m l by omega] at d₃
  · rwa [show lanesAt m l - 1 + 1 + 1 = lanesAt m l + 1 by omega] at d₄

end reads

/-! ## Any prover's samples -/

section bridge
variable {E Digest : Type} [Field E]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
local notation "num" => Format.number coin numberBits
local notation "run" c => chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)

variable (w : Fin 2) (c₀ : SessionCoins E (constraints s)) (l : Nat) (p : RepetitionCoins E (constraints s))

/-- The coins c₀ with repetition w's p's, level l's sample coins ss. -/
def samplesCoins (ss : List (List E × E)) : SessionCoins E (constraints s) :=
  c₀.put w (setSamples (constraints s) l p ss)

/-- Repetition w's move of the value at level l's sample point k. -/
def sampleMove (k : Nat) : Nat :=
  repetitionMove (constraints s) numberBits w + (frontTurns (constraints s) numberBits).length +
    (sampleBefore numberBits (constraints s).m l k).length

/-- **The value at level l's sample point k of any prover σ**, at sample coins ss: read at its move with its
    message, (0, (0, 0)) where it does not read. -/
def sampleMsg (ss : List (List E × E)) (k : Nat) : E × Said E :=
  readAt ((num).pair (num).said) (0, (0, 0)) (sampleMove numberBits D commit constraints s w l k)
    (run (samplesCoins D commit constraints s w c₀ l p ss))

/-- **A sample's value at two coins agreeing before it**: at coins c, c' agreeing as `opening_order` asks, whose
    level-l sample coins' draws agree to the point k, the message at the value's move is the same. -/
theorem sampleMsg_order (hl : l < lastIndex (constraints s).m) (k : Nat) (hk : k < 2)
    (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit (constraints s)) (ss ss' : List (List E × E))
    (rep : c.rep w = setSamples (constraints s) l p ss) (rep' : c'.rep w = setSamples (constraints s) l p ss')
    (fs : (setSamples (constraints s) l p ss).opening.Fit (constraints s))
    (fs' : (setSamples (constraints s) l p ss').opening.Fit (constraints s))
    (ls : 1 + 2 * k ≤ (sampleDrawsOf coin numberBits ss).length)
    (ls' : 1 + 2 * k ≤ (sampleDrawsOf coin numberBits ss').length)
    (same : (sampleDrawsOf coin numberBits ss).take (1 + 2 * k) =
      (sampleDrawsOf coin numberBits ss').take (1 + 2 * k)) :
    readAt ((num).pair (num).said) (0, (0, 0)) (sampleMove numberBits D commit constraints s w l k) (run c) =
      readAt ((num).pair (num).said) (0, (0, 0)) (sampleMove numberBits D commit constraints s w l k) (run c') := by
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨Ys, shape⟩ := shape_sample numberBits _ l k hl' hk
  obtain ⟨-, -, dc⟩ := counts_sample numberBits (constraints s).m l k hk
  obtain ⟨hlt, lH, lR⟩ := setSamples_lengths coin numberBits _ l hl p ss fs
  obtain ⟨B, eB⟩ := openingDraws_setSamples coin numberBits _ l p hlt
  refine opening_order coin numberBits _ σ w ((num).pair (num).said) (0, (0, 0)) _ Ys shape c c' pts first fit
    (by rw [rep]; exact fs) (by rw [rep']; exact fs') (by rw [rep, rep']; rfl) ?_
  rw [rep, rep', eB ss, eB ss', dc, ← lH, ← lR, Nat.add_assoc, List.take_length_add_append,
    List.take_length_add_append, ← List.length_map (f := (num).wide.write), List.take_length_add_append,
    List.take_length_add_append]
  rw [List.take_append_of_le_length ls, List.take_append_of_le_length ls']
  exact congrArg _ (congrArg _ same)

theorem closeBefore_length (m l : Nat) : (closeBefore numberBits m l).length = closeInOpening m numberBits l := by
  simp only [closeBefore, lanesBefore, closeInOpening, List.length_append, List.length_flatMap, List.length_cons,
    List.length_nil]

/-- **The coins before level l's samples**: at coins c, c' whose repetition w is p's but for level l's sample coins,
    agreeing on the link points and, at w = 1, on the first repetition, the coins before the next table's first point
    are the same. Of the draws: the coins have the schedule's lengths. -/
theorem samples_coinsBefore (hl : l < lastIndex (constraints s).m) (c c' : SessionCoins E (constraints s))
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit (constraints s)) (ss ss' : List (List E × E))
    (rep : c.rep w = setSamples (constraints s) l p ss) (rep' : c'.rep w = setSamples (constraints s) l p ss')
    (fs : (setSamples (constraints s) l p ss).opening.Fit (constraints s))
    (fs' : (setSamples (constraints s) l p ss').opening.Fit (constraints s)) :
    coinsBefore coin numberBits c (closeMove (constraints s) numberBits w l + 1) =
      coinsBefore coin numberBits c' (closeMove (constraints s) numberBits w l + 1) := by
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨Y, shape⟩ := shape_close numberBits _ l hl'
  have shape' : openingTurns (constraints s).m numberBits = (closeBefore numberBits (constraints s).m l ++ [.send]) ++
      ((foldTurns (constraints s).m l numberBits).drop 1 ++ Y) := by
    rw [shape]; simp [foldTurns, closeTurns]
  obtain ⟨hlt, lH, lR⟩ := setSamples_lengths coin numberBits _ l hl p ss fs
  obtain ⟨B, eB⟩ := openingDraws_setSamples coin numberBits _ l p hlt
  have dl : drawCount (closeBefore numberBits (constraints s).m l ++ [.send]) =
      drawCount (lanesBefore (constraints s).m numberBits l) + lanesAt (constraints s).m l := by
    obtain ⟨-, -, dc⟩ := counts_sample numberBits (constraints s).m l 0 (by omega)
    simp only [sampleBefore, drawCount_append] at dc
    simp only [drawCount_append]
    simp [foldTurns, closeTurns, drawCount, Move.isDraw] at dc ⊢
    omega
  have h := opening_coinsBefore coin numberBits _ w _ _ shape' c c' pts first fit (by rw [rep]; exact fs)
    (by rw [rep']; exact fs') (by rw [rep, rep']; rfl) (by
      rw [rep, rep', eB ss, eB ss', dl, ← lH, ← lR, List.take_length_add_append, List.take_length_add_append,
        ← List.length_map (f := (num).wide.write), List.take_left, List.take_left])
  rw [List.length_append, closeBefore_length, List.length_singleton, ← Nat.add_assoc] at h
  exact h

/-- **Level l's lane messages are fixed by the coins before its samples**, for any prover: at coins as
    `samples_coinsBefore` takes, the responses, where they read, have the same lane messages at level l. -/
theorem lanes_fixed (hl : l < lastIndex (constraints s).m) (c c' : SessionCoins E (constraints s))
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit (constraints s)) (ss ss' : List (List E × E))
    (rep : c.rep w = setSamples (constraints s) l p ss) (rep' : c'.rep w = setSamples (constraints s) l p ss')
    (fs : (setSamples (constraints s) l p ss).opening.Fit (constraints s))
    (fs' : (setSamples (constraints s) l p ss').opening.Fit (constraints s))
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (foldMessagesAt (m.rep w).opening l).rounds = (foldMessagesAt (m'.rep w).opening l).rounds := by
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  have cb := samples_coinsBefore coin numberBits D commit constraints s w l p hl c c' pts first fit ss ss' rep rep'
    fs fs'
  have msgs := messages_of_coinsBefore coin numberBits _ σ c c' _ cb
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨sends', hall', len', hs'⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c' m'
    hm'
  have take := sends_take _ _ _ sends sends' _ msgs hs hs'
  obtain ⟨Y, shape⟩ := shape_close numberBits _ l hl'
  have shape' : openingTurns (constraints s).m numberBits = (closeBefore numberBits (constraints s).m l ++ [.send]) ++
      ((foldTurns (constraints s).m l numberBits).drop 1 ++ Y) := by
    rw [shape]; simp [foldTurns, closeTurns]
  have sc : sendsIn (closeBefore numberBits (constraints s).m l ++ [Move.send])
      (closeBefore numberBits (constraints s).m l ++ [Move.send]).length = foldAt (constraints s).m l +
        lanesAt (constraints s).m l := by
    have sl := sends_lanesBefore numberBits (constraints s).m l
    have st := sends_laneTurns numberBits (constraints s).m l
    have := lanesAt_pos (constraints s).m l
    simp only [sendsIn, List.take_length, sendCount] at sl st ⊢
    rw [closeBefore, List.countP_append, List.countP_append, sl, st]
    simp [Move.isDraw]; omega
  have tm : closeMove (constraints s) numberBits w l + 1 = repetitionMove (constraints s) numberBits w +
      (frontTurns (constraints s) numberBits).length +
        (closeBefore numberBits (constraints s).m l ++ [Move.send]).length := by
    rw [List.length_append, closeBefore_length, closeMove]; simp; omega
  rw [tm, opening_sends numberBits _ w _ _ shape', sc] at take
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨rest', ho'⟩ := readSession_opening coin numberBits digest digestBits _ sends' m' hall' len' w
  obtain ⟨r₁, e₁⟩ := (readOpening_lanes coin numberBits digest digestBits _ _ _ _ ho).1 l hl'
  obtain ⟨r₂, e₂⟩ := (readOpening_lanes coin numberBits digest digestBits _ _ _ _ ho').1 l hl'
  obtain ⟨⟨q₁, f₁⟩, -⟩ := readFold_lanes coin numberBits digest digestBits _ l _ _ _ e₁
  obtain ⟨⟨q₂, f₂⟩, -⟩ := readFold_lanes coin numberBits digest digestBits _ l _ _ _ e₂
  refine (fixed_readLanes coin numberBits digest digestBits (E := E) (Digest := Digest) _ l).2 _ _ _ _ _ _ f₁ f₂ ?_
  have := congrArg (List.drop (1 + w.val * sendsIn (repetitionTurns (constraints s) numberBits)
    (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
      (frontTurns (constraints s) numberBits).length + foldAt (constraints s).m l)) take
  rw [List.drop_take, List.drop_take, Nat.add_sub_add_left, Nat.add_sub_cancel_left] at this
  simpa [List.drop_drop, Nat.add_assoc] using this

/-- **Any prover's sample values, read**: where the run at c' reads, with c' agreeing with the sample coins ss up to
    repetition w, its level-l sample k (value and message) is `sampleMsg`'s at ss, and there are two. Of the draws:
    the coins have the schedule's lengths, and at w = 1 the first repetition's opening coins. -/
theorem sampleMsg_response (hl : l < lastIndex (constraints s).m) (k : Nat) (hk : k < 2)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (ss : List (List E × E))
    (fs : (setSamples (constraints s) l p ss).opening.Fit (constraints s))
    (ls : 1 + 2 * k ≤ (sampleDrawsOf coin numberBits ss).length)
    (c' : SessionCoins E (constraints s)) (agree : Agree w (samplesCoins D commit constraints s w c₀ l p ss) c')
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c' = some m) :
    sampleMsg coin numberBits D commit constraints s σ w c₀ l p ss k =
      (foldMessagesAt (m.rep w).opening l).samples.getD k (0, (0, 0)) ∧
      (foldMessagesAt (m.rep w).opening l).samples.length = 2 := by
  obtain ⟨pts, first, rep⟩ := agree_rep agree
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  rw [sampleMsg, sampleMsg_order coin numberBits D commit constraints s σ w l p hl k hk
    (samplesCoins D commit constraints s w c₀ l p ss) c' ((put_points _ _ _).trans pts.symm)
    (fun h => (put_first _ _ _ h).trans (first h).symm)
    (fun h => by simpa [samplesCoins, put_first _ _ _ h] using fit h) ss ss (put_rep _ _ _) rep fs fs ls ls rfl]
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c' m hm
  obtain ⟨Ys, shape⟩ := shape_sample numberBits _ l k hl' hk
  obtain ⟨-, sc, -⟩ := counts_sample numberBits (constraints s).m l k hk
  obtain ⟨slot, hj⟩ := opening_move numberBits (constraints s) w _ Ys shape
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨r₁, e₁⟩ := (readOpening_lanes coin numberBits digest digestBits _ _ _ _ ho).1 l hl'
  obtain ⟨-, s₀, s₁, hsm, d₀, d₁⟩ := readFold_lanes coin numberBits digest digestBits _ l _ _ _ e₁
  have pos := lanesAt_pos (constraints s).m l
  unfold readAt
  rw [sampleMove, hs _ slot, hj, sc]
  simp only [List.getElem?_drop] at d₀ d₁
  refine ⟨?_, by rw [foldMessagesAt, hsm]; rfl⟩
  rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl
  · rw [show 1 + ↑w * sendsIn (repetitionTurns (constraints s) numberBits)
        (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
          (frontTurns (constraints s) numberBits).length + (foldAt (constraints s).m l +
            (lanesAt (constraints s).m l - 1) + 1 + 0) = 1 + ↑w * sendsIn (repetitionTurns (constraints s) numberBits)
        (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
          (frontTurns (constraints s) numberBits).length + (foldAt (constraints s).m l + lanesAt (constraints s).m l)
        by omega, d₀]
    rw [foldMessagesAt, hsm]; rfl
  · rw [show 1 + ↑w * sendsIn (repetitionTurns (constraints s) numberBits)
        (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
          (frontTurns (constraints s) numberBits).length + (foldAt (constraints s).m l +
            (lanesAt (constraints s).m l - 1) + 1 + 1) = 1 + ↑w * sendsIn (repetitionTurns (constraints s) numberBits)
        (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
          (frontTurns (constraints s) numberBits).length +
            (foldAt (constraints s).m l + (lanesAt (constraints s).m l + 1))
        by omega, d₁]
    rw [foldMessagesAt, hsm]; rfl

end bridge

end Constructions.FlockTyped
