module

public import Proofs.Constructions.FlockTyped.OpeningLanesSum
public import Proofs.Constructions.FlockTyped.OpeningSamplesCount

/-! Level l's samples at any prover's run of the conversation: with the level's sample coins a draw (`setSamples`),
the coins before the next table's first point are the same at every draw (`samples_coinsBefore`), so are the claim
after the lanes and the word above; the value sent at each point (`sampleMsg`) reads only the sample coins before it
(`sampleMsg_order`), and where the run reads it is the response's (`sampleMsg_response`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ## Where the sample coins are drawn -/

section draws
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)
local notation "num" => Format.number coin numberBits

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

/-- At coins of the schedule's lengths, the draws before level l's lanes are as many as their moves' draws, and its
    lane coins number its lanes. -/
theorem setSamples_lengths (S : Constraints) (l : Nat) (hl : l < lastIndex S.m) (p : RepetitionCoins E S)
    (ss : List (List E × E)) (fit : (setSamples S l p ss).opening.Fit S) :
    l < p.opening.folds.length ∧
      (headDraws coin numberBits p.opening l).length = drawCount (lanesBefore S.m numberBits l) ∧
      (foldCoinsAt p.opening l).rounds.length = lanesAt S.m l := by
  have hl' : l < levelsAt S.m - 1 := by simpa [lastIndex, length_schedule] using hl
  have hlt : l < p.opening.folds.length := by
    have := ((OpeningCoins.fit_iff S _).mp fit).2.1.1
    simp only [setSamples, List.length_set] at this; omega
  refine ⟨hlt, ?_, ?_⟩
  · rw [← length_headDraws coin numberBits S l hl'.le _ fit]
    simp [setSamples, headDraws, List.take_set, List.set_eq_of_length_le (List.length_take_le l _)]
  · have h := (foldFits_at fit hl').1
    rwa [foldCoinsAt_setSamples S l p ss hlt] at h

/-- **Level l among the opening's draws**, below the last: past the draws before its lanes, its lane coins. -/
theorem openingDraws_at (S : Constraints) (l : Nat) (hl : l < levelsAt S.m - 1) (oc : OpeningCoins E) (fit : oc.Fit S) :
    ∃ B, openingDraws coin numberBits S.m oc = headDraws coin numberBits oc l ++
      ((foldCoinsAt oc l).rounds.map (num).wide.write ++ B) := by
  have hlt : l < oc.folds.length := by rw [((OpeningCoins.fit_iff S _).mp fit).2.1.1]; exact hl
  rw [openingDraws_eq coin numberBits S _ fit]
  refine ⟨tailDraws coin numberBits (foldCoinsAt oc l).samples (foldCoinsAt oc l).query ++ ((oc.folds.drop (l + 1)).flatMap (foldDraws coin
    numberBits) ++ (oc.rounds.map (num).wide.write ++ queryDraws coin numberBits oc.query)), ?_⟩
  conv_lhs => rw [← List.take_append_drop l oc.folds, List.drop_eq_getElem_cons hlt]
  simp only [headDraws, List.flatMap_append, List.flatMap_cons, foldDraws, List.append_assoc, foldCoinsAt,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt, Option.getD_some]

theorem headDraws_setSamples (S : Constraints) (l : Nat) (p : RepetitionCoins E S) (ss : List (List E × E)) :
    headDraws coin numberBits (setSamples S l p ss).opening l = headDraws coin numberBits p.opening l := by
  simp [setSamples, headDraws, List.take_set, List.set_eq_of_length_le (List.length_take_le l _)]

theorem closeBefore_length (m l : Nat) : (closeBefore numberBits m l).length = closeInOpening m numberBits l := by
  simp only [closeBefore, lanesBefore, closeInOpening_eq, List.length_append, List.length_flatMap, List.length_cons,
    List.length_nil]

omit [OfNat E 0] in
theorem closeMove_mono (S : Constraints) (w : Nat) : Monotone (closeMove S numberBits w) :=
  monotone_nat_of_le_succ fun l => by
    simp only [closeMove, closeInOpening_eq, List.range_succ, List.map_append, List.sum_append, List.length_append]
    simp; omega

/-- **The coins before level l's close** and its cap, below the last: two coins that agree on the link points, the
    repetitions' before, and on repetition w's front coins, its opening's point and batch, its levels below l and level
    l's lane coins, agree before what follows the cap. Of the draws: repetition w's opening coins, and at w = 1 the first
    repetition's, have the schedule's lengths. -/
theorem close_coinsBefore (S : Constraints) (w : Fin 2) (l : Nat) (hl : l < levelsAt S.m - 1) (c c' : SessionCoins E S)
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S)
    (fitW : (c.rep w).opening.Fit S) (fitW' : (c'.rep w).opening.Fit S)
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch)
    (head : headDraws coin numberBits (c.rep w).opening l = headDraws coin numberBits (c'.rep w).opening l)
    (rounds : (foldCoinsAt (c.rep w).opening l).rounds = (foldCoinsAt (c'.rep w).opening l).rounds) {j : Nat} (hj : j ≤
      closeMove S numberBits w l + 1) : coinsBefore coin numberBits c j = coinsBefore coin numberBits c' j := by
  obtain ⟨Y, shape⟩ := shape_close numberBits _ l hl
  obtain ⟨B, eB⟩ := openingDraws_at coin numberBits _ l hl _ fitW
  obtain ⟨B', eB'⟩ := openingDraws_at coin numberBits _ l hl _ fitW'
  have dl : drawCount (closeBefore numberBits S.m l ++ [.send]) = (headDraws coin numberBits (c'.rep w).opening l).length +
      ((foldCoinsAt (c'.rep w).opening l).rounds.map (num).wide.write).length := by
    rw [closeBefore, drawCount_append, drawCount_append, drawCount_laneTurns, length_headDraws coin numberBits S l hl.le _
      fitW', List.length_map, (foldFits_at fitW' hl).1]
    simp [drawCount, Move.isDraw]
  have h := opening_coinsBefore coin numberBits _ w (closeBefore numberBits S.m l ++ [.send])
    ((foldTurns S.m l numberBits).drop 1 ++ Y) (by rw [shape]; simp [foldTurns, closeTurns]) c c' pts first
    fit fitW fitW' (by simp only [frontDraws, hz, hlc, hr]) (by
      rw [eB, eB', dl, head, rounds, List.take_length_add_append, List.take_length_add_append, List.take_left,
        List.take_left])
  rw [List.length_append, closeBefore_length, List.length_singleton, ← Nat.add_assoc] at h
  rw [coinsBefore_mono coin numberBits c hj, coinsBefore_mono coin numberBits c' hj]
  exact congrArg _ h

end draws

/-! ## Any prover's samples -/

section bridge
variable {E Digest : Type} [Field E]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

variable (w : Fin 2) (c₀ : SessionCoins E (constraints s)) (l : Nat) (p : RepetitionCoins E (constraints s))

/-- The coins c₀ with repetition w's p's, level l's sample coins ss. -/
def samplesCoins (ss : List (List E × E)) : SessionCoins E (constraints s) :=
  c₀.put w (setSamples (constraints s) l p ss)

/-- **The value at level l's sample point k of any prover σ**, with its message, at sample coins ss: (0, (0, 0)) where
    it does not read. -/
def sampleMsg (ss : List (List E × E)) (k : Nat) : E × Said E :=
  (foldMessagesAt (openingAt coin numberBits digest digestBits D commit constraints s σ w
    (samplesCoins D commit constraints s w c₀ l p ss)) l).samples.getD k (0, (0, 0))

/-- **Any prover's sample value reads only the sample coins before it**: it is the k-th sample at any coins that agree
    with c₀ before repetition w, and with ss on the sample coins before point k and on the point. Of the draws: the
    coins have the schedule's lengths, and at w = 1 the first repetition's opening coins. -/
theorem sampleMsg_order (hl : l < lastIndex (constraints s).m) (k : Nat) (hk : k < 2)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (ss ss' : List (List E × E))
    (fs : (setSamples (constraints s) l p ss).opening.Fit (constraints s))
    (fs' : (setSamples (constraints s) l p ss').opening.Fit (constraints s)) (before : ss.take k = ss'.take k)
    (point : (ss.getD k ([], 0)).1 = (ss'.getD k ([], 0)).1) (c' : SessionCoins E (constraints s))
    (pts : c'.points = c₀.points) (first : w = 1 → c'.first = c₀.first)
    (rep : c'.rep w = setSamples (constraints s) l p ss') :
    sampleMsg coin numberBits digest digestBits D commit constraints s σ w c₀ l p ss k =
      (foldMessagesAt (openingAt coin numberBits digest digestBits D commit constraints s σ w c') l).samples.getD k
        (0, (0, 0)) := by
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  have rep₀ : (samplesCoins D commit constraints s w c₀ l p ss).rep w = setSamples (constraints s) l p ss := put_rep _ _ _
  have F := openingAt_follows coin numberBits digest digestBits D commit constraints s σ w
    (samplesCoins D commit constraints s w c₀ l p ss) c' ((put_points _ _ _).trans pts.symm)
    (fun h => (put_first _ _ _ h).trans (first h).symm) (fun h => by rw [samplesCoins, put_first _ _ _ h]; exact fit h)
    (by rw [rep₀]; exact fs) (by rw [rep]; exact fs') (by rw [rep₀, rep]; rfl) (by rw [rep₀, rep]; rfl)
    (by rw [rep₀, rep]; rfl)
  rw [rep₀, rep] at F
  have hlt := (setSamples_lengths coin numberBits _ l hl p ss fs).1
  have L := level_follows coin numberBits digest digestBits F fs fs' rfl rfl (openingAt_shaped ..) (openingAt_shaped ..)
    (by simp [setSamples, List.take_set_of_le]) hl'
  rw [foldCoinsAt_setSamples _ l p ss hlt, foldCoinsAt_setSamples _ l p ss' hlt] at L
  exact ((fold_cut coin numberBits digest digestBits L (foldCoinsAt_setSamples _ l p ss hlt ▸ foldFits_at fs hl')
    (foldCoinsAt_setSamples _ l p ss' hlt ▸ foldFits_at fs' hl') (foldShaped_at (openingAt_shaped ..) hl')
    (foldShaped_at (openingAt_shaped ..) hl')).2 rfl).2 k hk _ _ before point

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
  have hlt := (setSamples_lengths coin numberBits _ l hl p ss fs).1
  exact close_coinsBefore coin numberBits _ w l (by simpa [lastIndex, length_schedule] using hl) c c' pts first fit
    (by rw [rep]; exact fs) (by rw [rep']; exact fs') (by rw [rep, rep']; rfl) (by rw [rep, rep']; rfl)
    (by rw [rep, rep']; rfl) (by rw [rep, rep', headDraws_setSamples, headDraws_setSamples])
    (by rw [rep, rep', foldCoinsAt_setSamples _ l p _ hlt, foldCoinsAt_setSamples _ l p _ hlt]) (Nat.le_refl _)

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
  obtain ⟨F, sh, sh'⟩ := responses_follow coin numberBits digest digestBits D commit constraints s σ w c c' pts first fit
    (by rw [rep]; exact fs) (by rw [rep']; exact fs') (by rw [rep, rep']; rfl) (by rw [rep, rep']; rfl)
    (by rw [rep, rep']; rfl) m m' hm hm'
  rw [rep, rep'] at F
  have fo : (setSamples (constraints s) l p ss).opening.folds.take l =
      (setSamples (constraints s) l p ss').opening.folds.take l := by simp [setSamples, List.take_set_of_le]
  refine ((fold_cut coin numberBits digest digestBits (level_follows coin numberBits digest digestBits F fs fs' rfl rfl sh
    sh' fo hl') (foldFits_at fs hl') (foldFits_at fs' hl') (foldShaped_at sh hl') (foldShaped_at sh' hl')).2 ?_).1
  have hlt := (setSamples_lengths coin numberBits _ l hl p ss fs).1
  rw [foldCoinsAt_setSamples _ l p ss hlt, foldCoinsAt_setSamples _ l p ss' hlt]

/-- **Any prover's sample values, read**: where the run at c' reads, with c' agreeing up to repetition w with sample
    coins ss' that agree with ss before point k and on it, its level-l sample k is `sampleMsg`'s at ss. Of the draws:
    the coins have the schedule's lengths, and at w = 1 the first repetition's opening coins. -/
theorem sampleMsg_response (hl : l < lastIndex (constraints s).m) (k : Nat) (hk : k < 2)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (ss ss' : List (List E × E))
    (fs : (setSamples (constraints s) l p ss).opening.Fit (constraints s))
    (fs' : (setSamples (constraints s) l p ss').opening.Fit (constraints s)) (before : ss.take k = ss'.take k)
    (point : (ss.getD k ([], 0)).1 = (ss'.getD k ([], 0)).1) (c' : SessionCoins E (constraints s))
    (agree : Agree w (samplesCoins D commit constraints s w c₀ l p ss') c')
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c' = some m) :
    sampleMsg coin numberBits digest digestBits D commit constraints s σ w c₀ l p ss k =
      (foldMessagesAt (m.rep w).opening l).samples.getD k (0, (0, 0)) := by
  obtain ⟨pts, first, rep⟩ := agree_rep agree
  rw [sampleMsg_order coin numberBits digest digestBits D commit constraints s σ w c₀ l p hl k hk fit ss ss' fs fs' before
    point c' pts first rep, openingAt_reads coin numberBits digest digestBits D commit constraints s σ w c' m hm]

end bridge

end Constructions.FlockTyped
