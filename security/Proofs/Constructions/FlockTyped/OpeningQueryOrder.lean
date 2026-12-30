import Proofs.Constructions.FlockTyped.OpeningQueriesRun
import Proofs.Constructions.FlockTyped.OpeningSamplesRun

/-! The opening's order at the query block (`query_order`, the `QueryOrder` of `queries_sound`): level l's rounds and
samples are read from its messages before its queries (`readLanes`, `readFold_lanes`), so at any prover's run they
are fixed by the coins before the queries (`sampled_fixed`, `query_coinsBefore`), as the opening's head is
(`head_fixed`); the claim after level l's samples reads only those messages, the coins below the queries and the rows
below l (`carriedAt_congr`, `claimSampled_congr`), which are the words at fixed positions (`rows_words`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section moves
variable (numberBits : Nat)

/-- The opening's moves before level l's queries: before its lanes, its lanes, and its close's message with the next
    cap and each sample's point, value and coin. -/
def queryBefore (m bits l : Nat) : List Move := closeBefore bits m l ++ (foldTurns m l bits).take 7

/-- **The move of repetition w's level-l queries**: its query coins are the draws there. -/
def queryMove (S : Constraints) (bits w l : Nat) : Nat :=
  repetitionMove S bits w + (frontTurns S bits).length + (queryBefore S.m bits l).length

theorem shape_query (m bits l : Nat) (hl : l < levelsAt m - 1) :
    ∃ Ys, openingTurns m bits = queryBefore m bits l ++ Ys := by
  obtain ⟨β, h⟩ := shape_close bits m l hl
  exact ⟨(foldTurns m l bits).drop 7 ++ β, by rw [h, queryBefore, List.append_assoc, ← List.append_assoc
    ((foldTurns m l bits).take 7), List.take_append_drop]⟩

/-- The opening's messages before level l's queries: before its lanes, its lane messages, its close's and its two
    samples. -/
theorem sends_queryBefore (m l : Nat) :
    sendsIn (queryBefore m numberBits l) (queryBefore m numberBits l).length = foldAt m l + (lanesAt m l + 2) := by
  have lb := sends_lanesBefore numberBits m l
  have ln := sends_laneTurns numberBits m l
  have seven : sendCount ((foldTurns m l numberBits).take 7) = 3 := by
    simp [sendCount, foldTurns, closeTurns, Move.isDraw]
  have := lanesAt_pos m l
  simp only [sendsIn, List.take_length] at lb ⊢
  simp only [sendCount] at ln seven
  rw [queryBefore, closeBefore, List.countP_append, List.countP_append, lb, ln, seven]
  omega

/-- Level j's close, at most l, comes before level l's queries. -/
theorem closeMove_le (S : Constraints) (w : Fin 2) (j l : Nat) (hj : j ≤ l) :
    closeMove S numberBits w j ≤ queryMove S numberBits w l := by
  have q : lanesMove S numberBits w l + (laneTurns S.m l numberBits).length ≤ queryMove S numberBits w l := by
    simp only [lanesMove, queryMove, queryBefore, closeBefore, List.length_append]; omega
  rcases Nat.eq_or_lt_of_le hj with rfl | lt
  · refine le_trans (le_of_eq ?_) q
    simp only [closeMove, lanesMove, closeInOpening, lanesBefore, List.length_append, List.length_flatMap,
      List.length_cons, List.length_nil]
    simp; omega
  · have le : closeMove S numberBits w j ≤ lanesMove S numberBits w (j + 1) := by
      simp only [closeMove, lanesMove, closeInOpening, lanesBefore, List.length_append, List.length_flatMap,
        List.range_succ, List.map_append, List.sum_append, List.length_cons, List.length_nil]
      simp; omega
    have := lanesMove_mono numberBits S w (show j + 1 ≤ l by omega)
    omega

end moves

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section coins
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)

theorem drawCount_query (m l : Nat) :
    drawCount (queryBefore m numberBits l) = drawCount (lanesBefore m numberBits l) + lanesAt m l + 4 := by
  have lane : drawCount (laneTurns m l numberBits) = lanesAt m l := by
    simp only [laneTurns]
    rw [show (Move.draw (2 * numberBits) :: rounds (lanesAt m l - 1) (2 * numberBits)) =
      [Move.draw (2 * numberBits)] ++ rounds (lanesAt m l - 1) (2 * numberBits) from rfl, drawCount_append,
      drawCount_rounds]
    have := lanesAt_pos m l
    simp [drawCount, Move.isDraw]; omega
  have seven : drawCount ((foldTurns m l numberBits).take 7) = 4 := by
    simp [drawCount, foldTurns, closeTurns, Move.isDraw, List.countP_cons]
  rw [queryBefore, closeBefore, drawCount_append, drawCount_append, lane, seven]

/-- **The coins before level l's queries**: two coins that agree on the link points, the repetitions' before, and on
    repetition w's front coins, its opening's point and batch, its levels below l and level l's lane and sample coins,
    agree before its level-l queries. Of the draws: repetition w's opening coins, and at w = 1 the first repetition's,
    have the schedule's lengths. -/
theorem query_coinsBefore (S : Constraints) (w : Fin 2) (l : Nat) (hl : l < lastIndex S.m) (c c' : SessionCoins E S)
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S)
    (fitW : (c.rep w).opening.Fit S) (fitW' : (c'.rep w).opening.Fit S)
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds.take l = (c'.rep w).opening.folds.take l)
    (rounds : (foldCoinsAt (c.rep w).opening l).rounds = (foldCoinsAt (c'.rep w).opening l).rounds)
    (samples : (foldCoinsAt (c.rep w).opening l).samples = (foldCoinsAt (c'.rep w).opening l).samples) :
    coinsBefore coin numberBits c (queryMove S numberBits w l) =
      coinsBefore coin numberBits c' (queryMove S numberBits w l) := by
  have hl' : l < levelsAt S.m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨Ys, shape⟩ := shape_query S.m numberBits l hl'
  refine opening_coinsBefore coin numberBits S w _ Ys shape c c' pts first fit fitW fitW'
    (by simp only [frontDraws, hz, hlc, hr]) ?_
  have head : ∀ oc : OpeningCoins E, oc.Fit S → ∃ B, openingDraws coin numberBits oc =
      ([(Format.count (Format.number coin numberBits) oc.point.length).write oc.point,
        (Format.number coin numberBits).write oc.batch] ++ (oc.folds.take l).flatMap (foldDraws coin numberBits) ++
        ((foldCoinsAt oc l).rounds.map (Format.number coin numberBits).wide.write ++
          (foldCoinsAt oc l).samples.flatMap fun (z, β) => [(Format.count (Format.number coin numberBits)
              z.length).write z,
            (Format.number coin numberBits).write β])) ++ B ∧
        drawCount (queryBefore S.m numberBits l) = ([(Format.count (Format.number coin numberBits)
          oc.point.length).write oc.point, (Format.number coin numberBits).write oc.batch] ++
          (oc.folds.take l).flatMap (foldDraws coin numberBits) ++
          ((foldCoinsAt oc l).rounds.map (Format.number coin numberBits).wide.write ++
            (foldCoinsAt oc l).samples.flatMap fun (z, β) => [(Format.count (Format.number coin numberBits)
                z.length).write z,
              (Format.number coin numberBits).write β])).length := fun oc h => by
    have hc : l < oc.folds.length := by rw [h.2.1]; simpa [length_schedule] using hl'
    have hfc : foldCoinsAt oc l = oc.folds[l] := by
      simp [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hc]
    refine ⟨queryDraws coin numberBits (foldCoinsAt oc l).query ++ (oc.folds.drop (l + 1)).flatMap (foldDraws coin
        numberBits) ++
      (oc.rounds.map (Format.number coin numberBits).wide.write ++ queryDraws coin numberBits oc.query), ?_, ?_⟩
    · rw [openingDraws]
      conv_lhs => rw [← List.take_append_drop l oc.folds, List.drop_eq_getElem_cons hc]
      simp only [hfc, List.flatMap_append, List.flatMap_cons, foldDraws, tailDraws, List.append_assoc,
        List.cons_append, List.nil_append]
    · have each := (h.2.2.1 l hc)
      have folds := congrArg (List.take l) (folds_lengths S oc h)
      simp only [← List.map_take, List.take_range, Nat.min_eq_left hl'.le] at folds
      rw [drawCount_query, drawCount_lanesBefore, List.length_append, List.length_append, List.length_append,
        length_foldsDraws, folds, List.length_map, List.length_flatMap, hfc]
      simp only [List.get_eq_getElem] at each
      rw [each.1]
      have h2 := each.2.1
      obtain ⟨⟨z₁, β₁⟩, ⟨z₂, β₂⟩, hs⟩ : ∃ a b, oc.folds[l].samples = [a, b] := by
        match e : oc.folds[l].samples, h2 with
        | [a, b], _ => exact ⟨a, b, rfl⟩
      rw [hs]
      simp [lanesAt, schedule, List.getD_eq_getElem?_getD, show l < levelsAt S.m by omega]; omega
  obtain ⟨B₁, e₁, d₁⟩ := head _ fitW
  obtain ⟨B₂, e₂, -⟩ := head _ fitW'
  rw [e₁, e₂, d₁, point, batch, folds, rounds, samples, List.take_left, List.take_left]

end coins

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section run
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
  (digestBits : Nat) {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit) (σ : Strategy)

/-- **Any prover's level-l rounds and samples are fixed by the coins before level l's queries**: at two coins that
    agree before repetition w's level-l queries, the responses, where they read, have the same level-l rounds and
    samples. -/
theorem sampled_fixed (w : Fin 2) (l : Nat) (hl : l < lastIndex (constraints s).m)
    (c c' : SessionCoins E (constraints s))
    (same : coinsBefore coin numberBits c (queryMove (constraints s) numberBits w l) =
      coinsBefore coin numberBits c' (queryMove (constraints s) numberBits w l))
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (foldMessagesAt (m.rep w).opening l).rounds = (foldMessagesAt (m'.rep w).opening l).rounds ∧
      (foldMessagesAt (m.rep w).opening l).samples = (foldMessagesAt (m'.rep w).opening l).samples := by
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨sends', hall', len', hs'⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c'
    m' hm'
  have pre := sends_take _ _ _ sends sends' _ (messages_of_coinsBefore coin numberBits _ σ c c' _ same) hs hs'
  obtain ⟨Ys, shape⟩ := shape_query (constraints s).m numberBits l hl'
  rw [queryMove, opening_sends numberBits _ w _ _ shape, sends_queryBefore] at pre
  obtain ⟨_, e⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨_, e'⟩ := readSession_opening coin numberBits digest digestBits _ sends' m' hall' len' w
  generalize 1 + w.val * sendsIn (repetitionTurns (constraints s) numberBits)
    (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
      (frontTurns (constraints s) numberBits).length = P at pre e e'
  obtain ⟨_, f⟩ := (readOpening_lanes coin numberBits digest digestBits _ _ _ _ e).1 l hl'
  obtain ⟨_, f'⟩ := (readOpening_lanes coin numberBits digest digestBits _ _ _ _ e').1 l hl'
  obtain ⟨⟨_, r⟩, s₀, s₁, hs₀, d₀, d₁⟩ := readFold_lanes coin numberBits digest digestBits _ l _ _ _ f
  obtain ⟨⟨_, r'⟩, s₀', s₁', hs₀', d₀', d₁'⟩ := readFold_lanes coin numberBits digest digestBits _ l _ _ _ f'
  have pre' : ((sends.drop P).drop (foldAt (constraints s).m l)).take (lanesAt (constraints s).m l + 2) =
      ((sends'.drop P).drop (foldAt (constraints s).m l)).take (lanesAt (constraints s).m l + 2) := by
    have := congrArg (List.drop (P + foldAt (constraints s).m l)) pre
    rw [List.drop_take, List.drop_take,
      show P + (foldAt (constraints s).m l + (lanesAt (constraints s).m l + 2)) - (P + foldAt (constraints s).m l) =
        lanesAt (constraints s).m l + 2 by omega] at this
    simpa only [List.drop_drop] using this
  have at_ : ∀ i < lanesAt (constraints s).m l + 2, ((sends.drop P).drop (foldAt (constraints s).m l))[i]? =
      ((sends'.drop P).drop (foldAt (constraints s).m l))[i]? := fun i hi => by
    have := congrArg (·[i]?) pre'
    simpa only [List.getElem?_take_of_lt hi] using this
  refine ⟨(fixed_readLanes coin numberBits digest digestBits _ l).2 _ _ _ _ _ _ r r' ?_, ?_⟩
  · have := congrArg (List.take (lanesAt (constraints s).m l)) pre'
    simpa only [List.take_take, Nat.min_eq_left (Nat.le_add_right _ 2)] using this
  · simp only [foldMessagesAt] at hs₀ hs₀' ⊢
    rw [at_ _ (by omega)] at d₀ d₁
    rw [d₀] at d₀'
    rw [d₁] at d₁'
    rw [hs₀, hs₀', Option.some.inj d₀', Option.some.inj d₁']

end run

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity

section claim
variable {E : Type} [Field E] [Extension E] (packing : Packing E)
  {Digest : Type} (low : E → Nat)

/-- **The claim after level l's samples reads only** the check's state before level l and level l's lane and sample
    messages and coins. -/
theorem claimSampled_congr (S : Constraints) (b : Batched E E S) (r r' : OpeningResponse Digest E)
    (c c' : OpeningCoins E) (o o' : Openings Digest) (l : Nat) (hl : l < lastIndex S.m)
    (carried : carriedAt packing low S b r c o l = carriedAt packing low S b r' c' o' l)
    (rounds : (foldMessagesAt r l).rounds = (foldMessagesAt r' l).rounds)
    (samples : (foldMessagesAt r l).samples = (foldMessagesAt r' l).samples)
    (crounds : (foldCoinsAt c l).rounds = (foldCoinsAt c' l).rounds)
    (csamples : (foldCoinsAt c l).samples = (foldCoinsAt c' l).samples) :
    claimSampled packing low S b r c o l = claimSampled packing low S b r' c' o' l := by
  simp only [claimSampled, claimLanes, laneMessages, laneCoins, hl, ↓reduceIte, carried, rounds, samples, crounds,
    csamples]

end claim

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section order
variable {F : Type} [Field F] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (coin : Codec F) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) {Op : Nat → Type} {Blind : Type}
  {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

omit [Extension F] in
theorem foldCoinsAt_set_ne {S : Constraints} (l k : ℕ) (rc : RepetitionCoins F S) (q : QueryCoins F) (hk : k ≠ l) :
    foldCoinsAt (setQuery l rc q).opening k = foldCoinsAt rc.opening k := by
  simp [setQuery, foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_set_ne (Ne.symm hk)]

/-- **QueryOrder at any prover's run of the conversation** (`QueryOrder`), with the words above level 0 functions of
    the coins drawn before their level's cap is sent. Checks on the parameters: 22 ≤ m ≤ 35. Of the draws: at w = 1 the
    first repetition's opening coins, and repetition w's at each query block, have the schedule's lengths. -/
theorem query_order (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35) (elements : List F) (l : ℕ)
    (hl : l < lastIndex (constraints s).m) (w : Fin 2) (c₀ : SessionCoins F (constraints s))
    (fit₀ : w = 1 → c₀.first.opening.Fit (constraints s)) (w₀ : ℕ → List Word)
    (words : ℕ → List Message → ℕ → List Word) (p : RepetitionCoins F (constraints s))
    (fitP : ∀ r ∈ draws elements (slotCount (constraints s) l + alphaCount (constraints s) l + 1),
      (setQuery l p (toQueryCoins _ _ r)).opening.Fit (constraints s)) :
    QueryOrder lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) elements l w c₀ w₀
      words p := by
  classical
  by_cases ex : ∃ r ∈ draws elements (slotCount (constraints s) l + alphaCount (constraints s) l + 1), ∃ c m o,
      Agree w (c₀.put w (setQuery l p (toQueryCoins _ _ r))) c ∧
      response coin numberBits digest digestBits D commit constraints s σ c = some m ∧
      (checkOpening ω packing.pack low node leaf saltBits (constraints s) m.root
        (front lagrange skip pinned packing (constraints s) (fun i => (link (constraints s) c₀.points i).lift)
            (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o).2 = true ∧
      RowsOn w₀ (fun l => words l (coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))))
        (entries (levelsOf packing ω low (constraints s) m.root
          (front lagrange skip pinned packing (constraints s) (fun i => (link (constraints s) c₀.points i).lift)
              (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o) o)
  swap
  · exact ⟨0, ⟨0, fun _ => 0, fun _ => 0⟩, fun _ => [], fun _ => [], fun r hr c m o ag hm bit rows =>
      absurd ⟨r, hr, c, m, o, ag, hm, bit, rows⟩ ex⟩
  obtain ⟨r₁, hr₁, c₁, m₁, o₁, ag₁, hm₁, bit₁, rows₁⟩ := ex
  let links : Fin (2 * (constraints s).regions.length) → Claim F F (constraints s) :=
    fun i => (link (constraints s) c₀.points i).lift
  refine ⟨claimSampled packing low (constraints s) (front lagrange skip pinned packing (constraints s) links
      (m₁.rep w) (c₁.rep w)).1
      (m₁.rep w).opening (c₁.rep w).opening o₁ l,
    weightAt ω low (constraints s) (front lagrange skip pinned packing (constraints s) links (m₁.rep w) (c₁.rep
        w)).1 (c₁.rep w).opening l,
    wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l - 1)))) l,
    words (l + 1) (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l + 1 - 1))),
    fun r hr c m o ag hm bit rows => ?_⟩
  have rep := rep_of_agree w c₀ c _ ag
  have rep₁ := rep_of_agree w c₀ c₁ _ ag₁
  have pts : c.points = c₁.points := by rw [ag.1, ag₁.1, put_points, put_points]
  have first : w = 1 → c.first = c₁.first := fun h => by rw [ag.2.1, ag₁.2.1, put_first _ _ _ h, put_first _ _ _ h]
  have fit : w = 1 → c.first.opening.Fit (constraints s) := fun h => by rw [ag.2.1, put_first _ _ _ h]; exact fit₀ h
  have fitW : (c.rep w).opening.Fit (constraints s) := by rw [rep]; exact fitP r hr
  have fitW₁ : (c₁.rep w).opening.Fit (constraints s) := by rw [rep₁]; exact fitP r₁ hr₁
  have hlen : l < p.opening.folds.length := by
    have := (fitP r hr).2.1
    simp only [setQuery, List.length_set] at this
    rw [this]; exact hl
  have fc := foldCoinsAt_set l p (toQueryCoins _ _ r) hlen
  have fc₁ := foldCoinsAt_set l p (toQueryCoins _ _ r₁) hlen
  have below : ∀ k < l, foldCoinsAt (c.rep w).opening k = foldCoinsAt (c₁.rep w).opening k := fun k hk => by
    rw [rep, rep₁, foldCoinsAt_set_ne l k _ _ (by omega), foldCoinsAt_set_ne l k _ _ (by omega)]
  have take : (c.rep w).opening.folds.take l = (c₁.rep w).opening.folds.take l := by
    rw [rep, rep₁]; simp [setQuery, List.take_set_of_le]
  have hz : (c.rep w).zerocheck = (c₁.rep w).zerocheck := by rw [rep, rep₁]; rfl
  have hlc : (c.rep w).lincheck = (c₁.rep w).lincheck := by rw [rep, rep₁]; rfl
  have hrs : (c.rep w).ringSwitch = (c₁.rep w).ringSwitch := by rw [rep, rep₁]; rfl
  have point : (c.rep w).opening.point = (c₁.rep w).opening.point := by rw [rep, rep₁]; rfl
  have batch : (c.rep w).opening.batch = (c₁.rep w).opening.batch := by rw [rep, rep₁]; rfl
  have crounds : (foldCoinsAt (c.rep w).opening l).rounds = (foldCoinsAt (c₁.rep w).opening l).rounds := by
    rw [rep, rep₁, fc, fc₁]
  have csamples : (foldCoinsAt (c.rep w).opening l).samples = (foldCoinsAt (c₁.rep w).opening l).samples := by
    rw [rep, rep₁, fc, fc₁]
  have same := query_coinsBefore coin numberBits (constraints s) w l hl c c₁ pts first fit fitW fitW₁ hz hlc hrs
      point batch take
    crounds csamples
  have bef : ∀ j ≤ l, coinsBefore coin numberBits c (closeMove (constraints s) numberBits w j) =
      coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w j) := fun j hj => by
    rw [coinsBefore_mono coin numberBits c (closeMove_le numberBits (constraints s) w j l hj),
      coinsBefore_mono coin numberBits c₁ (closeMove_le numberBits (constraints s) w j l hj), same]
  obtain ⟨hv, hf, htake⟩ := head_fixed coin numberBits digest digestBits D commit constraints s σ w l hl.le c c₁ pts
    first fit fitW fitW₁ hz hlc hrs point batch take m m₁ hm hm₁
  obtain ⟨sr, ss⟩ := sampled_fixed coin numberBits digest digestBits D commit constraints s σ w l hl c c₁ same m m₁ hm
    hm₁
  obtain ⟨fz, flc, frs⟩ := front_fixed coin numberBits digest digestBits D commit constraints s σ w c c₁ pts first fit
    hz hlc hrs m m₁ hm hm₁
  have hb := front_congr lagrange skip pinned packing links (m.rep w) (m₁.rep w) (c.rep w) (c₁.rep w) fz flc frs hz hlc
    hrs
  have hW := weight_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω low
    w l c c₁ links pts first fit hz hlc hrs point batch take m m₁ hm hm₁
  have word : ∀ k ≤ l, wordAt w₀ (fun l => words l (coinsBefore coin numberBits c (closeMove (constraints s)
      numberBits w (l - 1)))) k =
      wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l -
          1)))) k :=
    fun k hk => by
      unfold wordAt
      split
      · rfl
      · dsimp only; rw [bef (k - 1) (by omega)]
  have rowsEq : ∀ k < l, (o.getD k ⟨[], [], []⟩).rows = (o₁.getD k ⟨[], [], []⟩).rows := fun k hk => by
    obtain ⟨e, -⟩ := rows_words packing ω low node leaf saltBits (constraints s) _ _ _ _ o h1 h2 fitW.2.1 w₀ _ bit
        rows k (by omega)
    obtain ⟨e₁, -⟩ := rows_words packing ω low node leaf saltBits (constraints s) _ _ _ _ o₁ h1 h2 fitW₁.2.1 w₀ _
        bit₁ rows₁ k
      (by omega)
    rw [e, e₁]
    simp only [levelQuery, show k < lastIndex (constraints s).m by omega, ↓reduceIte, below k hk, word k hk.le]
  have hcar := carriedAt_congr packing low (constraints s) (front lagrange skip pinned packing (constraints s) links
      (m₁.rep w) (c₁.rep w)).1 (m.rep w).opening (m₁.rep w).opening (c.rep w).opening (c₁.rep w).opening o o₁ l hv hf
    htake point batch take rowsEq
  refine ⟨?_, hW, word l le_rfl, by dsimp only; rw [Nat.add_sub_cancel, bef l le_rfl]⟩
  show claimSampled packing low (constraints s) (front lagrange skip pinned packing (constraints s) links (m.rep w)
      (c.rep w)).1 _ _ _ l = _
  rw [hb]
  exact claimSampled_congr packing low (constraints s) _ _ _ _ _ _ _ l hl hcar sr ss crounds csamples

end order

section conversation
variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (coin : Codec F) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) {Op : Nat → Type} {Blind : Type}
  {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

/-- **Queries at any prover's run of the conversation**: `queries_sound` with its order instances `query_order`'s, the
    words above level 0 functions of the coins drawn before their level's cap is sent. Hypotheses by kind. No
    assumption on the prover. Checks on the parameters: 22 ≤ m ≤ 35; `elements` without repeats, their low bits
    uniform below 2^d (`uniform`); the coins of the schedule's lengths (`fit`); `split`. A `Prop` still to be proved:
    the near tables of a word at each level at most L of it (`size`, `ListSize`). -/
theorem queries_sound_conversation (rad : ℕ → ℕ) (coins : List (RepetitionCoins F (constraints s)))
    (elements : List F) (nodup : elements.Nodup) (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (uniform : ∀ l, ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s)) (outer : ℕ → List (RepetitionCoins F (constraints s)))
    (split : ∀ l < lastIndex (constraints s).m, Splits coins (outer l)
      (draws elements (slotCount (constraints s) l + alphaCount (constraints s) l + 1))
      fun p r => setQuery l p (toQueryCoins _ _ r))
    (L : ℕ → ℕ) (size : ListSize packing ω (constraints s) rad L) :
    Queries lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) rad coins
      fun l => (outer l).length * queriesBound (constraints s) rad elements.length (L (l + 1)) l :=
  queries_sound lagrange skip pinned packing ω node leaf saltBits low (constraints s) _ _ rad coins elements nodup h1
    h2 uniform fit outer split L size fun l hl w c₀ fit₀ w₀ words p hp =>
      query_order lagrange skip pinned packing ω node leaf saltBits low coin numberBits digest digestBits D commit
        constraints s σ h1 h2 elements l hl w c₀ fit₀ w₀ words p fun r hr => fit _ ((split l hl).mem_iff.mpr
          (List.mem_map.mpr ⟨(p, r), by unfold Transfer.pairs; simpa [hp] using hr, rfl⟩))

end conversation

end Constructions.FlockTyped
