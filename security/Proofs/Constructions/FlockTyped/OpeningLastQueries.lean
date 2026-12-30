import Proofs.Constructions.FlockTyped.OpeningQueryOrder

/-! The last level's queries' count (`lastQueries_sound`, the skeleton's `LastQueries`): the coins split into the last
query block and the rest (`Splits`); at each choice of the rest, the claim after the last lanes, the weight, the last
level's word and the last word the event reads are the same on every block (`LastOrder`), so the event at each block is
`lastQueries_prefix`'s at them. At any prover's run of the conversation the whole opening's messages are read before the
last queries (`fixed_readOpening`, `opening_fixed`), so `LastOrder` holds there (`last_order`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section moves
variable (numberBits : Nat)

/-- The opening's moves before the last level's queries: before its lanes, its lanes, and the message with its last
    lane's and the last word. -/
def lastBefore (m bits : Nat) : List Move := closeBefore bits m (levelsAt m - 1) ++ [.send]

/-- **The move of repetition w's last queries**: its last query coins are the draws there. -/
def lastMove (S : Constraints) (bits w : Nat) : Nat :=
  repetitionMove S bits w + (frontTurns S bits).length + (lastBefore S.m bits).length

theorem shape_last (m bits : Nat) : openingTurns m bits = lastBefore m bits ++ (lastTurns m bits).drop 1 := by
  simp [openingTurns, lastBefore, closeBefore, lanesBefore, lastTurns]

/-- The opening's messages before the last queries: all of them. -/
theorem sends_lastBefore (m : Nat) :
    sendsIn (lastBefore m numberBits) (lastBefore m numberBits).length =
      foldAt m (levelsAt m - 1) + lanesAt m (levelsAt m - 1) := by
  have lb := sends_lanesBefore numberBits m (levelsAt m - 1)
  have ln := sends_laneTurns numberBits m (levelsAt m - 1)
  have := lanesAt_pos m (levelsAt m - 1)
  simp only [sendsIn, List.take_length] at lb ⊢
  simp only [sendCount] at ln
  rw [lastBefore, closeBefore, List.countP_append, List.countP_append, lb, ln]
  simp [Move.isDraw]
  omega

/-- Level j's close, below the last level, comes before the last queries. -/
theorem closeMove_le_last (S : Constraints) (w : Fin 2) (j : Nat) (hj : j < levelsAt S.m - 1) :
    closeMove S numberBits w j ≤ lastMove S numberBits w := by
  have h := closeMove_le numberBits S w j j le_rfl
  have q : queryMove S numberBits w j ≤ lanesMove S numberBits w (j + 1) := by
    have := List.length_take_le' 7 (foldTurns S.m j numberBits)
    simp only [queryMove, lanesMove, queryBefore, closeBefore, lanesBefore, List.range_succ, List.flatMap_append,
      List.flatMap_cons, List.flatMap_nil, List.append_nil, List.length_append]
    omega
  have mono := lanesMove_mono numberBits S w (show j + 1 ≤ levelsAt S.m - 1 by omega)
  have last : lanesMove S numberBits w (levelsAt S.m - 1) ≤ lastMove S numberBits w := by
    simp only [lanesMove, lastMove, lastBefore, closeBefore, List.length_append]; omega
  omega

end moves

section coins
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)

omit [OfNat E 0] in
/-- **The coins before the last queries**: two coins that agree on the link points, the repetitions' before, and on
    repetition w's front coins, its opening's point and batch, its levels' coins and its last lane coins, agree before
    its last queries. Of the draws: repetition w's opening coins, and at w = 1 the first repetition's, have the
    schedule's lengths. -/
theorem last_coinsBefore (S : Constraints) (w : Fin 2) (c c' : SessionCoins E S)
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S)
    (fitW : (c.rep w).opening.Fit S) (fitW' : (c'.rep w).opening.Fit S)
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds = (c'.rep w).opening.folds)
    (lane : (c.rep w).opening.rounds = (c'.rep w).opening.rounds) :
    coinsBefore coin numberBits c (lastMove S numberBits w) =
      coinsBefore coin numberBits c' (lastMove S numberBits w) := by
  refine opening_coinsBefore coin numberBits S w _ _ (shape_last S.m numberBits) c c' pts first fit fitW fitW'
    (by simp only [frontDraws, hz, hlc, hr]) ?_
  have len : ∀ oc : OpeningCoins E, oc.Fit S → drawCount (lastBefore S.m numberBits) =
      ([(Format.count (Format.number coin numberBits) oc.point.length).write oc.point,
        (Format.number coin numberBits).write oc.batch] ++ oc.folds.flatMap (foldDraws coin numberBits) ++
        oc.rounds.map (Format.number coin numberBits).wide.write).length := fun oc h => by
    have lane : drawCount (laneTurns S.m (levelsAt S.m - 1) numberBits) = lanesAt S.m (levelsAt S.m - 1) := by
      simp only [laneTurns]
      rw [show (Move.draw (2 * numberBits) :: rounds (lanesAt S.m (levelsAt S.m - 1) - 1) (2 * numberBits)) =
        [Move.draw (2 * numberBits)] ++ rounds (lanesAt S.m (levelsAt S.m - 1) - 1) (2 * numberBits) from rfl,
        drawCount_append, drawCount_rounds]
      have := lanesAt_pos S.m (levelsAt S.m - 1)
      simp [drawCount, Move.isDraw]; omega
    have four : lanesAt S.m (levelsAt S.m - 1) = 4 := by
      have : levelsAt S.m - 1 ≠ 0 := by unfold levelsAt; split_ifs <;> omega
      simp [lanesAt, levelAt, this]
    have send : drawCount [Move.send] = 0 := by simp [drawCount, Move.isDraw]
    rw [lastBefore, closeBefore, drawCount_append, drawCount_append, lane, send, drawCount_lanesBefore, four,
      List.length_append, List.length_append, length_foldsDraws, folds_lengths S oc h, List.length_map, h.2.2.2.1]
    simp
  rw [openingDraws, openingDraws, len _ fitW, point, batch, folds, lane, List.take_left, List.take_left]

end coins

section sampled
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)

/-- The opening's messages, read: a reader of fixed length. -/
theorem fixed_readOpening (m : Nat) :
    Fixed (readOpening coin numberBits digest digestBits m : Replies (OpeningResponse Digest E))
      (foldAt m (levelsAt m - 1) + lanesAt m (levelsAt m - 1)) := by
  have h : Fixed (readOpening coin numberBits digest digestBits m : Replies (OpeningResponse Digest E))
      (1 + (1 + (((List.range (levelsAt m - 1)).map (foldSends m)).sum +
        ((lanesAt m (levelsAt m - 1) - 1) * 1 + (1 + 0))))) := by
    unfold readOpening
    refine fixed_bind (fixed_next _) fun _ => fixed_bind (fixed_next _) fun _ => ?_
    refine fixed_bind (fixed_mapM _ _ (fixed_readFold coin numberBits digest digestBits m) _) fun _ => ?_
    refine fixed_bind (fixed_listM (fixed_next _) _) fun _ => fixed_bind (fixed_next _) fun tw => ?_
    rcases tw with ⟨tail, word⟩
    exact fixed_pure _
  have := lanesAt_pos m (levelsAt m - 1)
  rw [foldAt]
  convert h using 1
  omega

end sampled

section run
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
  (digestBits : Nat) {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit) (σ : Strategy)

omit [OfNat E 0] in
/-- **Any prover's opening messages are fixed by the coins before the last queries**: at two coins that agree before
    repetition w's last queries, the responses, where they read, have the same opening messages. -/
theorem opening_fixed (w : Fin 2) (c c' : SessionCoins E (constraints s))
    (same : coinsBefore coin numberBits c (lastMove (constraints s) numberBits w) =
      coinsBefore coin numberBits c' (lastMove (constraints s) numberBits w))
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (m.rep w).opening = (m'.rep w).opening := by
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨sends', hall', len', hs'⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c'
    m' hm'
  have pre := sends_take _ _ _ sends sends' _ (messages_of_coinsBefore coin numberBits _ σ c c' _ same) hs hs'
  rw [lastMove, opening_sends numberBits _ w _ _ (shape_last _ numberBits), sends_lastBefore] at pre
  obtain ⟨_, e⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨_, e'⟩ := readSession_opening coin numberBits digest digestBits _ sends' m' hall' len' w
  generalize 1 + w.val * sendsIn (repetitionTurns (constraints s) numberBits)
    (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
      (frontTurns (constraints s) numberBits).length = P at pre e e'
  refine (fixed_readOpening coin numberBits digest digestBits _).2 _ _ _ _ _ _ e e' ?_
  have := congrArg (List.drop P) pre
  rwa [List.drop_take, List.drop_take, Nat.add_sub_cancel_left] at this

end run

section sound
variable {F : Type} [Field F] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

/-- Repetition coins with the last level's query coins replaced by q. -/
def setLastQuery {S : Constraints} (rc : RepetitionCoins F S) (q : QueryCoins F) : RepetitionCoins F S :=
  { rc with opening := { rc.opening with query := q } }

/-- **LastOrder**, the opening's order at the last queries, proved at any prover's run of the conversation
    (`last_order`): at each choice p of the coins besides the last query block, every run reached with an accepted
    opening on the words' rows has the same claim after the last lanes, weight before them, last level's word and last
    word. -/
def LastOrder (S : Constraints) {Bf : Type} (run : Run (E := F) (Digest := Digest) S)
    (before : Fin 2 → ℕ → SessionCoins F S → Bf) (elements : List F) (w : Fin 2) (c₀ : SessionCoins F S)
    (w₀ : ℕ → List Word) (words : ℕ → Bf → ℕ → List Word) (p : RepetitionCoins F S) : Prop :=
  ∃ (A : Wide F) (W : Front F) (word : ℕ → List Word) (u : ℕ → F),
    ∀ r ∈ draws elements (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1), ∀ c m o,
      Agree w (c₀.put w (setLastQuery p (toQueryCoins _ _ r))) c → run c = some m →
      (checkOpening ω packing.pack low node leaf saltBits S m.root
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o).2 = true →
      RowsOn w₀ (fun l => words l (before w l c)) (entries (levelsOf packing ω low S m.root
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o) o) →
      (claimLanes packing low S (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w)
          (c.rep w)).1 (m.rep w).opening (c.rep w).opening o (lastIndex S.m)).1 = A ∧
        weightAt ω low S (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w)
          (c.rep w)).1 (c.rep w).opening (lastIndex S.m) = W ∧
        wordAt w₀ (fun l => words l (before w l c)) (lastIndex S.m) = word ∧
        (fun i => (m.rep w).opening.word.getD i 0) = u

/-- A count is at most b where it is at most b at each draw of the event. -/
theorem hits_of_some {α : Type} (xs : List α) (P : α → Prop) (b : ℕ) (h : ∀ x ∈ xs, P x → hits xs P ≤ b) :
    hits xs P ≤ b := by
  by_cases ex : ∃ x ∈ xs, P x
  · obtain ⟨x, hx, e⟩ := ex
    exact h x hx e
  · exact (Nat.le_of_eq (hits.zero _ fun x hx e => ex ⟨x, hx, e⟩)).trans (Nat.zero_le _)

end sound

section count
variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

/-- **The last queries' count at a run of any prover.** The last query block of `elements`' draws beside the rest
    (`split`), the rest at most `outer`; then the event `LastQueries` counts holds on at most
    |outer|·`queriesBound` of the coins, one table listed. Hypotheses by kind. No assumption on the prover. Checks on
    the parameters: 22 ≤ m ≤ 35; `elements` without repeats, their low bits uniform below 2^d (`uniform`); the coins of
    the schedule's lengths (`fit`); `split`. Of the run: `order`, the opening's order at the last queries
    (`LastOrder`), which `last_order` proves at any prover's run of the conversation (`lastQueries_conversation`). -/
theorem lastQueries_sound (S : Constraints) {Bf : Type} (run : Run (E := F) (Digest := Digest) S)
    (before : Fin 2 → ℕ → SessionCoins F S → Bf) (rad : ℕ → ℕ) (coins : List (RepetitionCoins F S))
    (elements : List F) (nodup : elements.Nodup) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (uniform : ∀ t ≤ (levelOf S.m (lastIndex S.m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (fit : ∀ rc ∈ coins, rc.opening.Fit S) (outer : List (RepetitionCoins F S))
    (split : Splits coins outer
      (draws elements (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1))
      fun p r => setLastQuery p (toQueryCoins _ _ r))
    (order : ∀ w c₀, (w = 1 → c₀.first.opening.Fit S) → ∀ w₀ words, ∀ p ∈ outer,
      LastOrder lagrange skip pinned packing ω node leaf saltBits low S run before elements w c₀ w₀ words p) :
    LastQueries lagrange skip pinned packing ω node leaf saltBits low S run before rad coins
      (outer.length * queriesBound S rad elements.length 1 (lastIndex S.m)) := by
  intro w c₀ fit₀ w₀ words
  refine hits_splits coins outer _ _ split _ _ fun p hp => ?_
  let Q := slotCount S (lastIndex S.m)
  let K := alphaCount S (lastIndex S.m)
  have mem : ∀ r ∈ draws elements (Q + K + 1), setLastQuery p (toQueryCoins Q K r) ∈ coins := fun r hr =>
    split.mem_iff.mpr (List.mem_map.mpr ⟨(p, r), by unfold Transfer.pairs; simpa [hp] using hr, rfl⟩)
  obtain ⟨A, W, word, u, fixed⟩ := order w c₀ fit₀ w₀ words p hp
  refine hits_of_some _ _ _ fun r₀ hr₀ ev₀ => ?_
  obtain ⟨c₁, ag₁, m₁, hm₁, o₁, bit₁, rows₁, doom, -⟩ := ev₀
  obtain ⟨fA, fW, fword, -⟩ := fixed r₀ hr₀ c₁ m₁ o₁ ag₁ hm₁ bit₁ rows₁
  have rep₁ := rep_of_agree w c₀ c₁ _ ag₁
  have hfit₁ : (c₁.rep w).opening.Fit S := by rw [rep₁]; exact fit _ (mem r₀ hr₀)
  have ro₁ : (c₁.rep w).opening.rounds = p.opening.rounds := by rw [rep₁]; rfl
  have lane : laneCoins S (c₁.rep w).opening (lastIndex S.m) = p.opening.rounds := by
    simp [laneCoins, ro₁]
  dsimp only [LanesDoomed] at doom
  obtain ⟨hfold, hoff⟩ := doom
  rw [fW, fword, lane] at hfold
  rw [fA, fW, fword, lane] at hoff
  have hfolded := fun g => by
    have := foldedLast ω low S
      (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m₁.rep w) (c₁.rep w)).1
      (c₁.rep w).opening h1 h2 hfit₁ g
    rw [fW, ro₁] at this
    exact this
  have main := lastQueries_prefix packing ω low elements nodup S rad word W p.opening.rounds A u hfold hoff hfolded
    uniform K (slots_le S (lastIndex S.m))
  refine le_trans (hits.mono_mem _ fun r hr e => ?_) main
  obtain ⟨c, ag, m, hm, o, bit, rows, -, notLast⟩ := e
  obtain ⟨hA, hW, hword, hu⟩ := fixed r hr c m o ag hm bit rows
  have rep := rep_of_agree w c₀ c _ ag
  have hfit : (c.rep w).opening.Fit S := by rw [rep]; exact fit _ (mem r hr)
  have hq : (c.rep w).opening.query = toQueryCoins Q K r := by rw [rep]; rfl
  have ro : (c.rep w).opening.rounds = p.opening.rounds := by rw [rep]; rfl
  obtain ⟨hrows, hlanes⟩ := rows_words packing ω low node leaf saltBits S _ _ _ _ o h1 h2 hfit.2.1 w₀ _ bit rows
    (lastIndex S.m) le_rfl
  simp only [levelQuery, lt_irrefl, ↓reduceIte, hword, hq] at hrows hlanes
  dsimp only [LastDoomed] at notLast
  rw [not_not] at notLast
  have hc : claimLast packing low S
      (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
      (m.rep w).opening (c.rep w).opening o =
      (claimLanes packing low S
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o (lastIndex S.m)).1 +
        Wide.lift (A := F) (enforced packing.pack (c.rep w).opening.rounds (c.rep w).opening.query.alpha
          (o.getD (lastIndex S.m) ⟨[], [], []⟩).rows) * (c.rep w).opening.query.batch := by
    simp only [claimLast, claimLanes, laneMessages, laneCoins, lt_irrefl, ↓reduceIte, query]
  rw [hc, hA, hrows, ro, hq, hW, hu] at notLast
  have hpos := positions_length low (levelOf S.m (lastIndex S.m)) fun i : Fin Q => r ⟨i.val, by omega⟩
  refine ⟨fun j hj => hlanes _ ?_, notLast⟩
  have hj' : j < (positions low (levelOf S.m (lastIndex S.m)) (toQueryCoins Q K r).queries).length := by
    rw [show (toQueryCoins Q K r).queries = List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩ from rfl, hpos]; exact hj
  show (positions low (levelOf S.m (lastIndex S.m)) (toQueryCoins Q K r).queries).getD j 0 ∈
    positions low (levelOf S.m (lastIndex S.m)) (toQueryCoins Q K r).queries
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj', Option.getD_some]
  exact List.getElem_mem hj'

end count

section order
variable {F : Type} [Field F] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (coin : Codec F) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) {Op : Nat → Type} {Blind : Type}
  {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

/-- **LastOrder at any prover's run of the conversation** (`LastOrder`), with the words above level 0 functions of
    the coins drawn before their level's cap is sent. Checks on the parameters: 22 ≤ m ≤ 35. Of the draws: at w = 1 the
    first repetition's opening coins, and repetition w's at each last query block, have the schedule's lengths. -/
theorem last_order (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35) (elements : List F) (w : Fin 2)
    (c₀ : SessionCoins F (constraints s)) (fit₀ : w = 1 → c₀.first.opening.Fit (constraints s))
    (w₀ : ℕ → List Word) (words : ℕ → List Message → ℕ → List Word) (p : RepetitionCoins F (constraints s))
    (fitP : ∀ r ∈ draws elements (slotCount (constraints s) (lastIndex (constraints s).m) +
      alphaCount (constraints s) (lastIndex (constraints s).m) + 1),
      (setLastQuery p (toQueryCoins _ _ r)).opening.Fit (constraints s)) :
    LastOrder lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) elements w c₀ w₀
      words p := by
  classical
  by_cases ex : ∃ r ∈ draws elements (slotCount (constraints s) (lastIndex (constraints s).m) +
      alphaCount (constraints s) (lastIndex (constraints s).m) + 1), ∃ c m o,
      Agree w (c₀.put w (setLastQuery p (toQueryCoins _ _ r))) c ∧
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
  · exact ⟨0, ⟨0, fun _ => 0, fun _ => 0⟩, fun _ => [], fun _ => 0, fun r hr c m o ag hm bit rows =>
      absurd ⟨r, hr, c, m, o, ag, hm, bit, rows⟩ ex⟩
  obtain ⟨r₁, hr₁, c₁, m₁, o₁, ag₁, hm₁, bit₁, rows₁⟩ := ex
  let links : Fin (2 * (constraints s).regions.length) → Claim F F (constraints s) :=
    fun i => (link (constraints s) c₀.points i).lift
  let R := lastIndex (constraints s).m
  have hR : R = levelsAt (constraints s).m - 1 := by simp [R, lastIndex, length_schedule]
  refine ⟨(claimLanes packing low (constraints s) (front lagrange skip pinned packing (constraints s) links
      (m₁.rep w) (c₁.rep w)).1 (m₁.rep w).opening (c₁.rep w).opening o₁ R).1,
    weightAt ω low (constraints s) (front lagrange skip pinned packing (constraints s) links (m₁.rep w) (c₁.rep
        w)).1 (c₁.rep w).opening R,
    wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l - 1)))) R,
    fun i => (m₁.rep w).opening.word.getD i 0, fun r hr c m o ag hm bit rows => ?_⟩
  have rep := rep_of_agree w c₀ c _ ag
  have rep₁ := rep_of_agree w c₀ c₁ _ ag₁
  have pts : c.points = c₁.points := by rw [ag.1, ag₁.1, put_points, put_points]
  have first : w = 1 → c.first = c₁.first := fun h => by rw [ag.2.1, ag₁.2.1, put_first _ _ _ h, put_first _ _ _ h]
  have fit : w = 1 → c.first.opening.Fit (constraints s) := fun h => by rw [ag.2.1, put_first _ _ _ h]; exact fit₀ h
  have fitW : (c.rep w).opening.Fit (constraints s) := by rw [rep]; exact fitP r hr
  have fitW₁ : (c₁.rep w).opening.Fit (constraints s) := by rw [rep₁]; exact fitP r₁ hr₁
  have hz : (c.rep w).zerocheck = (c₁.rep w).zerocheck := by rw [rep, rep₁]; rfl
  have hlc : (c.rep w).lincheck = (c₁.rep w).lincheck := by rw [rep, rep₁]; rfl
  have hrs : (c.rep w).ringSwitch = (c₁.rep w).ringSwitch := by rw [rep, rep₁]; rfl
  have point : (c.rep w).opening.point = (c₁.rep w).opening.point := by rw [rep, rep₁]; rfl
  have batch : (c.rep w).opening.batch = (c₁.rep w).opening.batch := by rw [rep, rep₁]; rfl
  have folds : (c.rep w).opening.folds = (c₁.rep w).opening.folds := by rw [rep, rep₁]; rfl
  have rounds : (c.rep w).opening.rounds = (c₁.rep w).opening.rounds := by rw [rep, rep₁]; rfl
  have take : (c.rep w).opening.folds.take R = (c₁.rep w).opening.folds.take R := by rw [folds]
  have same := last_coinsBefore coin numberBits (constraints s) w c c₁ pts first fit fitW fitW₁ hz hlc hrs point
    batch folds rounds
  have hop := opening_fixed coin numberBits digest digestBits D commit constraints s σ w c c₁ same m m₁ hm hm₁
  have bef : ∀ j < R, coinsBefore coin numberBits c (closeMove (constraints s) numberBits w j) =
      coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w j) := fun j hj => by
    have le := closeMove_le_last numberBits (constraints s) w j (by omega)
    rw [coinsBefore_mono coin numberBits c le, coinsBefore_mono coin numberBits c₁ le, same]
  obtain ⟨fz, flc, frs⟩ := front_fixed coin numberBits digest digestBits D commit constraints s σ w c c₁ pts first fit
    hz hlc hrs m m₁ hm hm₁
  have hb := front_congr lagrange skip pinned packing links (m.rep w) (m₁.rep w) (c.rep w) (c₁.rep w) fz flc frs hz hlc
    hrs
  have hW := weight_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω low
    w R c c₁ links pts first fit hz hlc hrs point batch take m m₁ hm hm₁
  have word : ∀ k ≤ R, wordAt w₀ (fun l => words l (coinsBefore coin numberBits c (closeMove (constraints s)
      numberBits w (l - 1)))) k =
      wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l -
          1)))) k :=
    fun k hk => by
      unfold wordAt
      split
      · rfl
      · dsimp only; rw [bef (k - 1) (by omega)]
  have rowsEq : ∀ k < R, (o.getD k ⟨[], [], []⟩).rows = (o₁.getD k ⟨[], [], []⟩).rows := fun k hk => by
    obtain ⟨e, -⟩ := rows_words packing ω low node leaf saltBits (constraints s) _ _ _ _ o h1 h2 fitW.2.1 w₀ _ bit
        rows k (by omega)
    obtain ⟨e₁, -⟩ := rows_words packing ω low node leaf saltBits (constraints s) _ _ _ _ o₁ h1 h2 fitW₁.2.1 w₀ _
        bit₁ rows₁ k (by omega)
    rw [e, e₁]
    simp only [levelQuery, show k < lastIndex (constraints s).m from hk, ↓reduceIte, foldCoinsAt, folds,
      word k hk.le]
  have hcar := carriedAt_congr packing low (constraints s) (front lagrange skip pinned packing (constraints s) links
      (m₁.rep w) (c₁.rep w)).1 (m.rep w).opening (m₁.rep w).opening (c.rep w).opening (c₁.rep w).opening o o₁ R
    (by rw [hop]) (by rw [hop]) (by rw [hop]) point batch take rowsEq
  refine ⟨?_, hW, word R le_rfl, by rw [hop]⟩
  show (claimLanes packing low (constraints s) (front lagrange skip pinned packing (constraints s) links (m.rep w)
      (c.rep w)).1 _ _ _ R).1 = _
  rw [hb]
  simp only [R] at hcar
  simp only [claimLanes, laneMessages, laneCoins, lt_irrefl, ↓reduceIte, R]
  rw [hcar, hop, rounds]

end order

section conversation
variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (coin : Codec F) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) {Op : Nat → Type} {Blind : Type}
  {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

/-- **LastQueries at any prover's run of the conversation**: `lastQueries_sound` with its order `last_order`'s, the
    words above level 0 functions of the coins drawn before their level's cap is sent. Hypotheses by kind. No
    assumption on the prover. Checks on the parameters: 22 ≤ m ≤ 35; `elements` without repeats, their low bits
    uniform below 2^d (`uniform`); the coins of the schedule's lengths (`fit`); `split`. -/
theorem lastQueries_conversation (rad : ℕ → ℕ) (coins : List (RepetitionCoins F (constraints s)))
    (elements : List F) (nodup : elements.Nodup) (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (uniform : ∀ t ≤ (levelOf (constraints s).m (lastIndex (constraints s).m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s)) (outer : List (RepetitionCoins F (constraints s)))
    (split : Splits coins outer (draws elements (slotCount (constraints s) (lastIndex (constraints s).m) +
      alphaCount (constraints s) (lastIndex (constraints s).m) + 1)) fun p r => setLastQuery p (toQueryCoins _ _ r)) :
    LastQueries lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) rad coins
      (outer.length * queriesBound (constraints s) rad elements.length 1 (lastIndex (constraints s).m)) :=
  lastQueries_sound lagrange skip pinned packing ω node leaf saltBits low (constraints s) _ _ rad coins elements nodup
    h1 h2 uniform fit outer split fun w c₀ fit₀ w₀ words p hp =>
      last_order lagrange skip pinned packing ω node leaf saltBits low coin numberBits digest digestBits D commit
        constraints s σ h1 h2 elements w c₀ fit₀ w₀ words p fun r hr => fit _ (split.mem_iff.mpr
          (List.mem_map.mpr ⟨(p, r), by unfold Transfer.pairs; simpa [hp] using hr, rfl⟩))

end conversation

end Constructions.FlockTyped
