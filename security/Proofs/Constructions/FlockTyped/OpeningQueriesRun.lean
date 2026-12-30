import Proofs.Constructions.FlockTyped.OpeningQueries
import Proofs.Constructions.FlockTyped.OpeningRows
import Proofs.Constructions.FlockTyped.Counts.Blocks
import Proofs.Constructions.FlockTyped.DeployedOpeningPaths

/-! The queries' count at a run of any prover (`queries_sound`, the skeleton's `Queries`): the coins split into level
l's query block and the rest (`Splits`); at each choice of the rest, the claim, the weight and the words the event reads
before the block are the same on every block (`QueryOrder`), so the event at each block is `queries_prefix`'s at them,
with the rows the word's at the queries' positions (`rows_words`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

/-! ## The query block -/

/-- Level l's query slots: their number is the level's queries (`slots_length`). -/
abbrev slotCount (S : Constraints) (l : ℕ) : ℕ :=
  ((levelOf S.m l).strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length

/-- Level l's consistency coins, as many as `readQuery` draws. -/
abbrev alphaCount (S : Constraints) (l : ℕ) : ℕ := Nat.log2 ((levelOf S.m l).queries - 1) + 1

/-- A draw of the query block read as the level's query coins: the queries, the consistency coins, the batching coin. -/
def toQueryCoins (Q K : ℕ) (r : Fin (Q + K + 1) → F) : QueryCoins F :=
  ⟨List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩, List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩,
    r ⟨Q + K, by omega⟩⟩

/-- Repetition coins with level l's query coins replaced by q. -/
def setQuery {S : Constraints} (l : ℕ) (rc : RepetitionCoins F S) (q : QueryCoins F) : RepetitionCoins F S :=
  { rc with opening :=
    { rc.opening with folds := rc.opening.folds.set l { foldCoinsAt rc.opening l with query := q } } }

omit [CharP F 2] [Extension F] in
theorem foldCoinsAt_set {S : Constraints} (l : ℕ) (rc : RepetitionCoins F S) (q : QueryCoins F)
    (hl : l < rc.opening.folds.length) :
    foldCoinsAt (setQuery l rc q).opening l = { foldCoinsAt rc.opening l with query := q } := by
  simp [setQuery, foldCoinsAt, List.getD_eq_getElem?_getD, hl]

theorem slots_le (S : Constraints) (l : ℕ) : slotCount S l ≤ 2 ^ alphaCount S l := by
  have := Nat.lt_log2_self (n := (levelOf S.m l).queries - 1)
  have hs := Deployed.slots_length (levelOf S.m l)
  simp only [slotCount, alphaCount]
  rw [show ((levelOf S.m l).strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)) =
    FlockSoundness.Refine.slotsOf (levelOf S.m l).strata from rfl, hs]
  omega

/-! ## The run -/

/-- The event `Queries` counts at level l, at repetition w's coins rc. -/
def QueriesEvent (S : Constraints) {Bf : Type} (run : Run (E := F) (Digest := Digest) S)
    (before : Fin 2 → ℕ → SessionCoins F S → Bf) (rad : ℕ → ℕ) (l : ℕ) (w : Fin 2) (c₀ : SessionCoins F S)
    (w₀ : ℕ → List Word) (words : ℕ → Bf → ℕ → List Word) (rc : RepetitionCoins F S) : Prop :=
  Reached run w (c₀.put w rc) fun c m =>
    ∃ o, (checkOpening ω packing.pack low node leaf saltBits S m.root
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o).2 = true ∧
      RowsOn w₀ (fun l => words l (before w l c)) (entries (levelsOf packing ω low S m.root
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o) o) ∧
      Sampled packing ω low S rad w₀ (fun l => words l (before w l c))
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o l ∧
      ¬ Entered packing ω low S rad w₀ (fun l => words l (before w l c))
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o (l + 1)

/-- **QueryOrder**, the opening's order instances, proved at any prover's run of the conversation (`query_order`): at
    each choice p of the coins besides level l's query block, every run reached with an accepted opening on the words'
    rows has the same claim after level l's samples, weight before its lanes, level l's word and the next. -/
def QueryOrder (S : Constraints) {Bf : Type} (run : Run (E := F) (Digest := Digest) S)
    (before : Fin 2 → ℕ → SessionCoins F S → Bf) (elements : List F) (l : ℕ) (w : Fin 2) (c₀ : SessionCoins F S)
    (w₀ : ℕ → List Word) (words : ℕ → Bf → ℕ → List Word) (p : RepetitionCoins F S) : Prop :=
  ∃ (A : Wide F) (W : Front F) (word wordn : ℕ → List Word),
    ∀ r ∈ draws elements (slotCount S l + alphaCount S l + 1), ∀ c m o,
      Agree w (c₀.put w (setQuery l p (toQueryCoins _ _ r))) c → run c = some m →
      (checkOpening ω packing.pack low node leaf saltBits S m.root
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o).2 = true →
      RowsOn w₀ (fun l => words l (before w l c)) (entries (levelsOf packing ω low S m.root
        (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o) o) →
      claimSampled packing low S (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w)
          (c.rep w)).1 (m.rep w).opening (c.rep w).opening o l = A ∧
        weightAt ω low S (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w)
          (c.rep w)).1 (c.rep w).opening l = W ∧
        wordAt w₀ (fun l => words l (before w l c)) l = word ∧ words (l + 1) (before w (l + 1) c) = wordn

/-- Level l's count of the queries at fixed coins before them (`queries_prefix`), with L tables listed. -/
def queriesBound (S : Constraints) (rad : ℕ → ℕ) (n L l : ℕ) : ℕ :=
  ((n * (2 ^ (levelOf S.m l).d - (rad l + 1))) ^ slotCount S l / (2 ^ (levelOf S.m l).d) ^ slotCount S l *
      n ^ alphaCount S l + n ^ slotCount S l * (alphaCount S l * n ^ (alphaCount S l - 1))) * n +
    (1 + L) * n ^ (slotCount S l + alphaCount S l)

omit [CharP F 2] [Extension F] in
/-- **The near tables listed**: under `ListSize` at level l + 1, below the last, the tables near any word at level
    l + 1 are, on the 2^(cols + 1) entries of level l's next table, among at most `L (l + 1)`. Checks on the
    parameters: 22 ≤ m ≤ 35. -/
theorem near_listed (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (rad L : ℕ → ℕ)
    (size : ListSize packing ω S rad L) (l : ℕ) (hl : l < lastIndex S.m) (word : ℕ → List Word) :
    ∃ Ls : List (ℕ → F), Ls.length ≤ L (l + 1) ∧ ∀ g, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) word g →
      ∃ g' ∈ Ls, ∀ i < 2 ^ ((levelOf S.m l).cols + 1), g i = g' i := by
  classical
  have hs := schedule_shape S.m h1 h2
  have hR : lastIndex S.m = levelsAt S.m - 1 := by simp [lastIndex, schedule]
  have hN : (levelOf S.m (l + 1)).cols + (levelOf S.m (l + 1)).lanes = (levelOf S.m l).cols + 1 := by
    rw [show levelOf S.m (l + 1) = levelAt S.m (l + 1) from schedule_getD S.m (l + 1) (by omega),
      show levelOf S.m l = levelAt S.m l from schedule_getD S.m l (by omega)]
    simp only [levelAt, Nat.add_one_ne_zero, ↓reduceIte]
    omega
  have bound := size (l + 1) (by omega) word
  rw [hN] at bound
  by_contra none
  push Not at none
  have grow : ∀ n ≤ L (l + 1) + 1, ∃ gs : List (ℕ → F), gs.length = n ∧
      gs.Pairwise (fun g g' => ∃ i < 2 ^ ((levelOf S.m l).cols + 1), g i ≠ g' i) ∧
      ∀ g ∈ gs, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) word g := by
    intro n hn
    induction n with
    | zero => exact ⟨[], rfl, List.Pairwise.nil, by simp⟩
    | succ n ih =>
      obtain ⟨gs, hlen, hpw, hnear⟩ := ih (by omega)
      obtain ⟨g, hg, hoff⟩ := none gs (by omega)
      exact ⟨g :: gs, by simp [hlen], List.pairwise_cons.mpr ⟨hoff, hpw⟩,
        fun g' hg' => (List.mem_cons.mp hg').elim (fun e => e ▸ hg) (hnear g')⟩
  obtain ⟨gs, hlen, hpw, hnear⟩ := grow _ le_rfl
  have := bound gs hpw hnear
  omega

/-- **The queries' count at a run of any prover.** Level l's query block of `elements`' draws beside the rest (`split`), the
    rest at most `outer l`; then at each level below the last the event `Queries` counts holds on at most
    |outer l|·`queriesBound` of the coins. Hypotheses by kind. No assumption on the prover. Checks on the parameters:
    22 ≤ m ≤ 35; `elements` without repeats, their low bits uniform below 2^d (`uniform`); the coins of the schedule's
    lengths (`fit`); `split`. `Prop`s still to be proved: the near tables of a word at each level at most L of it
    (`size`, `ListSize`). Of the run: `order`, the opening's order instances (`QueryOrder`), which `query_order`
    proves at any prover's run of the conversation (`queries_sound_conversation`). -/
theorem queries_sound (S : Constraints) {Bf : Type} (run : Run (E := F) (Digest := Digest) S)
    (before : Fin 2 → ℕ → SessionCoins F S → Bf) (rad : ℕ → ℕ) (coins : List (RepetitionCoins F S))
    (elements : List F) (nodup : elements.Nodup) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (uniform : ∀ l, ∀ t ≤ (levelOf S.m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (fit : ∀ rc ∈ coins, rc.opening.Fit S) (outer : ℕ → List (RepetitionCoins F S))
    (split : ∀ l < lastIndex S.m, Splits coins (outer l) (draws elements (slotCount S l + alphaCount S l + 1))
      fun p r => setQuery l p (toQueryCoins _ _ r))
    (L : ℕ → ℕ) (size : ListSize packing ω S rad L)
    (order : ∀ l < lastIndex S.m, ∀ w c₀, (w = 1 → c₀.first.opening.Fit S) → ∀ w₀ words, ∀ p ∈ outer l,
      QueryOrder lagrange skip pinned packing ω node leaf saltBits low S run before elements l w c₀ w₀ words p) :
    Queries lagrange skip pinned packing ω node leaf saltBits low S run before rad coins
      fun l => (outer l).length * queriesBound S rad elements.length (L (l + 1)) l := by
  intro l hl w c₀ fit₀ w₀ words
  refine hits_splits coins (outer l) _ _ (split l hl) _ _ fun p hp => ?_
  let Q := slotCount S l
  let K := alphaCount S l
  have mem : ∀ r ∈ draws elements (Q + K + 1), setQuery l p (toQueryCoins Q K r) ∈ coins := fun r hr =>
    (split l hl).mem_iff.mpr (List.mem_map.mpr ⟨(p, r), by unfold Transfer.pairs; simpa [hp] using hr, rfl⟩)
  obtain ⟨A, W, word, wordn, fixed⟩ := order l hl w c₀ fit₀ w₀ words p hp
  have hlen : ∀ r ∈ draws elements (Q + K + 1), l < p.opening.folds.length := fun r hr => by
    have := (fit _ (mem r hr)).2.1
    simp only [setQuery, List.length_set] at this
    rw [this]; exact hl
  by_cases ex : ∃ r ∈ draws elements (Q + K + 1), QueriesEvent lagrange skip pinned packing ω node leaf saltBits low S
      run before rad l w c₀ w₀ words (setQuery l p (toQueryCoins Q K r))
  swap
  · exact (Nat.le_of_eq (hits.zero _ fun r hr e => ex ⟨r, hr, e⟩)).trans (Nat.zero_le _)
  obtain ⟨r₀, hr₀, c₁, ag₁, m₁, hm₁, o₁, bit₁, rows₁, samp₁, -⟩ := ex
  obtain ⟨fA, fW, fword, fwordn⟩ := fixed r₀ hr₀ c₁ m₁ o₁ ag₁ hm₁ bit₁ rows₁
  have rep₁ := rep_of_agree w c₀ c₁ _ ag₁
  have fc₁ := foldCoinsAt_set l p (toQueryCoins Q K r₀) (hlen r₀ hr₀)
  have lane : ∀ c : OpeningCoins F, laneCoins S c l = (foldCoinsAt c l).rounds := fun c => by
    simp [laneCoins, hl]
  let rounds := (foldCoinsAt p.opening l).rounds
  let samples := (foldCoinsAt p.opening l).samples
  have hsize : ((W.rounds true rounds).1.sampled samples).size = 2 ^ ((levelOf S.m l).cols + 1) := by
    have := sampledFront_size ω low S
      (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m₁.rep w) (c₁.rep w)).1
      (c₁.rep w).opening h1 h2 (by rw [rep₁]; exact fit _ (mem r₀ hr₀)) l hl
    rw [fW, rep₁, fc₁] at this; exact this
  obtain ⟨hfold, honly⟩ := samp₁
  simp only [lane] at hfold honly
  rw [fA, fW, fword, fwordn] at honly
  rw [fW, fword] at hfold
  simp only [rep₁, fc₁] at hfold honly
  obtain ⟨Ls, hLs, listed⟩ := near_listed packing ω S h1 h2 rad L size l hl wordn
  have main := queries_prefix packing ω low elements nodup S rad l word wordn W rounds samples A hsize hfold honly
    (L (l + 1)) Ls hLs (fun g hg => by rw [hsize]; exact listed g hg) (uniform l) K (slots_le S l)
  refine le_trans (hits.mono_mem _ fun r hr e => ?_) main
  obtain ⟨c, ag, m, hm, o, bit, rows, -, notEnt⟩ := e
  obtain ⟨-, hW, hword, hwordn⟩ := fixed r hr c m o ag hm bit rows
  have hA := (fixed r hr c m o ag hm bit rows).1
  have rep := rep_of_agree w c₀ c _ ag
  have hfit : (c.rep w).opening.Fit S := by rw [rep]; exact fit _ (mem r hr)
  have fc := foldCoinsAt_set l p (toQueryCoins Q K r) (hlen r hr)
  set b := (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
  have hr' := bit_folds packing ω low node leaf saltBits S _ _ _ _ _ bit
  obtain ⟨hrows, hlanes⟩ := rows_words packing ω low node leaf saltBits S _ _ _ _ o h1 h2 hfit.2.1 w₀ _ bit rows l
    (Nat.le_of_lt hl)
  simp only [levelQuery, hl, ↓reduceIte, hword] at hrows hlanes
  rw [rep, fc] at hlanes
  unfold Entered Doomed at notEnt
  push Not at notEnt
  obtain ⟨g, hg, heq⟩ := notEnt
  have hpos := positions_length low (levelOf S.m l) fun i : Fin Q => r ⟨i.val, by omega⟩
  refine ⟨fun j hj => hlanes _ ?_, g, ?_, ?_⟩
  · have hj' : j < (positions low (levelOf S.m l) (toQueryCoins Q K r).queries).length := by
      rw [show (toQueryCoins Q K r).queries = List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩ from rfl, hpos]; exact hj
    show (positions low (levelOf S.m l) (toQueryCoins Q K r).queries).getD j 0 ∈
      positions low (levelOf S.m l) (toQueryCoins Q K r).queries
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj', Option.getD_some]
    exact List.getElem_mem hj'
  · simpa [wordAt, hwordn] using hg
  · have hc := next_claim packing low S b _ _ o hr' hfit.2.1 l hl
    rw [hA, hrows] at hc
    have e2 := hc.symm.trans heq
    rw [show weightAt ω low S b (c.rep w).opening (l + 1) = (weightAt ω low S b (c.rep w).opening l).close ω low
      (levelOf S.m l) (foldCoinsAt (c.rep w).opening l) from rfl, hW, rep, fc] at e2
    exact e2

end Constructions.FlockTyped
