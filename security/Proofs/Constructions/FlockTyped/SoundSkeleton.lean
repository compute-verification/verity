import constructions.FlockTyped.Session
import constructions.Common.Count
import Proofs.Constructions.FlockTyped.Counts.Rounds
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-! The layer below Flock's knowledge soundness (`KnowledgeSoundness`), each link a named Prop, and the
headline proved from them (`knowledge_sound`); then the three event counts' bounds and the numbers, which turn the
headline's counts into shares (`knowledge_sound_bounded`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-! ## The front and the link -/

/-- A claim into the front is false of table z: a product or the pin fails on z, or a link claim is false of z. -/
def FalseIn (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S) : Prop :=
  ¬((∀ o i, (apply S.A (z o) i && apply S.B (z o) i) = z o i) ∧ (∀ o, z o S.pin = true) ∧ ∀ i, (links i).Holds z)

/-- The front's checks hold and its batched claim out is true of z. -/
def FrontHolds [DecidableEq Digest] (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) : Prop :=
  let f := front lagrange skip pinned packing S (fun i => (links i).lift) m c
  Hold f.2.1 ∧ f.2.2.Holds ∧ f.1.Holds packing.pack z

/-! ## The run of any prover, and the events a repetition's coins reach -/

/-- **A run**: any prover's response as a function of the coins, none where it stops or sends a message that does not
    read. -/
abbrev Run (S : Constraints) := SessionCoins E S → Option (SessionResponse Digest E E S)

/-- The coins c with repetition w's replaced by rc. -/
def SessionCoins.put {S : Constraints} (c : SessionCoins E S) (w : Fin 2) (rc : RepetitionCoins E S) :
    SessionCoins E S :=
  if w = 0 then { c with first := rc } else { c with second := rc }

/-- c' agrees with c on the link points and on every repetition's coins up to repetition w. -/
def Agree {S : Constraints} (w : Fin 2) (c c' : SessionCoins E S) : Prop :=
  c'.points = c.points ∧ c'.first = c.first ∧ (w = 1 → c'.second = c.second)

/-- **Reached at repetition w**: some coins agreeing with c up to repetition w on which the run's response reads and
    has P. At w = 0 an event of the link points and the first repetition's coins alone, whatever the second's. -/
def Reached {S : Constraints} (run : Run (E := E) (Digest := Digest) S) (w : Fin 2) (c : SessionCoins E S)
    (P : SessionCoins E S → SessionResponse Digest E E S → Prop) : Prop :=
  ∃ c', Agree w c c' ∧ ∃ m, run c' = some m ∧ P c' m

/-- **(a) FrontSound**, per repetition, a count. For a run, repetition w, the other coins c₀ (at w = 1, its first
    repetition's opening coins of the schedule's lengths, else the draws shift against the turns) and a fixed table z
    into which a claim at c₀'s link points is false, the coins of repetition w on which the run is reached with the
    front's checks holding and its batched claim out true of z number at most `bound`. The headline takes it at
    every prover's run of the conversation, whose order law (`order_law`, `split_sendsIn`) makes each message a function of
    the coins before it. Rests on the covers `zerocheck_cover` (ZerocheckEvents.lean:168), `lincheck_cover`
    (LincheckEvents.lean:147), `ringSwitch_cover` (RingSwitchEvents.lean:89), chained (a false claim in passes
    false to the next phase or an event happens), and on each event's count over its phase's coins from the counting
    core `rounds_sound` (Counts/Rounds.lean: held and true claims and the messages read only earlier coins, so a
    false claim turns true at few values of some round's coin), with the single-coin counts (`skip_apart`,
    `outer_apart`, `batch_apart`, `pin_point`, `last_apart`, `point_apart`, `hits_coin`, `hits_block`). Estimate: 700
    (counts) + 150 (chain) + 150 (the order law at the front's messages). Strictly smaller than the headline: one repetition's front at one table, no opening, link or
    rerun. -/
def FrontSound [DecidableEq Digest] (S : Constraints) (run : Run (E := E) (Digest := Digest) S)
    (coins : List (RepetitionCoins E S)) (bound : Nat) : Prop :=
  ∀ (w : Fin 2) (c₀ : SessionCoins E S) (z : Table S), (w = 1 → c₀.first.opening.Fit S) → FalseIn S z (link S c₀.points) →
    hits coins (fun rc => Reached run w (c₀.put w rc) fun c m =>
      FrontHolds lagrange skip pinned packing S z (link S c₀.points) (m.rep w) (c.rep w)) ≤ bound

/-- Some region of z does not hold its bits. -/
def RegionsFail (S : Constraints) (z : Table S) : Prop :=
  ¬ ∀ R ∈ S.regions, ∀ o c i, R.At c i → z o c = R.bits o i

/-- **(b) LinkSound**, a count of the multilinear link. For a table z some region of which fails, the link points at which every link claim is true of z
    number at most `bound`. Rests on `link_sound_of_card` (security/Proofs/Flock/Soundness/BindSound.lean:567), the
    multilinear count `hits_multilinear` (Counts/Vanishing.lean). Estimate: 350. Independent of every repetition, the
    prover and the reruns: the root fixes z before the points. Strictly smaller than the headline: one table, no run. -/
def LinkSound (S : Constraints) (points : List (LinkPoints E S)) (bound : Nat) : Prop :=
  ∀ z : Table S, RegionsFail S z → hits points (fun p => ∀ i, (link S p i).Holds z) ≤ bound

/-! ## The opening -/

/-- Every opened row is the word's: level 0's `w₀`, a level above it `words` at its level. -/
def RowsOn (w₀ : Nat → List Word) (words : Nat → Nat → List Word) (es : List (Entry Digest)) : Prop :=
  ∀ e ∈ es, e.row = if e.level = 0 then w₀ e.pos else words e.level e.pos

/-- **The opening accepts off the list**: some openings whose rows are the words' make the opening's check pass at
    the cap, while the batched claim out of the front holds of no listed table. The openings are quantified, so the
    event reads only the repetition's messages and coins. -/
def OpenBad [DecidableEq Digest] (S : Constraints) (cap : List Digest) (list : List (Table S))
    (w₀ : Nat → List Word) (words : Nat → Nat → List Word)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) :
    Prop :=
  let b := (front lagrange skip pinned packing S (fun i => (links i).lift) m c).1
  let chk := checkOpening ω packing.pack low node leaf saltBits S cap b m.opening c.opening
  ∃ o, (chk o).2 = true ∧ Hold (chk o).1 ∧ RowsOn w₀ words (entries (levelsOf packing ω low S cap b m.opening c.opening o) o) ∧
    ∀ z ∈ list, ¬ b.Holds packing.pack z

/-- **(c) OpeningSound**, per repetition, a count of the proximity argument. For a list decoder complete within
    `radius` (`ListComplete`), a run, repetition w, the other coins c₀ (at w = 1, its first repetition's opening coins of
    the schedule's lengths, else the draws shift against the turns), any level-0 word w₀ and any words above level 0,
    each level's a function of `before w l`, the coins drawn before that level's cap is sent: the coins of repetition
    w on which the run is reached with the opening accepting on the words' rows and the batched claim holding of no
    table listed for w₀ number at most `bound`. The headline takes it at every prover's run of the conversation.
    Rests on `ligerito_sound` (security/Proofs/Flock/…/LigeritoPhase.lean:517, read), whose split one layer down
    is: per level, fold/MCA (`prCoin_fold_mca_le`, LigeritoMCA.lean:135; `mcaError_le_bchks25`, JohnsonMCA.lean:137);
    the two out-of-domain samples (LigeritoOOD, ListSize); the queries (LigeritoQueries); the last level's equation
    (`lastEquation`); and an induction over the levels. Estimate: 2,800. Strictly smaller than the headline: one
    repetition's opening, rows fixed by the words, no front, link or rerun. -/
def OpeningSound [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (radius : Nat) (coins : List (RepetitionCoins E S)) (bound : Nat) :
    Prop :=
  ∀ decodeList : (Nat → List Word) → List (Table S), ListComplete packing ω S radius decodeList →
    ∀ (w : Fin 2) (c₀ : SessionCoins E S), (w = 1 → c₀.first.opening.Fit S) →
      ∀ (w₀ : Nat → List Word) (words : Nat → X → Nat → List Word), hits coins (fun rc => Reached run w (c₀.put w rc) fun c m =>
        OpenBad lagrange skip pinned packing ω node leaf saltBits low S m.root (decodeList w₀) w₀
          (fun l => words l (before w l c)) (link S c₀.points) (m.rep w) (c.rep w)) ≤ bound

/-! ## The composition: the headline from (a), (b), (c) -/

theorem extract_rerunAll {C T W : Type} (oracle : C → T) : ∀ (cs : List C) (f : List T → Option W),
    (rerunAll cs f).extract oracle = f (cs.map oracle)
  | [], _ => rfl
  | c :: cs, f => by
    simp only [rerunAll, Extractor.extract]
    rw [extract_rerunAll oracle cs]
    rfl

/-- Every entry of openings whose paths verify climbs to its cap. -/
theorem entries_open [DecidableEq Digest] (levels : List (Level × List Digest × List Nat)) (o : Openings Digest)
    (h : opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes) levels o = true) :
    ∀ e ∈ entries levels o, e.opens node leaf saltBits = true := by
  intro e he
  simp only [entries, List.mem_flatMap, List.mem_map] at he
  obtain ⟨⟨⟨lv, cap, pos⟩, l⟩, hmem, ⟨p, row, salt, path⟩, hz, rfl⟩ := he
  have hl := List.all_eq_true.mp h _ hmem
  simp only [pathsAt, Bool.and_eq_true] at hl
  exact List.all_eq_true.mp hl.2 _ hz

theorem hits_or {X : Type} (l : List X) (A B : X → Prop) :
    hits l (fun x => A x ∨ B x) ≤ hits l A + hits l B := by
  induction l with
  | nil => simp [hits]
  | cons a l ih =>
    rw [hits.cons, hits.cons a l A, hits.cons a l B]
    have : hits [a] (fun x => A x ∨ B x) ≤ hits [a] A + hits [a] B := by
      by_cases ha : A a <;> by_cases hb : B a <;> simp [hits, ha, hb]
    omega

open Classical in
/-- **Two rounds of coins**: an event of the first coins, the same at every second coins, at most a; then an event of
    both, at most b over the second coins at each first. Both together: at most a·b of the pairs. -/
theorem hits_product {X Y : Type} (xs : List X) (ys : List Y) (A B : X → Y → Prop) (a b : Nat)
    (same : ∀ x y y', A x y ↔ A x y') (hA : ∀ y, hits xs (fun x => A x y) ≤ a) (hB : ∀ x ∈ xs, hits ys (B x) ≤ b) :
    hits (Transfer.pairs xs ys) (fun w => A w.1 w.2 ∧ B w.1 w.2) ≤ a * b := by
  unfold Transfer.pairs
  rw [hits.rows]
  rcases ys with _ | ⟨y₀, ys⟩
  · simp [hits]
  · have each : ∀ x ∈ xs, hits (y₀ :: ys) (fun y => A x y ∧ B x y) ≤ if A x y₀ then b else 0 := by
      intro x hx
      by_cases h : A x y₀
      · simp only [h, ite_true]; exact (hits.mono _ fun y hy => hy.2).trans (hB x hx)
      · simp only [h, ite_false]; rw [hits.zero _ fun y _ hy => h ((same x y₀ y).mpr hy.1)]
    refine (sum_le xs each).trans ?_
    rw [sum_two (fun x => A x y₀) _ b 0 xs (fun x _ h => by simp [h]) (fun x _ h => by simp [h])]
    simpa using Nat.mul_le_mul_right b (hA y₀)


section headline
variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))

/-- One repetition accepted: its front's equations and product hold, and so do its opening's equations and bit. -/
def RepAccepts [DecidableEq Digest] (S : Constraints) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S)
    (o : Openings Digest) : Prop :=
  let f := front lagrange skip pinned packing S (fun i => (links i).lift) m c
  let chk := checkOpening ω packing.pack low node leaf saltBits S cap f.1 m.opening c.opening o
  Hold f.2.1 ∧ f.2.2.Holds ∧ Hold chk.1 ∧ chk.2 = true

/-- **An accepted transcript has a response**, both of whose repetitions are accepted. -/
theorem flock_accepts [DecidableEq E] [DecidableEq Digest] (s : DecidedStatement D commit)
    (r : Option (SessionResponse Digest E E (constraints s))) (c : SessionCoins E (constraints s))
    (h : r.any (fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω)
      (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
      (constraints := constraints) s m c) = true) :
    ∃ m, r = some m ∧ ∀ w : Fin 2, RepAccepts lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      m.root (link _ c.points) (m.rep w) (c.rep w) (m.opened w) := by
  rcases r with _ | m
  · simp at h
  refine ⟨m, rfl, ?_⟩
  simp only [Option.any_some, flock, equations, checkRepetition, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at h
  obtain ⟨⟨⟨p₁, p₂⟩, es⟩, ps⟩ := h
  intro w
  match w with
  | 0 => exact ⟨fun e he => es e (.inl (.inl (.inl he))), ps _ (.inl rfl), fun e he => es e (.inl (.inr he)), p₁⟩
  | 1 => exact ⟨fun e he => es e (.inl (.inl (.inr he))), ps _ (.inr rfl), fun e he => es e (.inr he), p₂⟩

/-- **What an accepted repetition leaves**, off the three events: its opening accepted on the words' rows off the list,
    or a listed table into which a claim is false while the front holds of it. -/
def Bad [DecidableEq Digest] (S : Constraints) (cap : List Digest) (list : List (Table S)) (w₀ : Nat → List Word)
    (words : Nat → Nat → List Word) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) : Prop :=
  OpenBad lagrange skip pinned packing ω node leaf saltBits low S cap list w₀ words links m c ∨
    ∃ z ∈ list, FalseIn S z links ∧ FrontHolds lagrange skip pinned packing S z links m c

/-- A listed table some region of which fails while every link claim is true of it. -/
def LinkAny (S : Constraints) (list : List (Table S)) (links : Fin (2 * S.regions.length) → Claim E E S) : Prop :=
  ∃ z ∈ list, RegionsFail S z ∧ ∀ i, (links i).Holds z

/-- **One repetition's cover**: accepted, on the words' rows, with no listed table satisfying the constraints. -/
theorem rep_cover [DecidableEq Digest] (S : Constraints) (cap : List Digest) (list : List (Table S))
    (w₀ : Nat → List Word) (words : Nat → Nat → List Word)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S)
    (o : Openings Digest) (acc : RepAccepts lagrange skip pinned packing ω node leaf saltBits low S cap links m c o)
    (rows : RowsOn w₀ words (entries (levelsOf packing ω low S cap (front lagrange skip pinned packing S (fun i => (links i).lift) m c).1
      m.opening c.opening o) o))
    (none : ∀ z ∈ list, ¬ Satisfies S z) :
    Bad lagrange skip pinned packing ω node leaf saltBits low S cap list w₀ words links m c ∨ LinkAny S list links := by
  obtain ⟨eqs, prod, oeqs, bit⟩ := acc
  by_cases hz : ∃ z ∈ list, (front lagrange skip pinned packing S (fun i => (links i).lift) m c).1.Holds packing.pack z
  · obtain ⟨z, zl, hb⟩ := hz
    by_cases fi : FalseIn S z links
    · exact .inl (.inr ⟨z, zl, fi, eqs, prod, hb⟩)
    · have t := Classical.not_not.mp fi
      exact .inr ⟨z, zl, fun reg => none z zl ⟨t.1, t.2.1, reg⟩, t.2.2⟩
  · exact .inl (.inl ⟨o, bit, oeqs, rows, fun z zl hb => hz ⟨z, zl, hb⟩⟩)

theorem mem_session (S : Constraints) (t : RunTranscript (E := E) (Digest := Digest) S) (w : Fin 2) (e : Entry Digest)
    (he : e ∈ repEntries lagrange skip pinned packing ω low S t w) :
    e ∈ sessionEntries lagrange skip pinned packing ω low S t := by
  unfold sessionEntries
  rw [List.mem_append]
  fin_cases w
  · exact .inl he
  · exact .inr he

/-- Off the three events, every verifying entry of repetition w of the fresh run is on the filled word and the words. -/
theorem rows_on [DecidableEq Digest] (S : Constraints) (ts : List (RunTranscript (E := E) (Digest := Digest) S))
    (words : Fin 2 → Nat → Nat → List Word) (t : RunTranscript (E := E) (Digest := Digest) S) (w : Fin 2)
    (es : List (Entry Digest)) (sub : ∀ e ∈ es, e ∈ repEntries lagrange skip pinned packing ω low S t w)
    (opens : ∀ e ∈ es, e.opens node leaf saltBits = true)
    (nb : ¬ Broken lagrange skip pinned packing ω node leaf saltBits low S ts t)
    (nu : ¬ Unbound lagrange skip pinned packing ω node leaf saltBits low S words t)
    (nl : ¬ Lost lagrange skip pinned packing ω node leaf saltBits low S ts t) :
    RowsOn (filled lagrange skip pinned packing ω node leaf saltBits low S ts) (words w) es := by
  intro e he
  have hs := mem_session lagrange skip pinned packing ω low S t w e (sub e he)
  by_cases l0 : e.level = 0
  · simp only [l0, ↓reduceIte]
    rcases hf : fill lagrange skip pinned packing ω node leaf saltBits low S ts e.pos with _ | r
    · exact absurd ⟨e, hs, l0, opens e he, hf⟩ nl
    · by_cases hr : r = e.row
      · simp only [filled, hf, hr, Option.getD_some]
      · exact absurd ⟨e, hs, l0, opens e he, r, hf, hr⟩ nb
  · simp only [l0, ↓reduceIte]
    by_contra hr
    exact nu ⟨w, e, sub e he, l0, opens e he, hr⟩

/-- An accepted opening's entries verify. -/
theorem opening_opens [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true) :
    ∀ e ∈ entries (levelsOf packing ω low S cap b r c o) o, e.opens node leaf saltBits = true := by
  rw [checkOpening_levels, Bool.and_eq_true] at bit
  exact entries_open node leaf saltBits _ o bit.2

/-- **The cover of one draw**: an accepted response, with no listed table satisfying the constraints, is broken,
    unbound or lost, or a listed table's region fails while the link holds of it, or both repetitions are `Bad`. -/
theorem session_cover [DecidableEq E] [DecidableEq Digest] (s : DecidedStatement D commit)
    (ts : List (RunTranscript (E := E) (Digest := Digest) (constraints s)))
    (words : Fin 2 → Nat → Nat → List Word) (list : List (Table (constraints s)))
    (c : SessionCoins E (constraints s)) (m : SessionResponse Digest E E (constraints s))
    (acc : ∀ w : Fin 2, RepAccepts lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      m.root (link _ c.points) (m.rep w) (c.rep w) (m.opened w))
    (none : ∀ z ∈ list, ¬ Satisfies (constraints s) z) :
    let t : RunTranscript (E := E) (Digest := Digest) (constraints s) := (c, some m)
    let w₀ := filled lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts
    let links := link (constraints s) c.points
    Broken lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t ∨
      Unbound lagrange skip pinned packing ω node leaf saltBits low (constraints s) words t ∨
      Lost lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t ∨
      LinkAny (constraints s) list links ∨
      ∀ w : Fin 2, Bad lagrange skip pinned packing ω node leaf saltBits low (constraints s) m.root list w₀ (words w)
        links (m.rep w) (c.rep w) := by
  intro t w₀ links
  by_cases nb : Broken lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t
  · exact .inl nb
  by_cases nu : Unbound lagrange skip pinned packing ω node leaf saltBits low (constraints s) words t
  · exact .inr (.inl nu)
  by_cases nl : Lost lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t
  · exact .inr (.inr (.inl nl))
  by_cases la : LinkAny (constraints s) list links
  · exact .inr (.inr (.inr (.inl la)))
  refine .inr (.inr (.inr (.inr fun w => ?_)))
  refine (rep_cover lagrange skip pinned packing ω node leaf saltBits low _ _ list w₀ (words w) links _ _ _ (acc w)
    (rows_on lagrange skip pinned packing ω node leaf saltBits low _ ts words t w _ (fun e he => he)
      (opening_opens packing ω node leaf saltBits low _ _ _ _ _ _ (acc w).2.2.2) nb nu nl) none).resolve_right la

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] in
theorem agree_refl {S : Constraints} (w : Fin 2) (c : SessionCoins E S) : Agree w c c := ⟨rfl, rfl, fun _ => rfl⟩

/-- **Flock's knowledge soundness, from the layer below**, on the run of any prover (`run P`) and the words' coins
    `before`. Hypotheses by kind. Of the statement: `decodes`. Of the list decoder: `complete` within `radius`, `few`
    at most `list` tables. Of the extractor's cost: `cheap`. Of the draws: `fit`, the
    repetitions' opening coins of the schedule's lengths; `frontSound`, `openingSound` at every prover's run, `linkSound`. No cryptographic assumption: collisions are the broken and unbound counts. -/
theorem knowledge_sound [DecidableEq E] [DecidableEq Digest] (s : DecidedStatement D commit) {Prover X : Type}
    (run : Prover → Run (E := E) (Digest := Digest) (constraints s))
    (before : Fin 2 → Nat → SessionCoins E (constraints s) → X)
    (decodeList : (s : DecidedStatement D commit) → (Nat → List Word) → List (Table (constraints s)))
    (radius list : Nat) (points : List (LinkPoints E (constraints s)))
    (coins : List (RepetitionCoins E (constraints s))) (seeds : List (List (SessionCoins E (constraints s))))
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (RunTranscript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors)
    (decodes : DecodeCorrect D eval commit constraints decode)
    (complete : ListComplete packing ω (constraints s) radius (decodeList s))
    (few : ∀ w, (decodeList s w).length ≤ list)
    (cheap : efficient fun _ => extractor lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (decodeList s) (decode s))
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s))
    (frontSound : ∀ P, FrontSound lagrange skip pinned packing (constraints s) (run P) coins
      (e.zerocheck + e.lincheck + e.ringSwitch))
    (linkSound : LinkSound (constraints s) points e.link)
    (openingSound : ∀ P, OpeningSound lagrange skip pinned packing ω node leaf saltBits low (constraints s) (run P)
      before radius coins e.opening) :
    KnowledgeSoundness D eval commit constraints lagrange skip pinned packing ω node leaf saltBits low s run
      before points coins seeds efficient e list := by
  refine ⟨fun _ seed => extractor lagrange skip pinned packing ω node leaf saltBits low (constraints s)
    (decodeList s) (decode s) seed, cheap, fun P _ => ?_⟩
  intro words
  dsimp only
  let w₀ := fun k : List (SessionCoins E (constraints s)) =>
    filled lagrange skip pinned packing ω node leaf saltBits low (constraints s) (k.map fun c => (c, run P c))
  let L := fun k => decodeList s (w₀ k)
  let bad := fun (k : List (SessionCoins E (constraints s))) (w : Fin 2) (p : LinkPoints E (constraints s)) (c : SessionCoins E (constraints s))
    (m : SessionResponse Digest E E (constraints s)) =>
    Bad lagrange skip pinned packing ω node leaf saltBits low (constraints s) m.root (L k) (w₀ k) (fun l => words w l (before w l c))
      (link (constraints s) p) (m.rep w) (c.rep w)
  let rest := fun (d : SessionCoins E (constraints s) × List (SessionCoins E (constraints s))) =>
    LinkAny (constraints s) (L d.2) (link (constraints s) d.1.points) ∨
      (Reached (run P) 0 d.1 (bad d.2 0 d.1.points) ∧ Reached (run P) 1 d.1 (bad d.2 1 d.1.points))
  let eRep := list * (e.zerocheck + e.lincheck + e.ringSwitch) + e.opening
  -- The cover, draw by draw.
  refine (hits.mono _ (b := fun d =>
      Broken lagrange skip pinned packing ω node leaf saltBits low (constraints s) (d.2.map fun c => (c, run P c)) (d.1, run P d.1) ∨
      Unbound lagrange skip pinned packing ω node leaf saltBits low (constraints s) (fun w l => words w l (before w l d.1))
        (d.1, run P d.1) ∨
      Lost lagrange skip pinned packing ω node leaf saltBits low (constraints s) (d.2.map fun c => (c, run P c)) (d.1, run P d.1) ∨ rest d) ?cov).trans ?_
  case cov =>
      intro d ⟨acc, fails⟩
      obtain ⟨m, hm, accs⟩ := flock_accepts lagrange skip pinned packing ω node leaf saltBits low D commit constraints s
        _ d.1 acc
      have none : ∀ z ∈ L d.2, ¬ Satisfies (constraints s) z := by
        intro z zl sat
        apply fails
        show ∃ w', (extractor lagrange skip pinned packing ω node leaf saltBits low (constraints s)
          (decodeList s) (decode s) d.2).extract (fun c => (c, run P c)) = some w' ∧ _
        rw [extractor, extract_rerunAll]
        rcases hf : (L d.2).find? (fun z => decide (Satisfies (constraints s) z)) with _ | z'
        · exact absurd (decide_eq_true sat) (List.find?_eq_none.mp hf z zl)
        · have hs := List.find?_some hf
          exact ⟨decode s z', rfl, decodes s z' (by simpa using hs)⟩
      have hm' : run P d.1 = some m := hm
      have hf : ((d.1, run P d.1) : RunTranscript (E := E) (Digest := Digest) (constraints s)) = (d.1, some m) := by rw [hm']
      have c := session_cover lagrange skip pinned packing ω node leaf saltBits low D commit constraints s
        (d.2.map fun c => (c, run P c)) (fun w l => words w l (before w l d.1)) (L d.2) d.1 m accs none
      rw [hf]
      rcases c with c | c | c | c | c
      · exact .inl c
      · exact .inr (.inl c)
      · exact .inr (.inr (.inl c))
      · exact .inr (.inr (.inr (.inl c)))
      · exact .inr (.inr (.inr (.inr ⟨⟨d.1, agree_refl 0 d.1, m, hm, c 0⟩, ⟨d.1, agree_refl 1 d.1, m, hm, c 1⟩⟩)))
  refine (hits_or _ _ _).trans ?_
  refine (Nat.add_le_add_left (hits_or _ _ _) _).trans ?_
  refine (Nat.add_le_add_left (Nat.add_le_add_left (hits_or _ _ _) _) _).trans ?_
  suffices hR : hits (seededDraws points coins seeds) rest ≤
      e.bound points.length coins.length seeds.length list by omega
  -- One repetition's bad coins, at fixed other coins.
  have one : ∀ k (w : Fin 2) (c₀ : SessionCoins E (constraints s)), (w = 1 → c₀.first.opening.Fit (constraints s)) →
      hits coins (fun rc => Reached (run P) w (c₀.put w rc) (bad k w c₀.points)) ≤ eRep := by
    intro k w c₀ fit₀
    refine (hits.mono _ (b := fun rc =>
      Reached (run P) w (c₀.put w rc) (fun c m => OpenBad lagrange skip pinned packing ω node leaf saltBits low (constraints s) m.root
        (decodeList s (w₀ k)) (w₀ k) (fun l => words w l (before w l c)) (link (constraints s) c₀.points) (m.rep w) (c.rep w)) ∨
      ∃ z ∈ L k, Reached (run P) w (c₀.put w rc) (fun c m =>
        FrontHolds lagrange skip pinned packing (constraints s) z (link (constraints s) c₀.points) (m.rep w) (c.rep w)) ∧
          FalseIn (constraints s) z (link (constraints s) c₀.points)) ?_).trans ?_
    · rintro rc ⟨c, ag, m, hm, hb | ⟨z, zl, fi, fh⟩⟩
      · exact .inl ⟨c, ag, m, hm, hb⟩
      · exact .inr ⟨z, zl, ⟨c, ag, m, hm, fh⟩, fi⟩
    refine (hits_or _ _ _).trans ?_
    rw [Nat.add_comm]
    refine Nat.add_le_add ?_ (openingSound P (decodeList s) complete w c₀ fit₀ (w₀ k) (words w))
    refine (hits.union coins (L k) _ (fun _ => e.zerocheck + e.lincheck + e.ringSwitch) fun z _ => ?_).trans ?_
    · by_cases fi : FalseIn (constraints s) z (link (constraints s) c₀.points)
      · exact (hits.mono _ fun c h => h.1).trans (frontSound P w c₀ z fit₀ fi)
      · exact (hits.zero _ fun c _ h => fi h.2).le.trans (Nat.zero_le _)
    · rw [sum_const]; exact Nat.mul_le_mul_right _ (few _)
  -- The rest, seed by seed.
  unfold seededDraws
  rw [hits_map]
  unfold Transfer.pairs
  rw [hits.columns]
  have perSeed : ∀ k ∈ seeds, hits (Transfer.pairs points (Transfer.pairs coins coins))
      (fun x => rest (⟨x.1, x.2.1, x.2.2⟩, k)) ≤ list * e.link * (coins.length * coins.length) +
        points.length * (eRep * eRep) := by
    intro k _
    refine (hits_or _ _ _).trans (Nat.add_le_add ?_ ?_)
    · show hits (Transfer.pairs points (Transfer.pairs coins coins))
        (fun x => LinkAny (constraints s) (L k) (link (constraints s) x.1)) ≤ _
      unfold Transfer.pairs
      rw [hits.rows]
      simp only []
      rw [sum_hits_const, length_product]
      refine Nat.mul_le_mul_right _ ((hits.union points (L k) _ (fun _ => e.link) fun z _ => ?_).trans ?_)
      · by_cases reg : RegionsFail (constraints s) z
        · exact (hits.mono _ fun p h => h.2).trans (linkSound z reg)
        · exact (hits.zero _ fun p _ h => reg h.1).le.trans (Nat.zero_le _)
      · rw [sum_const]; exact Nat.mul_le_mul_right _ (few _)
    · unfold Transfer.pairs
      rw [hits.rows]
      refine (sum_le points (g := fun _ => eRep * eRep) fun p _ => ?_).trans (Nat.le_of_eq (sum_const _ _))
      exact hits_product coins coins
        (fun r₁ r₂ => Reached (run P) 0 ⟨p, r₁, r₂⟩ (bad k 0 p)) (fun r₁ r₂ => Reached (run P) 1 ⟨p, r₁, r₂⟩ (bad k 1 p))
        eRep eRep (fun r₁ r₂ r₂' => by simp [Reached, Agree])
        (fun r₂ => one k 0 ⟨p, r₂, r₂⟩ fun h => absurd h (by decide)) (fun r₁ h₁ => one k 1 ⟨p, r₁, r₁⟩ fun _ => fit r₁ h₁)
  refine (sum_le seeds perSeed).trans (Nat.le_of_eq ?_)
  rw [sum_const]
  simp only [Errors.bound, eRep]
  ring

end headline

end Constructions.FlockTyped
