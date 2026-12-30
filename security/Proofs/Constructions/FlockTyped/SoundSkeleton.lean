import constructions.FlockTyped.Soundness
import constructions.Common.Count
import Proofs.Constructions.FlockTyped.Counts.Draws
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-! The layer below Flock's knowledge soundness (`Soundness.KnowledgeSoundness`), each link a named Prop, and the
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
  let f := front lagrange skip pinned packing S links m c
  Hold f.2.1 ∧ f.2.2.Holds ∧ f.1.Holds packing.pack z

/-- **(a) FrontSound**, per repetition. For any prover's repetition (`Ordered`) at any link claims, and a fixed table z
    into which a claim is false, the coins on which the front's checks hold and its batched claim out is true of z
    number at most `bound`. Rests on the covers `zerocheck_cover` (ZerocheckEvents.lean:168), `lincheck_cover`
    (LincheckEvents.lean:147), `ringSwitch_cover` (RingSwitchEvents.lean:89), chained (a false claim in passes
    false to the next phase or an event happens), and on each event's count over its phase's coins for an adaptive
    prover from `loop_sound` (LoopSound.lean:93) and the single-coin counts (`skip_apart`, `outer_apart`,
    `batch_apart`, `pin_point`, `last_apart`, `point_apart`, `hits_coin`, `hits_block`). The natural grain is per
    phase: `bound` = zerocheck + lincheck + ring switch, each the count of its `…Event` disjunction. Estimate: 700
    (counts) + 150 (chain). Independent of the opening, the link, the reruns and the other repetition. -/
def FrontSound [DecidableEq Digest] (S : Constraints)
    (Ordered : (RepetitionCoins E S → RepetitionResponse Digest E E S) → Prop) (coins : List (RepetitionCoins E S))
    (bound : Nat) : Prop :=
  ∀ (links : Fin (2 * S.regions.length) → Claim E E S) (resp : RepetitionCoins E S → RepetitionResponse Digest E E S),
    Ordered resp → ∀ z : Table S, FalseIn S z links →
      hits coins (fun c => FrontHolds lagrange skip pinned packing S z links (resp c) c) ≤ bound

/-- Some region of z does not hold its bits. -/
def RegionsFail (S : Constraints) (z : Table S) : Prop :=
  ¬ ∀ R ∈ S.regions, ∀ o c i, R.At c i → z o c = R.bits o i

/-- **(b) LinkSound.** For a table z some region of which fails, the link points at which every link claim is true of z
    number at most `bound`. Rests on old `link_sound_of_card` (security/Proofs/Flock/Soundness/BindSound.lean:567), the
    multilinear count `hits_multilinear` (Counts/Vanishing.lean). Estimate: 350. Independent of every repetition, the
    prover and the reruns: the root fixes z before the points. -/
def LinkSound (S : Constraints) (points : List (LinkPoints E S)) (bound : Nat) : Prop :=
  ∀ z : Table S, RegionsFail S z → hits points (fun p => ∀ i, (link S p i).Holds z) ≤ bound

/-! ## The opening -/

/-- Every opened row is the word's: level 0's `w₀`, a level above it `words` at its cap. -/
def RowsOn (w₀ : Nat → List Word) (words : Nat → List Digest → Nat → List Word) (es : List (Entry Digest)) : Prop :=
  ∀ e ∈ es, e.row = if e.level = 0 then w₀ e.pos else words e.level e.cap e.pos

/-- **The opening accepts off the list**: some openings whose rows are the words' make the opening's check pass at
    the cap, while the batched claim out of the front holds of no listed table. The openings are quantified, so the
    event reads only the repetition's messages and coins. -/
def OpenBad [DecidableEq Digest] (S : Constraints) (cap : List Digest) (list : List (Table S))
    (w₀ : Nat → List Word) (words : Nat → List Digest → Nat → List Word)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) :
    Prop :=
  let b := (front lagrange skip pinned packing S links m c).1
  let chk := checkOpening ω packing.pack low node leaf saltBits S cap b m.opening c.opening
  ∃ o, (chk o).2 = true ∧ Hold (chk o).1 ∧ RowsOn w₀ words (entries (levelsOf packing ω low S cap b m.opening c.opening o) o) ∧
    ∀ z ∈ list, ¬ b.Holds packing.pack z

/-- **(c) OpeningSound**, per repetition. For a list decoder complete within `radius` (`ListComplete`), any prover's
    repetition, any cap and link claims, any level-0 word w₀ and any words above level 0 (each a function of its cap,
    so fixed before that level's queries): the coins on which the opening accepts on the words' rows and the batched
    claim holds of no table listed for w₀ number at most `bound`. Rests on old `ligerito_sound`
    (security/Proofs/Flock/…/LigeritoPhase.lean:517, read), whose split one layer down is: per level, fold/MCA
    (`prCoin_fold_mca_le`, LigeritoMCA.lean:135; `mcaError_le_bchks25`, JohnsonMCA.lean:137); the two out-of-domain
    samples (LigeritoOOD, ListSize); the queries (LigeritoQueries); the last level's equation (`lastEquation`); and an
    induction over the levels. Estimate: 2,800. Independent of the front's soundness, the link, the reruns and of how
    w₀ and the words are chosen. -/
def OpeningSound [DecidableEq Digest] (S : Constraints)
    (Ordered : (RepetitionCoins E S → RepetitionResponse Digest E E S) → Prop) (radius : Nat)
    (coins : List (RepetitionCoins E S)) (bound : Nat) : Prop :=
  ∀ decodeList : (Nat → List Word) → List (Table S), ListComplete packing ω S radius decodeList →
    ∀ (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim E E S)
      (resp : RepetitionCoins E S → RepetitionResponse Digest E E S), Ordered resp →
    ∀ (w₀ : Nat → List Word) (words : Nat → List Digest → Nat → List Word),
      hits coins (fun c => OpenBad lagrange skip pinned packing ω node leaf saltBits low S cap (decodeList w₀) w₀
        words links (resp c) c) ≤ bound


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
    (same : ∀ x y y', A x y ↔ A x y') (hA : ∀ y, hits xs (fun x => A x y) ≤ a) (hB : ∀ x, hits ys (B x) ≤ b) :
    hits (Transfer.pairs xs ys) (fun w => A w.1 w.2 ∧ B w.1 w.2) ≤ a * b := by
  unfold Transfer.pairs
  rw [hits.rows]
  rcases ys with _ | ⟨y₀, ys⟩
  · simp [hits]
  · have each : ∀ x ∈ xs, hits (y₀ :: ys) (fun y => A x y ∧ B x y) ≤ if A x y₀ then b else 0 := by
      intro x _
      by_cases h : A x y₀
      · simp only [h, ite_true]; exact (hits.mono _ fun y hy => hy.2).trans (hB x)
      · simp only [h, ite_false]; rw [hits.zero _ fun y _ hy => h ((same x y₀ y).mpr hy.1)]
    refine (sum_le xs each).trans ?_
    rw [sum_two (fun x => A x y₀) _ b 0 xs (fun x _ h => by simp [h]) (fun x _ h => by simp [h])]
    simpa using Nat.mul_le_mul_right b (hA y₀)


section headline
variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)
  (decode : (s : CircuitStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))

/-- One repetition accepted: its front's equations and product hold, and so do its opening's equations and bit. -/
def RepAccepts [DecidableEq Digest] (S : Constraints) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S)
    (o : Openings Digest) : Prop :=
  let f := front lagrange skip pinned packing S links m c
  let chk := checkOpening ω packing.pack low node leaf saltBits S cap f.1 m.opening c.opening o
  Hold f.2.1 ∧ f.2.2.Holds ∧ Hold chk.1 ∧ chk.2 = true

theorem flock_accepts [DecidableEq E] [DecidableEq Digest] (s : CircuitStatement D commit)
    (m : SessionResponse Digest E E (constraints s)) (c : SessionCoins E (constraints s))
    (h : flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node)
      (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints) s m c
      = true) :
    RepAccepts lagrange skip pinned packing ω node leaf saltBits low (constraints s) m.root (link _ c.points) m.first
        c.first m.openings.1 ∧
      RepAccepts lagrange skip pinned packing ω node leaf saltBits low (constraints s) m.root (link _ c.points) m.second
        c.second m.openings.2 := by
  simp only [flock, equations, check_front, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.mem_append,
    List.mem_cons, List.not_mem_nil, or_false] at h
  obtain ⟨⟨⟨p₁, p₂⟩, es⟩, ps⟩ := h
  refine ⟨⟨fun e he => es e (.inl (.inl (.inl he))), ps _ (.inl rfl), fun e he => es e (.inl (.inr he)), p₁⟩,
    ⟨fun e he => es e (.inl (.inl (.inr he))), ps _ (.inr rfl), fun e he => es e (.inr he), p₂⟩⟩


/-- **What an accepted repetition leaves**, off the three events: its opening accepted on the words' rows off the list,
    or a listed table into which a claim is false while the front holds of it. -/
def Bad [DecidableEq Digest] (S : Constraints) (cap : List Digest) (list : List (Table S)) (w₀ : Nat → List Word)
    (words : Nat → List Digest → Nat → List Word) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) : Prop :=
  OpenBad lagrange skip pinned packing ω node leaf saltBits low S cap list w₀ words links m c ∨
    ∃ z ∈ list, FalseIn S z links ∧ FrontHolds lagrange skip pinned packing S z links m c

/-- A listed table some region of which fails while every link claim is true of it. -/
def LinkAny (S : Constraints) (list : List (Table S)) (links : Fin (2 * S.regions.length) → Claim E E S) : Prop :=
  ∃ z ∈ list, RegionsFail S z ∧ ∀ i, (links i).Holds z

/-- **One repetition's cover**: accepted, on the words' rows, with no listed table satisfying the constraints. -/
theorem rep_cover [DecidableEq Digest] (S : Constraints) (cap : List Digest) (list : List (Table S))
    (w₀ : Nat → List Word) (words : Nat → List Digest → Nat → List Word)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S)
    (o : Openings Digest) (acc : RepAccepts lagrange skip pinned packing ω node leaf saltBits low S cap links m c o)
    (rows : RowsOn w₀ words (entries (levelsOf packing ω low S cap (front lagrange skip pinned packing S links m c).1
      m.opening c.opening o) o))
    (none : ∀ z ∈ list, ¬ Satisfies S z) :
    Bad lagrange skip pinned packing ω node leaf saltBits low S cap list w₀ words links m c ∨ LinkAny S list links := by
  obtain ⟨eqs, prod, oeqs, bit⟩ := acc
  by_cases hz : ∃ z ∈ list, (front lagrange skip pinned packing S links m c).1.Holds packing.pack z
  · obtain ⟨z, zl, hb⟩ := hz
    by_cases fi : FalseIn S z links
    · exact .inl (.inr ⟨z, zl, fi, eqs, prod, hb⟩)
    · have t := Classical.not_not.mp fi
      exact .inr ⟨z, zl, fun reg => none z zl ⟨t.1, t.2.1, reg⟩, t.2.2⟩
  · exact .inl (.inl ⟨o, bit, oeqs, rows, fun z zl hb => hz ⟨z, zl, hb⟩⟩)

/-- Off the three events, every verifying entry of the fresh run is on the filled word and the words. -/
theorem rows_on [DecidableEq Digest] (S : Constraints) (ts : List (Transcript (E := E) (Digest := Digest) S))
    (words : Nat → List Digest → Nat → List Word) (t : Transcript (E := E) (Digest := Digest) S)
    (es : List (Entry Digest)) (sub : ∀ e ∈ es, e ∈ sessionEntries lagrange skip pinned packing ω low S t)
    (opens : ∀ e ∈ es, e.opens node leaf saltBits = true)
    (nb : ¬ Broken lagrange skip pinned packing ω node leaf saltBits low S ts t)
    (nu : ¬ Unbound lagrange skip pinned packing ω node leaf saltBits low S words t)
    (nl : ¬ Lost lagrange skip pinned packing ω node leaf saltBits low S ts t) :
    RowsOn (filled lagrange skip pinned packing ω node leaf saltBits low S ts) words es := by
  intro e he
  by_cases l0 : e.level = 0
  · simp only [l0, ↓reduceIte]
    rcases hf : fill lagrange skip pinned packing ω node leaf saltBits low S ts e.pos with _ | r
    · exact absurd ⟨e, sub e he, l0, opens e he, hf⟩ nl
    · by_cases hr : r = e.row
      · simp only [filled, hf, hr, Option.getD_some]
      · exact absurd ⟨e, sub e he, l0, opens e he, r, hf, hr⟩ nb
  · simp only [l0, ↓reduceIte]
    by_contra hr
    exact nu ⟨e, sub e he, l0, opens e he, hr⟩

/-- An accepted opening's entries verify. -/
theorem opening_opens [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest)
    (bit : (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true) :
    ∀ e ∈ entries (levelsOf packing ω low S cap b r c o) o, e.opens node leaf saltBits = true := by
  rw [checkOpening_levels, Bool.and_eq_true] at bit
  exact entries_open node leaf saltBits _ o bit.2

/-- **The cover of one draw**: an accepted transcript, with no listed table satisfying the constraints, is broken,
    unbound or lost, or a listed table's region fails while the link holds of it, or both repetitions are `Bad`. -/
theorem session_cover [DecidableEq E] [DecidableEq Digest] (s : CircuitStatement D commit)
    (ts : List (Transcript (E := E) (Digest := Digest) (constraints s)))
    (words : Nat → List Digest → Nat → List Word) (list : List (Table (constraints s)))
    (t : Transcript (E := E) (Digest := Digest) (constraints s))
    (acc : flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node)
      (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints) s t.2
      t.1 = true)
    (none : ∀ z ∈ list, ¬ Satisfies (constraints s) z) :
    let w₀ := filled lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts
    let links := link (constraints s) t.1.points
    Broken lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t ∨
      Unbound lagrange skip pinned packing ω node leaf saltBits low (constraints s) words t ∨
      Lost lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t ∨
      LinkAny (constraints s) list links ∨
      (Bad lagrange skip pinned packing ω node leaf saltBits low (constraints s) t.2.root list w₀ words links t.2.first
          t.1.first ∧
        Bad lagrange skip pinned packing ω node leaf saltBits low (constraints s) t.2.root list w₀ words links t.2.second
          t.1.second) := by
  intro w₀ links
  by_cases nb : Broken lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t
  · exact .inl nb
  by_cases nu : Unbound lagrange skip pinned packing ω node leaf saltBits low (constraints s) words t
  · exact .inr (.inl nu)
  by_cases nl : Lost lagrange skip pinned packing ω node leaf saltBits low (constraints s) ts t
  · exact .inr (.inr (.inl nl))
  refine .inr (.inr (.inr ?_))
  obtain ⟨a₁, a₂⟩ := flock_accepts lagrange skip pinned packing ω node leaf saltBits low D commit constraints s t.2 t.1 acc
  have c₁ := rep_cover lagrange skip pinned packing ω node leaf saltBits low _ _ list w₀ words links _ _ _ a₁
    (rows_on lagrange skip pinned packing ω node leaf saltBits low _ ts words t _
      (fun e he => List.mem_append_left _ he) (opening_opens packing ω node leaf saltBits low _ _ _ _ _ _ a₁.2.2.2)
      nb nu nl) none
  have c₂ := rep_cover lagrange skip pinned packing ω node leaf saltBits low _ _ list w₀ words links _ _ _ a₂
    (rows_on lagrange skip pinned packing ω node leaf saltBits low _ ts words t _
      (fun e he => List.mem_append_right _ he) (opening_opens packing ω node leaf saltBits low _ _ _ _ _ _ a₂.2.2.2)
      nb nu nl) none
  rcases c₁ with b₁ | l
  · rcases c₂ with b₂ | l
    · exact .inr ⟨b₁, b₂⟩
    · exact .inl l
  · exact .inl l


/-- **Flock's knowledge soundness, from the layer below.** Hypotheses by kind. Of the statement: `decodes`. Of the
    list decoder: `complete` within `radius`, `few` at most `list` tables. Of the extractor's cost: `cheap`. Of the
    draws: `frontSound`, `linkSound`, `openingSound`, each at the order law `Ordered`. No cryptographic assumption:
    collisions are the broken and unbound counts. -/
theorem knowledge_sound [DecidableEq E] [DecidableEq Digest] (s : CircuitStatement D commit)
    (Ordered : ∀ S : Constraints, (RepetitionCoins E S → RepetitionResponse Digest E E S) → Prop)
    (decodeList : (s : CircuitStatement D commit) → (Nat → List Word) → List (Table (constraints s)))
    (radius list : Nat) (points : List (LinkPoints E (constraints s)))
    (coins : List (RepetitionCoins E (constraints s))) (seeds : List (List (SessionCoins E (constraints s))))
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (Transcript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Soundness.Errors)
    (decodes : DecodeCorrect D eval commit constraints decode)
    (complete : ListComplete packing ω (constraints s) radius (decodeList s))
    (few : ∀ w, (decodeList s w).length ≤ list)
    (cheap : efficient fun _ => extractor D commit constraints decode lagrange skip pinned packing ω node leaf saltBits
      low decodeList s)
    (frontSound : FrontSound lagrange skip pinned packing (constraints s) (Ordered _) coins
      (e.zerocheck + e.lincheck + e.ringSwitch))
    (linkSound : LinkSound (constraints s) points e.link)
    (openingSound : OpeningSound lagrange skip pinned packing ω node leaf saltBits low (constraints s) (Ordered _) radius
      coins e.opening) :
    Soundness.KnowledgeSoundness D eval commit constraints lagrange skip pinned packing ω node leaf saltBits low Ordered s
      points coins seeds efficient e list := by
  refine ⟨fun _ seed => extractor D commit constraints decode lagrange skip pinned packing ω node leaf saltBits low
    decodeList s seed, cheap, fun P _ => ?_⟩
  intro words
  let w₀ := fun k : List (SessionCoins E (constraints s)) => filled lagrange skip pinned packing ω node leaf saltBits low (constraints s) (P.reruns k)
  let L := fun k => decodeList s (w₀ k)
  let bad := fun (k : List (SessionCoins E (constraints s))) (p : LinkPoints E (constraints s)) (m : RepetitionResponse Digest E E (constraints s))
    (c : RepetitionCoins E (constraints s)) =>
    Bad lagrange skip pinned packing ω node leaf saltBits low (constraints s) P.root (L k) (w₀ k) words (link (constraints s) p) m c
  let rest := fun (d : SessionCoins E (constraints s) × List (SessionCoins E (constraints s))) =>
    LinkAny (constraints s) (L d.2) (link (constraints s) d.1.points) ∨
      (bad d.2 d.1.points (P.respond d.1).first d.1.first ∧ bad d.2 d.1.points (P.respond d.1).second d.1.second)
  let eRep := list * (e.zerocheck + e.lincheck + e.ringSwitch) + e.opening
  -- The cover, draw by draw.
  refine (hits.mono _ (b := fun d =>
      Broken lagrange skip pinned packing ω node leaf saltBits low (constraints s) (P.reruns d.2) (P.fresh d.1) ∨
      Unbound lagrange skip pinned packing ω node leaf saltBits low (constraints s) words (P.fresh d.1) ∨
      Lost lagrange skip pinned packing ω node leaf saltBits low (constraints s) (P.reruns d.2) (P.fresh d.1) ∨ rest d) ?cov).trans ?_
  case cov =>
      intro d ⟨acc, fails⟩
      have none : ∀ z ∈ L d.2, ¬ Satisfies (constraints s) z := by
        intro z zl sat
        apply fails
        show ∃ w', (extractor D commit constraints decode lagrange skip pinned packing ω node leaf saltBits low
          decodeList s d.2).extract (fun c => P.fresh c) = some w' ∧ _
        rw [extractor, extract_rerunAll]
        rcases hf : (L d.2).find? (fun z => decide (Satisfies (constraints s) z)) with _ | z'
        · exact absurd (decide_eq_true sat) (List.find?_eq_none.mp hf z zl)
        · have hs := List.find?_some hf
          refine ⟨decode s z', ?_, decodes s z' (by simpa using hs)⟩
          show ((decodeList s (w₀ d.2)).find? _).map (decode s) = _
          rw [show decodeList s (w₀ d.2) = L d.2 from rfl, hf]
          rfl
      have c := session_cover lagrange skip pinned packing ω node leaf saltBits low D commit constraints s
        (P.reruns d.2) words (L d.2) (P.fresh d.1) acc none
      simp only [Run.fresh, P.root_first] at c
      exact c
  refine (hits_or _ _ _).trans ?_
  refine (Nat.add_le_add_left (hits_or _ _ _) _).trans ?_
  refine (Nat.add_le_add_left (Nat.add_le_add_left (hits_or _ _ _) _) _).trans ?_
  suffices hR : hits (Soundness.sessionDraws points coins seeds) rest ≤
      e.bound points.length coins.length seeds.length list by omega
  -- The rest, seed by seed.
  unfold Soundness.sessionDraws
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
      have one : ∀ (resp : RepetitionCoins E (constraints s) → RepetitionResponse Digest E E (constraints s)), Ordered (constraints s) resp →
          hits coins (fun c => bad k p (resp c) c) ≤ eRep := by
        intro resp ord
        refine (hits_or _ _ _).trans ?_
        rw [Nat.add_comm]
        refine Nat.add_le_add ?_ (openingSound (decodeList s) complete P.root (link (constraints s) p) resp ord (w₀ k) words)
        refine (hits.union coins (L k) _ (fun _ => e.zerocheck + e.lincheck + e.ringSwitch) fun z _ => ?_).trans ?_
        · by_cases fi : FalseIn (constraints s) z (link (constraints s) p)
          · exact (hits.mono _ fun c h => h.2).trans (frontSound (link (constraints s) p) resp ord z fi)
          · exact (hits.zero _ fun c _ h => fi h.1).le.trans (Nat.zero_le _)
        · rw [sum_const]; exact Nat.mul_le_mul_right _ (few _)
      exact hits_product coins coins (fun r₁ r₂ => bad k p (P.respond ⟨p, r₁, r₂⟩).first r₁)
        (fun r₁ r₂ => bad k p (P.respond ⟨p, r₁, r₂⟩).second r₂) eRep eRep
        (fun r₁ r₂ r₂' => by rw [P.first_before p r₁ r₂ r₂'])
        (fun r₂ => one _ (P.ordered_first p r₂)) (fun r₁ => one _ (P.ordered_second p r₁))
  refine (sum_le seeds perSeed).trans (Nat.le_of_eq ?_)
  rw [sum_const]
  simp only [Soundness.Errors.bound, eRep]
  ring

end headline

end Constructions.FlockTyped
