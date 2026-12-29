import constructions.Spot.Sound
import constructions.Common.Break
import security.Proofs.Protocols.SPOT.Extracted

/-! The stages over a circuit: blocks refined depth by depth, the entries each reply commits, and the
    reference trace of every block. `forced` and `explained` discharge the two hypotheses of `sound`
    for Core's `CircuitStatement`, so `headline` speaks of blocks that are locally correct.

    A block of depth k is sampled by challenge k+1. Its reference trace is its parent's on the
    parent's boundary and the tables' elsewhere, so it is fixed by the first k challenges. -/
set_option autoImplicit false
namespace Constructions.Spot
open Verity Verity.Security Common
variable {C B Q : Type} {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}

/-- The blocks of every depth: the gates of each, and its parent when it refines one. -/
structure Blocks (D : CircuitDescription Op) (B : Type) where
  gates : B → D.Gate → Prop
  parent : B → Option B

namespace Blocks
variable (K : Blocks D B)

def kid (b b' : B) : Prop := K.parent b' = some b

/-- The ancestor n depths above a block. -/
def up : Nat → B → Option B
  | 0, b => some b
  | n+1, b => (K.parent b).bind (up n)

end Blocks

/-- Every block selected before the last stage is the disjoint union of its children. -/
def Refined (d : Design C B) (K : Blocks D B) (stages : Nat) : Prop :=
  ∀ h c S, h.length + 1 < stages → d.selected (h ++ [c]) = some S → ∀ b ∈ S,
    (∀ g, K.gates b g ↔ ∃ b', K.kid b b' ∧ K.gates b' g) ∧
    ∀ b' b'' g, K.kid b b' → K.kid b b'' → K.gates b' g → K.gates b'' g → b' = b''

private theorem take_of_take {H H' : List C} {m j : Nat} (same : H.take m = H'.take m) (le : j ≤ m) :
    H.take j = H'.take j := by
  have := congrArg (List.take j) same
  rwa [List.take_take, List.take_take, Nat.min_eq_left le] at this

theorem table_default {entries : List (Entry D.Gate width)} {r : Entry D.Gate width → Option (List Bool)}
    {default : D.Trace} {g : D.Gate} (none : ∀ e ∈ entries, g ∉ e.1.gates) :
    Sampled.table entries r default g = default g := by
  unfold Sampled.table
  split
  · next h => exact absurd h.choose_spec.2 (none _ h.choose_spec.1)
  · rfl

theorem table_listed {entries : List (Entry D.Gate width)} {r : Entry D.Gate width → Option (List Bool)}
    {default default' : D.Trace} {g : D.Gate} (some : ∃ e ∈ entries, g ∈ e.1.gates) :
    Sampled.table entries r default g = Sampled.table entries r default' g := by
  unfold Sampled.table
  rw [dite_eq_left some, dite_eq_left some]

section Trace
variable (table : List C → List (Entry D.Gate width))
  (ref : List C → List (List C) → Entry D.Gate width → Option (List Bool)) (coins : List (List C))

/-- The trace that reads the tables committed after the first i to i+n challenges of H, each entry
    as its reference and an earlier table before a later one; false where no entry lists the gate. -/
noncomputable def seen : Nat → Nat → List C → D.Trace
  | 0, i, H => Sampled.table (table (H.take i)) (ref (H.take i) (coins.drop i)) fun _ => false
  | n+1, i, H => Sampled.table (table (H.take i)) (ref (H.take i) (coins.drop i)) (seen n (i+1) H)

theorem seen_congr {H H' : List C} (n i : Nat) (same : H.take (i + n) = H'.take (i + n)) :
    seen table ref coins n i H = seen table ref coins n i H' := by
  induction n generalizing i with
  | zero => rw [seen, seen, take_of_take same (show i ≤ i + 0 from Nat.le_refl _)]
  | succ n ih =>
    rw [seen, seen, take_of_take same (Nat.le_add_right _ _), ih (i + 1) (by rwa [Nat.add_right_comm])]

/-- Where every reference of an entry is τ on its gates and no other entry lists the gate, the
    trace is τ there. -/
theorem seen_at {H : List C} {e : Entry D.Gate width} {g : D.Gate} {τ : D.Trace} (hg : g ∈ e.1.gates)
    (n i j : Nat) (lo : i ≤ j) (hi : j ≤ i + n) (he : e ∈ table (H.take j))
    (unique : ∀ j', i ≤ j' → j' ≤ i + n → ∀ e' ∈ table (H.take j'), g ∈ e'.1.gates → e' = e)
    (refs : ∀ j', i ≤ j' → j' ≤ i + n → e ∈ table (H.take j') →
      ref (H.take j') (coins.drop j') e = some (e.1.gates.map τ)) :
    seen table ref coins n i H g = τ g := by
  induction n generalizing i with
  | zero =>
    have : j = i := by omega
    subst this
    rw [seen]
    exact Sampled.table_at he hg (unique j (Nat.le_refl _) (by omega)) (refs j (Nat.le_refl _) (by omega) he)
  | succ n ih =>
    rw [seen]
    by_cases here : e ∈ table (H.take i)
    · exact Sampled.table_at here hg (unique i (Nat.le_refl _) (by omega)) (refs i (Nat.le_refl _) (by omega) here)
    · rw [table_default fun e' he' hg' => here (unique i (Nat.le_refl _) (by omega) e' he' hg' ▸ he')]
      have next : i + 1 ≤ j := by
        rcases Nat.lt_or_ge i j with lt | ge
        · exact lt
        · have : j = i := by omega
          rw [this] at he
          exact absurd he here
      exact ih (i + 1) next (by omega) (fun j' a b => unique j' (by omega) (by omega))
        fun j' a b => refs j' (by omega) (by omega)

variable (K : Blocks D B)

/-- The reference trace of a block of depth k: its parent's on the parent's boundary and the
    tables' elsewhere (Core's `refine`, once for each depth). It reads the first k challenges. -/
noncomputable def io : Nat → List C → B → D.Trace
  | 0, H, _ => seen table ref coins 0 0 H
  | k+1, H, b => match K.parent b with
    | some p => Sampled.refine D (K.gates p) (io k H p) (seen table ref coins (k + 1) 0 H)
    | none => seen table ref coins (k + 1) 0 H

theorem io_congr {H H' : List C} (k : Nat) (b : B) (same : H.take k = H'.take k) :
    io table ref coins K k H b = io table ref coins K k H' b := by
  induction k generalizing b with
  | zero => rw [io, io, seen_congr table ref coins (H := H) (H' := H') 0 0 (by simp)]
  | succ k ih =>
    rw [io, io, seen_congr table ref coins (H := H) (H' := H') (k + 1) 0 (by rw [Nat.zero_add]; exact same)]
    cases K.parent b with
    | none => rfl
    | some p => simp only [ih p (take_of_take same (Nat.le_succ k))]

/-- The trace of a block is τ at a gate where the tables' traces from depth i on are τ and that is
    on the boundary of no ancestor above depth i. -/
theorem io_at {H : List C} {g : D.Gate} {τ : D.Trace} (k i : Nat) (b : B) (le : i ≤ k)
    (later : ∀ m, i ≤ m → m ≤ k → seen table ref coins m 0 H g = τ g)
    (inside : ∀ m, m < i → ∀ a, K.up (k - m) b = some a → ¬D.boundary (K.gates a) g) :
    io table ref coins K k H b g = τ g := by
  induction k generalizing b with
  | zero => rw [io]; exact later 0 (by omega) (Nat.le_refl _)
  | succ k ih =>
    rw [io]
    cases parent : K.parent b with
    | none => exact later (k + 1) le (Nat.le_refl _)
    | some p =>
      show Sampled.refine D (K.gates p) _ _ g = τ g
      unfold Sampled.refine
      split
      · next edge =>
        have small : i ≤ k := Nat.le_of_not_lt fun big =>
          inside k big p (by simp [Blocks.up, parent]) edge
        refine ih p small (fun m a b => later m a (by omega)) fun m lt a at_ => inside m lt a ?_
        rw [show k + 1 - m = (k - m) + 1 by omega, Blocks.up, parent]
        exact at_
      · exact later (k + 1) le (Nat.le_refl _)

variable (eval : ∀ {n}, Op n → Bits n → Bool)

/-- The incorrect blocks at the depth the next challenge samples: those not locally correct at
    their reference trace. -/
def bad (h : List C) (b : B) : Prop :=
  incorrect D eval (fun g => some (io table ref coins K h.length h b g)) K.gates b

/-- ONE execution, no assumption. A selected incorrect block has an incorrect child, whatever the
    tables and references: Core's `refinement_iff`, once for each depth. -/
theorem forced {d : Design C B} {stages : Nat} (refined : Refined d K stages) :
    Forced d K.kid stages (bad table ref coins K eval) := by
  intro h c S short sel b hb isBad
  obtain ⟨cover, apart⟩ := refined h c S short sel b hb
  refine Classical.byContradiction fun none => isBad ?_
  refine (refinement_iff D eval _ (K.gates b) (fun j : {b' // K.kid b b'} => K.gates j.1)
    (fun g => (cover g).trans ⟨fun ⟨b', k, g'⟩ => ⟨⟨b', k⟩, g'⟩, fun ⟨j, g'⟩ => ⟨j.1, j.2, g'⟩⟩)
    fun i j g hi hj => Subtype.ext (apart i.1 j.1 g i.2 j.2 hi hj)).mpr
    ⟨fun g => some (Sampled.refine D (K.gates b) (io table ref coins K h.length h b)
      (seen table ref coins (h.length + 1) 0 (h ++ [c])) g), fun g edge => by simp [Sampled.refine, edge], fun j => ?_⟩
  refine Classical.byContradiction fun wrong => none ⟨j.1, j.2, fun right => wrong ?_⟩
  have child : io table ref coins K (h ++ [c]).length (h ++ [c]) j.1 =
      Sampled.refine D (K.gates b) (io table ref coins K h.length h b)
        (seen table ref coins (h.length + 1) 0 (h ++ [c])) := by
    rw [List.length_append, List.length_singleton, io, show K.parent j.1 = some b from j.2]
    simp only [io_congr table ref coins K h.length b (H := h ++ [c]) (H' := h) (by simp)]
  rw [child] at right
  exact right

end Trace

/-- Core's `Collision` of a commitment at a slot, in the one form (`Common.Collision.ofCore`). -/
abbrev SlotCollision {Blind : Type} {width : Nat} (commit : Commitment Blind width) :=
  Common.Collision fun (x : Nat × Bits width) (v : (n : Nat) × Bits n) (r : Blind) => commit x.1 v.2 r = x.2

/-- What the base argument's extractor returns on each run, for each block: the statement SPOT
    selects for it (its gates, and ports that depend on the challenges alone) and a witness that
    holds, or none. -/
structure Extracted (Q : Type) (K : Blocks D B) (commit : Commitment Blind width)
    (eval : ∀ {n}, Op n → Bits n → Bool) (C : Type) where
  ports : List C → B → Ports D.Gate width
  witness : (u : List C × Q) → (b : B) →
    Option (⟨K.gates b, ports u.1 b⟩ : CircuitStatement D commit).Witness
  holds : ∀ u b a, witness u b = some a → CircuitStatement.Holds _ eval a

/-- The entry is committed after some of the challenges H. -/
def Listed (table : List C → List (Entry D.Gate width)) (H : List C) (e : Entry D.Gate width) : Prop :=
  ∃ i, i ≤ H.length ∧ e ∈ table (H.take i)

namespace Extracted
variable {K : Blocks D B} {commit : Commitment Blind width} {eval : ∀ {n}, Op n → Bits n → Bool}
  (x : Extracted Q K commit eval C) (d : Design C B)

open Classical in
/-- What the run's extracted witnesses read at one entry, one value for each selected block whose
    statement lists it. -/
noncomputable def readings (u : List C × Q) (e : Entry D.Gate width) : List (List Bool) :=
  ((d.selected u.1).getD []).flatMap fun b => match x.witness u b with
    | some a => if e ∈ x.ports u.1 b then [e.1.gates.map a.trace] else []
    | none => []

/-- The value the run exhibits for an entry. -/
noncomputable def value (e : Entry D.Gate width) (u : List C × Q) : Option (List Bool) :=
  (x.readings d u e).head?

/-- The selection fails, or extraction failed for a selected block. -/
def lost (u : List C × Q) : Prop := ∀ S, d.selected u.1 = some S → ∃ b ∈ S, x.witness u b = none

theorem mem_readings {u : List C × Q} {e : Entry D.Gate width} {r : List Bool} :
    r ∈ x.readings d u e ↔ ∃ b ∈ (d.selected u.1).getD [], ∃ a, x.witness u b = some a ∧
      e ∈ x.ports u.1 b ∧ r = e.1.gates.map a.trace := by
  unfold readings
  simp only [List.mem_flatMap]
  constructor
  · rintro ⟨b, hb, mem⟩
    split at mem
    · next a ha =>
      split at mem
      · exact ⟨b, hb, a, ha, by assumption, List.mem_singleton.mp mem⟩
      · simp at mem
    · simp at mem
  · rintro ⟨b, hb, a, ha, he, rfl⟩
    exact ⟨b, hb, by rw [ha]; simp [he]⟩

open Classical in
/-- **The collision two extracted witnesses hold**: those of block b in run u and of block b' in run u',
    where both statements list the entry and the witnesses read it differently (Core's
    `CircuitStatement.Holds.entry_collision`). -/
noncomputable def findEntryBreak (u u' : List C × Q) (e : Entry D.Gate width) (b b' : B) : Option (SlotCollision commit) :=
  match h : x.witness u b, h' : x.witness u' b' with
  | some a, some a' =>
    if two : e ∈ x.ports u.1 b ∧ e ∈ x.ports u'.1 b' ∧ e.1.gates.map a.trace ≠ e.1.gates.map a'.trace then
      some (.ofCore ((x.holds u b a h).entry_collision (x.holds u' b' a' h') two.1 two.2.1 two.2.2))
    else none
  | _, _ => none

theorem findEntryBreak_isSome {u u' : List C × Q} {e : Entry D.Gate width} {b b' : B} :
    (x.findEntryBreak u u' e b b').isSome = true ↔ ∃ a a', x.witness u b = some a ∧ x.witness u' b' = some a' ∧
      e ∈ x.ports u.1 b ∧ e ∈ x.ports u'.1 b' ∧ e.1.gates.map a.trace ≠ e.1.gates.map a'.trace := by
  unfold findEntryBreak
  split
  · next a a' h h' =>
    constructor
    · intro some_
      split at some_
      · next two => exact ⟨a, a', h, h', two⟩
      · cases some_
    · rintro ⟨w, w', hw, hw', two⟩
      cases h.symm.trans hw
      cases h'.symm.trans hw'
      rw [dite_eq_left two]
      rfl
  · next none_ =>
    exact ⟨fun f => (by cases f), fun ⟨a, a', h, h', _⟩ => (none_ a a' h h').elim⟩

/-- **The finder inside one run**: the first entry committed along the run's challenges that two of its
    own extracted witnesses read two ways, as a collision of the commitment. -/
noncomputable def findBreak (table : List C → List (Entry D.Gate width)) : Finder (List C × Q) (SlotCollision commit) := fun u =>
  ((List.range (u.1.dropLast.length + 1)).flatMap fun i => table (u.1.dropLast.take i)).findSome? fun e =>
    ((d.selected u.1).getD []).findSome? fun b => ((d.selected u.1).getD []).findSome? fun b' => x.findEntryBreak u u e b b'

/-- The finder `findBreak` returns a collision on this run. -/
def twofold (table : List C → List (Entry D.Gate width)) : List C × Q → Prop := Finder.Finds (x.findBreak d table)

/-- It does exactly where the run's own witnesses read one committed entry two ways. -/
theorem twofold_iff {table : List C → List (Entry D.Gate width)} {u : List C × Q} : x.twofold d table u ↔
    ∃ e, Listed table u.1.dropLast e ∧ ∃ v v', v ∈ x.readings d u e ∧ v' ∈ x.readings d u e ∧ v ≠ v' := by
  unfold twofold Finder.Finds findBreak
  simp only [List.findSome?_isSome_iff, findEntryBreak_isSome, mem_readings, Listed, List.mem_flatMap, List.mem_range, Nat.lt_succ_iff]
  constructor
  · rintro ⟨e, listed, b, hb, b', hb', a, a', h, h', p, p', differ⟩
    exact ⟨e, listed, _, _, ⟨b, hb, a, h, p, rfl⟩, ⟨b', hb', a', h', p', rfl⟩, differ⟩
  · rintro ⟨e, listed, _, _, ⟨b, hb, a, h, p, rfl⟩, ⟨b', hb', a', h', p', rfl⟩, differ⟩
    exact ⟨e, listed, b, hb, b', hb', a, a', h, h', p, p', differ⟩

open Classical in
/-- The first selected block whose witness reads the entry. -/
noncomputable def reader (e : Entry D.Gate width) (u : List C × Q) : Option B :=
  ((d.selected u.1).getD []).find? fun b => (x.witness u b).isSome && decide (e ∈ x.ports u.1 b)

/-- The value a run exhibits for an entry is what that block's witness reads. -/
theorem value_reader {e : Entry D.Gate width} {u : List C × Q} {v : List Bool} : x.value d e u = some v ↔
    ∃ b a, x.reader d e u = some b ∧ x.witness u b = some a ∧ e ∈ x.ports u.1 b ∧ v = e.1.gates.map a.trace := by
  unfold value readings reader
  induction (d.selected u.1).getD [] with
  | nil => simp
  | cons b l ih =>
    rw [List.flatMap_cons, List.find?_cons]
    cases found : x.witness u b with
    | none => simpa [found] using ih
    | some a =>
      by_cases lists : e ∈ x.ports u.1 b
      · simp only [lists, ↓reduceIte, List.cons_append, List.head?_cons, Option.isSome_some, decide_true, Bool.and_self]
        constructor
        · intro same
          exact ⟨b, a, rfl, found, lists, (Option.some.inj same).symm⟩
        · rintro ⟨_, a', same, found', -, rfl⟩
          cases same
          cases found.symm.trans found'
          rfl
      · simpa [found, lists] using ih

/-- **The finder over two runs** of the same prover: the collision in the values the two exhibit for one
    entry. -/
noncomputable def findPairBreak (e : Entry D.Gate width) : Finder ((List C × Q) × (List C × Q)) (SlotCollision commit) := fun p =>
  (x.reader d e p.1).bind fun b => (x.reader d e p.2).bind fun b' => x.findEntryBreak p.1 p.2 e b b'

/-- It returns one exactly where the two runs exhibit different values. ONE pair of runs. -/
theorem findPairBreak_finds {e : Entry D.Gate width} {p : (List C × Q) × (List C × Q)} :
    Finder.Finds (x.findPairBreak d e) p ↔ collide (x.value d e) p := by
  unfold Finder.Finds findPairBreak collide
  constructor
  · intro found
    obtain ⟨c, h⟩ := Option.isSome_iff_exists.mp found
    obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨b', hb', h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨a, a', w, w', l, l', differ⟩ := (x.findEntryBreak_isSome).mp (Option.isSome_iff_exists.mpr ⟨c, h⟩)
    exact ⟨_, _, (x.value_reader d).mpr ⟨b, a, hb, w, l, rfl⟩, (x.value_reader d).mpr ⟨b', a', hb', w', l', rfl⟩, differ⟩
  · rintro ⟨_, _, hv, hv', differ⟩
    obtain ⟨b, a, hb, w, l, rfl⟩ := (x.value_reader d).mp hv
    obtain ⟨b', a', hb', w', l', rfl⟩ := (x.value_reader d).mp hv'
    rw [hb, hb']
    exact (x.findEntryBreak_isSome).mpr ⟨a, a', w, w', l, l', differ⟩

/-- COUNT, no assumption. The pairs of runs that share an entry and exhibit two values for it are those
    on which the finder `findPairBreak` returns a collision. -/
theorem colliding_pairs (trials : List Q) : colliding (x.value d) trials =
    fun s => hits (twice (extend s.1.1 s.1.2 trials)) (Finder.Finds (x.findPairBreak d s.2)) :=
  funext fun _ => hits_congr _ fun _ _ => (x.findPairBreak_finds d).symm

/-- A run that selects at most one block reads each entry at most one way. -/
theorem not_twofold {table : List C → List (Entry D.Gate width)} {u : List C × Q}
    (single : ((d.selected u.1).getD []).length ≤ 1) : ¬x.twofold d table u := by
  rw [twofold_iff]
  rintro ⟨e, -, v, v', hv, hv', differ⟩
  refine differ ?_
  rw [mem_readings] at hv hv'
  obtain ⟨b, hb, a, ha, -, rfl⟩ := hv
  obtain ⟨b', hb', a', ha', -, rfl⟩ := hv'
  have same : b = b' := by
    generalize (d.selected u.1).getD [] = l at single hb hb'
    match l, single, hb, hb' with
    | [_], _, hb, hb' => rw [List.mem_singleton.mp hb, List.mem_singleton.mp hb']
    | _ :: _ :: _, single, _, _ => simp at single
  subst same
  rw [ha] at ha'
  cases ha'
  rfl

end Extracted

section Explained
variable (d : Design C B) (K : Blocks D B) {commit : Commitment Blind width}
  {eval : ∀ {n}, Op n → Bits n → Bool} (x : Extracted Q K commit eval C)
  (table : List C → List (Entry D.Gate width))
  (ref : List C → List (List C) → Entry D.Gate width → Option (List Bool)) (coins : List (List C))

/-- Every statement lists each gate on its block's boundary in a port. -/
def Ported : Prop :=
  ∀ cs ∈ vectors coins, ∀ S, d.selected cs = some S → ∀ b ∈ S, ∀ g,
    D.boundary (K.gates b) g → ∃ p ∈ x.ports cs b, g ∈ p.1.gates

/-- The committed entries along a sequence of challenges. Each gate lies in at most one of them,
    and each port of a selected statement is one of them, committed after i challenges and holding
    no gate on the boundary of the block's ancestors above depth i: what crosses the boundary of a
    block is committed before the challenge that samples it. -/
structure Tables : Prop where
  separate : ∀ cs ∈ vectors coins, ∀ e e', Listed table cs.dropLast e → Listed table cs.dropLast e' →
    ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e' = e
  shared : ∀ cs ∈ vectors coins, ∀ S, d.selected cs = some S → ∀ b ∈ S, ∀ p ∈ x.ports cs b,
    ∃ i, i ≤ cs.dropLast.length ∧ p ∈ table (cs.dropLast.take i) ∧ ∀ g ∈ p.1.gates, ∀ m, m < i →
      ∀ a, K.up (cs.dropLast.length - m) b = some a → ¬D.boundary (K.gates a) g

/-- Some witness of the block's statement holds and reads every port as the block's reference
    trace does. -/
def Explained (cs : List C) (b : B) : Prop :=
  ∃ a : (⟨K.gates b, x.ports cs b⟩ : CircuitStatement D commit).Witness, CircuitStatement.Holds _ eval a ∧
    CircuitStatement.Reads _ a (io table ref coins K cs.dropLast.length cs.dropLast b)

/-- The selection fails, or no witness explains some selected block. -/
def Unexplained (cs : List C) : Prop :=
  ∀ S, d.selected cs = some S → ∃ b ∈ S, ¬Explained K x table ref coins cs b

variable {d K x table ref coins}

/-- ONE execution. An explained block is locally correct at its reference trace. -/
theorem Explained.correct (ported : Ported d K x coins) {cs : List C} (mem : cs ∈ vectors coins)
    {S : List B} (sel : d.selected cs = some S) {b : B} (hb : b ∈ S)
    (explained : Explained K x table ref coins cs b) : ¬bad table ref coins K eval cs.dropLast b := by
  obtain ⟨a, holds, reads⟩ := explained
  refine fun wrong => wrong (holds.locally_correct reads fun g edge => ?_)
  obtain ⟨p, hp, inPort⟩ := ported cs mem S sel b hb g edge
  obtain ⟨i, rfl⟩ := List.get_of_mem hp
  exact ⟨i, inPort⟩

/-- ONE execution, no assumption on the prover. On a run that reads no committed entry two ways and
    departs from no reference, every witness extracted for a selected block explains the block. -/
theorem explained (T : Tables d K x table coins) {trials : List Q} {u : List C × Q}
    (mem : u ∈ joint coins trials) (single : ¬x.twofold d table u)
    (follows : ¬Strays table (x.value d) ref coins [] u) {S : List B} (sel : d.selected u.1 = some S)
    {b : B} (hb : b ∈ S) {a : (⟨K.gates b, x.ports u.1 b⟩ : CircuitStatement D commit).Witness}
    (found : x.witness u b = some a) : Explained K x table ref coins u.1 b := by
  refine ⟨a, x.holds u b a found, fun p => ?_⟩
  obtain ⟨t, ht, at_⟩ := List.mem_flatMap.mp mem
  obtain ⟨q, -, rfl⟩ := List.mem_map.mp at_
  have run : t ∈ vectors coins := ht
  have long := length_of_mem_vectors run
  simp only [List.nil_append] at *
  let e := (x.ports t b).get p
  have he : e ∈ x.ports t b := List.get_mem _ _
  obtain ⟨i, le, inTable, inside⟩ := T.shared t run S sel b hb e he
  have reading : e.1.gates.map a.trace ∈ x.readings d (t, q) e :=
    (x.mem_readings d).mpr ⟨b, by rw [sel]; exact hb, a, found, he, rfl⟩
  have shown : x.value d e (t, q) = some (e.1.gates.map a.trace) := by
    obtain ⟨r, hr⟩ : ∃ r, x.value d e (t, q) = some r := Option.isSome_iff_exists.mp (by
      unfold Extracted.value
      cases h : x.readings d (t, q) e with
      | nil => rw [h] at reading; simp at reading
      | cons => rfl)
    rw [hr]
    exact congrArg some (Classical.byContradiction fun differ =>
      single ((x.twofold_iff d).mpr ⟨e, ⟨i, le, inTable⟩, r, _, List.mem_of_head? hr, reading, differ⟩))
  have prefix_ (j : Nat) (hj : j ≤ t.dropLast.length) : t.dropLast.take j = t.take j := by
    rw [List.dropLast_eq_take, List.take_take, Nat.min_eq_left (by simpa using hj)]
  have refs (j : Nat) (hj : j ≤ t.dropLast.length) (at_ : e ∈ table (t.dropLast.take j)) :
      ref (t.dropLast.take j) (coins.drop j) e = some (e.1.gates.map a.trace) := by
    rw [prefix_ j hj] at at_ ⊢
    refine Classical.byContradiction fun ne => follows ?_
    have := strays_of (table := table) (value := x.value d) (ref := ref) coins [] t q long j
      (by simp at hj; omega) (by simpa using at_) (by
        simp only [List.nil_append]
        exact ⟨_, shown, fun same => ne same.symm⟩)
    simpa using this
  funext k
  have hg : e.1.gates.get k ∈ e.1.gates := List.get_mem _ _
  refine (io_at table ref coins K _ i b le (fun m lo hi => seen_at table ref coins hg m 0 i (Nat.zero_le _)
    (by omega) inTable (fun j' _ le' e' he' hg' => T.separate t run e e' ⟨i, le, inTable⟩
      ⟨j', by omega, he'⟩ _ hg hg') fun j' _ le' => refs j' (by omega)) (inside _ hg)).symm

end Explained

section Count
variable {d : Design C B} {K : Blocks D B} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op n → Bits n → Bool} {x : Extracted Q K commit eval C}
  {table : List C → List (Entry D.Gate width)}
  {ref : List C → List (List C) → Entry D.Gate width → Option (List Bool)} {coins : List (List C)}
  {harmful : (B → Prop) → Prop} {n : Nat}

/-- **SPOT over a sequence of stages, for a circuit.** COUNT over the runs: every sequence of
    challenges under every trial. Any prover and any base argument: `accepted` is any event and
    `x` whatever the base argument's extractor returns. Let β count the runs that depart from a
    reference. Then β² is at most the number of entries times the pairs of runs that share an entry
    and on which the finder `findPairBreak` returns a collision; the runs accepted with a selected block
    unexplained are at most those accepted with extraction failed, those on which the finder `findBreak`
    returns a collision, and β; and either the
    blocks incorrect at the reference trace of the declaration's entries are not harmful, or the
    accepted runs are at most n for each trial and the same three terms. -/
theorem headline (coverage : Coverage d K.kid coins harmful n) (refined : Refined d K coins.length)
    (T : Tables d K x table coins) (ported : Ported d K x coins) (trials : List Q)
    (few : Few table (x.value d) trials ref coins) (accepted : List C × Q → Prop) :
    let β := hits (joint coins trials) (Strays table (x.value d) ref coins [])
    let lost := hits (joint coins trials) fun u => accepted u ∧ x.lost d u
    let twofold := hits (joint coins trials) (x.twofold d table)
    β * β ≤ (slots table coins []).length * ((slots table coins []).map fun s =>
        hits (twice (extend s.1.1 s.1.2 trials)) (Finder.Finds (x.findPairBreak d s.2))).sum ∧
      hits (joint coins trials) (fun u => accepted u ∧ Unexplained d K x table ref coins u.1) ≤
        lost + twofold + β ∧
      (¬harmful (bad table ref coins K eval []) ∨
        hits (joint coins trials) accepted ≤ n * trials.length + lost + twofold + β) := by
  intro β lost twofold
  have each : ∀ u ∈ joint coins trials, accepted u → ¬x.lost d u → ¬x.twofold d table u →
      ¬Strays table (x.value d) ref coins [] u → ¬Unexplained d K x table ref coins u.1 := by
    intro u mem _ kept single follows none
    refine kept fun S sel => ?_
    obtain ⟨b, hb, wrong⟩ := none S sel
    refine ⟨b, hb, ?_⟩
    cases found : x.witness u b with
    | none => rfl
    | some a => exact absurd (explained T mem single follows sel hb found) wrong
  have total := sound (table := table) (value := x.value d) (trials := trials) (ref := ref) coverage
    (bad table ref coins K eval) (forced table ref coins K eval refined) few accepted
    (fun u => x.lost d u ∨ x.twofold d table u) fun u mem yes fine follows => by
      have explains := each u mem yes (fun l => fine (.inl l)) (fun t => fine (.inr t)) follows
      obtain ⟨S, sel⟩ : ∃ S, d.selected u.1 = some S := by
        cases sel : d.selected u.1 with
        | none => exact absurd (fun S h => by rw [sel] at h; cases h) explains
        | some S => exact ⟨S, rfl⟩
      obtain ⟨t, ht, at_⟩ := List.mem_flatMap.mp mem
      obtain ⟨q, -, rfl⟩ := List.mem_map.mp at_
      exact ⟨S, sel, fun b hb => Classical.byContradiction fun wrong => explains fun S' sel' => by
        cases sel.symm.trans sel'
        exact ⟨b, hb, fun e => wrong (e.correct ported (by simpa using ht) sel hb)⟩⟩
  refine ⟨by rw [← x.colliding_pairs d]; exact total.1, ?_, total.2.imp id fun rare => Nat.le_trans rare ?_⟩
  · rw [hits.restrict]
    refine Nat.le_trans (hits.split _ (b := fun u => accepted u ∧ x.lost d u)
      (c := fun u => x.twofold d table u ∨ Strays table (x.value d) ref coins [] u) fun u ⟨mem, yes, un⟩ =>
        Classical.byContradiction fun rest => each u mem yes (fun l => rest (.inl ⟨yes, l⟩))
          (fun t => rest (.inr (.inl t))) (fun s => rest (.inr (.inr s))) un) ?_
    have := hits.split (joint coins trials) (a := fun u => x.twofold d table u ∨
      Strays table (x.value d) ref coins [] u) (b := x.twofold d table)
      (c := Strays table (x.value d) ref coins []) fun _ h => h
    show _ ≤ lost + twofold + β
    omega
  · have := hits.split (joint coins trials) (a := fun u => accepted u ∧ (x.lost d u ∨ x.twofold d table u))
      (b := fun u => accepted u ∧ x.lost d u) (c := x.twofold d table) fun _ ⟨yes, h⟩ =>
        h.imp (fun l => ⟨yes, l⟩) id
    show _ ≤ n * trials.length + lost + twofold + β
    omega

end Count
end Constructions.Spot
