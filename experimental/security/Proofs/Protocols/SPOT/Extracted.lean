import security.Proofs.Accounting.Compute.Sampling
import security.Proofs.Protocols.Circuit
import security.Proofs.Protocols.Reference

/-! Two-stage SPOT over the circuit argument, counted over the joint
    experiment: both samples and whatever further randomness a run has,
    such as the argument's coins and an extractor's seed.

    The references are fixed by the runs. Stage-one entries are fixed
    before the first challenge and stage-two entries given the first
    sample, so the reference of a stage-one entry is its most frequent
    reading over all runs and that of a stage-two entry over the runs
    under one first sample. Each accepted run with an unexplained block is
    lost to extraction, or lies outside the event that what the runs
    exhibit is binding (`Verity.Commitment.Binding`): alone, or paired
    with another run. Every such failure is a collision of the commitment.

    Nothing here is resource accounting. The import of `Compute/Sampling`
    is for Core's `two_stage`, `Batch` and `Target`. -/
set_option autoImplicit false

namespace Verity.Compute
variable {Block Pos R : Type}

/-- Every pair of samples under every outcome of the further randomness. -/
def Batch.joint (b : Batch Pos Block) (trials : List R) : List ((Pos × Fin b.children) × R) :=
  b.samples.flatMap fun w => trials.map (Prod.mk w)

/-- The second samples under one first sample. -/
def Batch.row (b : Batch Pos Block) (i : Pos) : List (Pos × Fin b.children) :=
  (List.finRange b.children).map (Prod.mk i)

/-- The runs under one first sample. -/
def Batch.under (b : Batch Pos Block) (trials : List R) (i : Pos) : List ((Pos × Fin b.children) × R) :=
  (b.row i).flatMap fun w => trials.map (Prod.mk w)

theorem Batch.joint_eq (b : Batch Pos Block) (trials : List R) :
    b.joint trials = b.positions.flatMap (b.under trials) := by
  unfold Batch.joint Batch.under Batch.samples
  rw [List.flatMap_assoc]
  rfl

theorem Batch.first_of_under {b : Batch Pos Block} {trials : List R} {i : Pos}
    {u : (Pos × Fin b.children) × R} (mem : u ∈ b.under trials i) : u.1.1 = i := by
  obtain ⟨w, hw, hu⟩ := List.mem_flatMap.mp mem
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hw
  obtain ⟨r, -, rfl⟩ := List.mem_map.mp hu
  rfl

end Verity.Compute

namespace Verity.Security.Sampled
open Compute PoUW
variable {Block Pos R : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}

open Classical in
/-- The reference for one refinement: the stage-one assignment on the
    parent's boundary and the stage-two assignment elsewhere. -/
noncomputable def refine (D : CircuitDescription Op) (parent : D.Gate → Prop) (first second : D.Trace) : D.Trace :=
  fun g => if D.boundary parent g then first g else second g

/-- For sample w and needed block j the verifier selects the statement
    whose claimed gates are exactly the sampled child and whose ports are
    `ports w j`. Some witness of it reads every port as the references do:
    `first`, fixed before the first challenge, on the parent's boundary,
    and `second`, fixed given the first sample, elsewhere. -/
def Explained {children : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width) (parent : Block → D.Gate → Prop)
    (child : Block → Fin children → D.Gate → Prop) (ports : Pos × Fin children → Block → Ports D.Gate width)
    (first : D.Trace) (second : Pos → D.Trace) (w : Pos × Fin children) (j : Block) : Prop :=
  ∃ a : (⟨child j w.2, ports w j⟩ : CircuitStatement D commit).Witness,
    CircuitStatement.Holds _ eval a ∧ CircuitStatement.Reads _ a (refine D (parent j) first (second w.1))

/-- What the selection must satisfy for sampling to count: the target's
    check passes, the children partition each block, and every statement
    lists each gate on its child's boundary in a port. -/
structure Refinement (b : Batch Pos Block) (t : Target) (D : CircuitDescription Op)
    (parent : Block → D.Gate → Prop) (child : Block → Fin b.children → D.Gate → Prop)
    (ports : Pos × Fin b.children → Block → Ports D.Gate width) : Prop where
  check : sufficient b.positions.length b.children t = true
  cover : ∀ j g, parent j g ↔ ∃ k, child j k g
  apart : ∀ j k l g, child j k g → child j l g → k = l
  ported : ∀ w j g, D.boundary (child j w.2) g → ∃ p ∈ ports w j, g ∈ p.1.gates

/-- The committed entries. Those of `one` are fixed before the first
    challenge, those of `two i` given first sample i. Within the table
    for one first sample each gate lies in at most one entry, and a
    statement's port that carries a gate on its parent's boundary is an
    entry of `one`. -/
structure Tables (b : Batch Pos Block) (D : CircuitDescription Op) (parent : Block → D.Gate → Prop)
    (ports : Pos × Fin b.children → Block → Ports D.Gate width) where
  one : List (Entry D.Gate width)
  two : Pos → List (Entry D.Gate width)
  separate : ∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e'
  shared : ∀ w, ∀ j ∈ b.needs w.1, ∀ p ∈ ports w j,
    p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬D.boundary (parent j) g

open Classical in
/-- Two-stage SPOT over the circuit argument. Either enough positions
    survive the blocks that are incorrect at the stage-one reference, or
    the accepted runs are at most the undetected sample pairs, once for
    each trial, and the runs accepted with a needed block unexplained. -/
theorem two_stage_argument {b : Batch Pos Block} {t : Target} {D : CircuitDescription Op}
    {parent : Block → D.Gate → Prop} {child : Block → Fin b.children → D.Gate → Prop}
    {ports : Pos × Fin b.children → Block → Ports D.Gate width} (ρ : Refinement b t D parent child ports)
    (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
    (first : D.Trace) (second : Pos → D.Trace) (trials : List R) (one : (Pos × Fin b.children) × R → Prop) :
    t.minSurvivors ≤ (credited b.positions b.needs fun j =>
        decide (incorrect D eval (fun g => some (first g)) parent j)).length ∨
      hits (b.joint trials) one ≤ trials.length * t.maxUndetected +
        hits (b.joint trials) fun u => one u ∧ ∃ j ∈ b.needs u.1.1,
          ¬Explained D eval commit parent child ports first second u.1 j := by
  by_cases enough : t.minSurvivors ≤ (credited b.positions b.needs fun j =>
      decide (incorrect D eval (fun g => some (first g)) parent j)).length
  · exact .inl enough
  right
  have each (r : R) := (two_stage b t ρ.check D eval (fun g => some (first g)) parent child ρ.cover ρ.apart
    (fun i j g => some (refine D (parent j) first (second i) g)) (fun i j _ g edge => by simp [refine, edge])
    _ (fun _ => decide_eq_true_iff) (fun w => one (w, r))
    (fun w => one (w, r) ∧ ∃ j ∈ b.needs w.1, ¬Explained D eval commit parent child ports first second w j)
    fun w accepted fine j needed => by
      obtain ⟨a, holds, follows⟩ := Classical.not_not.mp fun none => fine ⟨accepted, j, needed, none⟩
      refine holds.locally_correct follows fun g edge => ?_
      obtain ⟨p, mem, inPort⟩ := ρ.ported w j g edge
      obtain ⟨i, rfl⟩ := List.get_of_mem mem
      exact ⟨i, inPort⟩).resolve_left enough
  unfold Batch.joint
  rw [hits.columns, hits.columns, ← sum_const, ← sum_add]
  exact sum_le _ fun r _ => each r

/-- For each run and needed block, the statement SPOT selects and the
    witness the argument's extractor returned for it, or none when
    extraction failed. The statement depends on the samples alone. -/
structure Extracted (b : Batch Pos Block) (R : Type) (D : CircuitDescription Op) (commit : Commitment Blind width)
    (eval : ∀ {n}, Op n → Bits n → Bool) where
  child : Block → Fin b.children → D.Gate → Prop
  ports : Pos × Fin b.children → Block → Ports D.Gate width
  witness : ∀ (w : Pos × Fin b.children) (_ : R) j, Option (⟨child j w.2, ports w j⟩ : CircuitStatement D commit).Witness
  holds : ∀ w r j a, witness w r j = some a → CircuitStatement.Holds _ eval a

open Classical in
/-- The trace that reads each entry of a table as its reference, where
    some entry lists the gate. -/
noncomputable def table {D : CircuitDescription Op} (entries : List (Entry D.Gate width))
    (ref : Entry D.Gate width → Option (List Bool)) (default : D.Trace) : D.Trace := fun g =>
  if h : ∃ e ∈ entries, g ∈ e.1.gates then
    ((ref h.choose).getD []).getD (h.choose.1.gates.idxOf g) false
  else default g

theorem table_at {D : CircuitDescription Op} {entries : List (Entry D.Gate width)}
    {ref : Entry D.Gate width → Option (List Bool)} {default t : D.Trace} {e : Entry D.Gate width} {g : D.Gate}
    (he : e ∈ entries) (hg : g ∈ e.1.gates) (unique : ∀ e' ∈ entries, g ∈ e'.1.gates → e' = e)
    (hr : ref e = some (e.1.gates.map t)) : table entries ref default g = t g := by
  unfold table
  split
  · next h =>
    rw [unique _ h.choose_spec.1 h.choose_spec.2, hr, Option.getD_some, List.getD_eq_getElem?_getD,
      List.getElem?_map, List.getElem?_eq_getElem (List.idxOf_lt_length_of_mem hg)]
    simp [List.getElem_idxOf]
  · next h => exact absurd ⟨e, he, hg⟩ h

namespace Extracted
variable {b : Batch Pos Block} {D : CircuitDescription Op} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op n → Bits n → Bool} (x : Extracted b R D commit eval)

open Classical in
/-- What the run's extracted witnesses read at one entry, one value per
    needed block whose statement lists it. -/
noncomputable def readings (u : (Pos × Fin b.children) × R) (e : Entry D.Gate width) : List (List Bool) :=
  (b.needs u.1.1).flatMap fun j => match x.witness u.1 u.2 j with
    | some a => if e ∈ x.ports u.1 j then [e.1.gates.map a.trace] else []
    | none => []

/-- The value the run exhibits for an entry, for `Security.mode`. -/
noncomputable def value (e : Entry D.Gate width) (u : (Pos × Fin b.children) × R) : Option (List Bool) :=
  (x.readings u e).head?

/-- The opening relation the runs exhibit: some witness extracted on one
    of them reads the entry as this value. -/
def shown (runs : List ((Pos × Fin b.children) × R)) (e : Entry D.Gate width) (v : List Bool) : Prop :=
  ∃ u ∈ runs, v ∈ x.readings u e

/-- What the runs exhibit is not binding at the entry: they read it two
    ways. `binding_iff` relates it to `Verity.Commitment.Binding`. -/
def unbound (runs : List ((Pos × Fin b.children) × R)) (e : Entry D.Gate width) : Prop :=
  ∃ v v', x.shown runs e v ∧ x.shown runs e v' ∧ v ≠ v'

/-- The extracted stage-one trace: each stage-one entry read as its most
    frequent reading over all runs, and false where no run exhibits one. It
    is fixed by the prover and the extractor alone. -/
noncomputable def first (trials : List R) (one : List (Entry D.Gate width)) : D.Trace :=
  table one (fun e => mode (x.value e) (b.joint trials)) fun _ => false

open Classical in
/-- The extracted stage-two trace under first sample i: the stage-one
    trace on stage-one entries, and each stage-two entry read as its most
    frequent reading over the runs under i. -/
noncomputable def second (trials : List R) (one : List (Entry D.Gate width)) (two : Pos → List (Entry D.Gate width))
    (i : Pos) : D.Trace := fun g =>
  if ∃ e ∈ one, g ∈ e.1.gates then x.first trials one g
  else table (two i) (fun e => mode (x.value e) (b.under trials i)) (x.first trials one) g

/-- Ordered pairs of runs that together are unbound at an entry, summed
    over the entries: pairs of any two runs for a stage-one entry, and of
    two runs under one first sample for a stage-two entry. Each is a
    collision (`unbound_collides`), found by extracting from two runs. -/
noncomputable def pairs (trials : List R) (one : List (Entry D.Gate width)) (two : Pos → List (Entry D.Gate width)) : Nat :=
  (one.map fun e => hits (twice (b.joint trials)) fun p => x.unbound [p.1, p.2] e).sum +
    (b.positions.map fun i => ((two i).map fun e =>
      hits (twice (b.under trials i)) fun p => x.unbound [p.1, p.2] e).sum).sum

/-- Accepted runs where extraction failed for a needed block. -/
noncomputable def lost (trials : List R) (accepted : (Pos × Fin b.children) × R → Prop) : Nat :=
  hits (b.joint trials) fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none

/-- Runs unbound alone at an entry of their tables. -/
noncomputable def alone (trials : List R) (one : List (Entry D.Gate width)) (two : Pos → List (Entry D.Gate width)) : Nat :=
  hits (b.joint trials) fun u => ∃ e ∈ one ++ two u.1.1, x.unbound [u] e

/-- Accepted runs with a needed block that the extracted traces do not
    explain. -/
noncomputable def unexplained (parent : Block → D.Gate → Prop) (trials : List R) (one : List (Entry D.Gate width))
    (two : Pos → List (Entry D.Gate width)) (accepted : (Pos × Fin b.children) × R → Prop) : Nat :=
  hits (b.joint trials) fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1,
    ¬Explained D eval commit parent x.child x.ports (x.first trials one) (x.second trials one two) u.1 j

open Classical in
/-- **The conclusion of two-stage SPOT**, with K runs charged to the
    argument. The unexplained runs are at most K, the runs unbound alone
    and β. Either at least `minSurvivors` positions survive the blocks
    incorrect at the extracted stage-one trace, or the accepted runs are
    at most `maxUndetected` for each trial and the same three terms. β² is
    at most the number of entries times `pairs`. -/
def Bounded (parent : Block → D.Gate → Prop) (t : Target) (trials : List R) (one : List (Entry D.Gate width))
    (two : Pos → List (Entry D.Gate width)) (accepted : (Pos × Fin b.children) × R → Prop) (K : Nat) : Prop :=
  ∃ β : Nat,
    β * β ≤ (one.length + (b.positions.map fun i => (two i).length).sum) * x.pairs trials one two ∧
    x.unexplained parent trials one two accepted ≤ K + x.alone trials one two + β ∧
    (t.minSurvivors ≤ (credited b.positions b.needs fun j =>
        decide (incorrect D eval (fun g => some (x.first trials one g)) parent j)).length ∨
      hits (b.joint trials) accepted ≤ trials.length * t.maxUndetected + K + x.alone trials one two + β)

theorem mem_readings {u : (Pos × Fin b.children) × R} {e : Entry D.Gate width} {r : List Bool} :
    r ∈ x.readings u e ↔ ∃ j ∈ b.needs u.1.1, ∃ a, x.witness u.1 u.2 j = some a ∧ e ∈ x.ports u.1 j ∧
      r = e.1.gates.map a.trace := by
  unfold readings
  simp only [List.mem_flatMap]
  constructor
  · rintro ⟨j, hj, mem⟩
    split at mem
    · next a ha =>
      split at mem
      · exact ⟨j, hj, a, ha, by assumption, List.mem_singleton.mp mem⟩
      · simp at mem
    · simp at mem
  · rintro ⟨j, hj, a, ha, he, rfl⟩
    exact ⟨j, hj, by rw [ha]; simp [he]⟩

/-- A reading is an opening of the entry's commitment. -/
theorem reading_opens {u : (Pos × Fin b.children) × R} {e : Entry D.Gate width} {r : List Bool}
    (hr : r ∈ x.readings u e) : ∃ τ : D.Trace, r = e.1.gates.map τ ∧ Entry.opens commit e ⟨_, e.1.read τ⟩ := by
  obtain ⟨j, -, a, ha, he, rfl⟩ := x.mem_readings.mp hr
  exact ⟨a.trace, rfl, (x.holds _ _ j a ha).opens he⟩

/-- What the runs exhibit is binding exactly when they are unbound at no
    entry. -/
theorem binding_iff (runs : List ((Pos × Fin b.children) × R)) :
    Commitment.Binding (x.shown runs) ↔ ∀ e, ¬x.unbound runs e :=
  ⟨fun binding e ⟨v, v', hv, hv', differ⟩ => differ (binding e v v' hv hv'),
    fun none e v v' hv hv' => Classical.byContradiction fun differ => none e ⟨v, v', hv, hv', differ⟩⟩

/-- Port agreement on runs: binding of the commitment's opening relation
    is binding of what any runs exhibit. -/
theorem shown_binding (binding : Commitment.Binding (Entry.opens (G := D.Gate) commit))
    (runs : List ((Pos × Fin b.children) × R)) : Commitment.Binding (x.shown runs) := by
  rintro e v v' ⟨u, -, hv⟩ ⟨u', -, hv'⟩
  obtain ⟨τ, rfl, opens⟩ := x.reading_opens hv
  obtain ⟨τ', rfl, opens'⟩ := x.reading_opens hv'
  exact Port.agree binding opens opens'

/-- The exceptional event as data: runs unbound at an entry give a
    collision of the commitment. -/
theorem unbound_collides {runs : List ((Pos × Fin b.children) × R)} {e : Entry D.Gate width}
    (h : x.unbound runs e) : Nonempty (Collision commit) := by
  obtain ⟨_, _, ⟨u, -, hv⟩, ⟨u', -, hv'⟩, differ⟩ := h
  obtain ⟨j, -, a, ha, he, rfl⟩ := x.mem_readings.mp hv
  obtain ⟨j', -, a', ha', he', rfl⟩ := x.mem_readings.mp hv'
  exact ⟨(x.holds _ _ j a ha).entry_collision (x.holds _ _ j' a' ha') he he' differ⟩

/-- On runs where what they exhibit is binding, no run and no pair of
    runs is unbound. -/
theorem bound {trials : List R} (binding : Commitment.Binding (x.shown (b.joint trials)))
    (one : List (Entry D.Gate width)) (two : Pos → List (Entry D.Gate width)) :
    x.pairs trials one two = 0 ∧ ∀ u ∈ b.joint trials, ∀ e, ¬x.unbound [u] e := by
  have within (runs : List ((Pos × Fin b.children) × R)) (sub : ∀ u ∈ runs, u ∈ b.joint trials)
      (e : Entry D.Gate width) : ¬x.unbound runs e :=
    fun ⟨v, v', ⟨u, hu, hv⟩, ⟨u', hu', hv'⟩, differ⟩ =>
      differ (binding e v v' ⟨u, sub u hu, hv⟩ ⟨u', sub u' hu', hv'⟩)
  have none (runs : List ((Pos × Fin b.children) × R)) (sub : ∀ u ∈ runs, u ∈ b.joint trials)
      (e : Entry D.Gate width) : hits (twice runs) (fun p => x.unbound [p.1, p.2] e) = 0 :=
    hits.zero _ fun p mem => by
      obtain ⟨u, hu, mem⟩ := List.mem_flatMap.mp mem
      obtain ⟨u', hu', rfl⟩ := List.mem_map.mp mem
      refine within _ (fun w hw => ?_) e
      rcases List.mem_cons.mp hw with rfl | hw
      · exact sub _ hu
      · rw [List.mem_singleton.mp hw]; exact sub _ hu'
  refine ⟨?_, fun u hu e => within _ (fun w hw => by rw [List.mem_singleton.mp hw]; exact hu) e⟩
  unfold pairs
  rw [sum_zero _ _ fun e _ => none _ (fun _ h => h) e, sum_zero _ _ fun i hi => sum_zero _ _ fun e _ =>
    none _ (fun u hu => by rw [b.joint_eq]; exact List.mem_flatMap.mpr ⟨i, hi, hu⟩) e]

variable {x} in
theorem Bounded.mono {parent : Block → D.Gate → Prop} {t : Target} {trials : List R}
    {one : List (Entry D.Gate width)} {two : Pos → List (Entry D.Gate width)}
    {accepted : (Pos × Fin b.children) × R → Prop} {K K' : Nat}
    (h : x.Bounded parent t trials one two accepted K) (le : K ≤ K') :
    x.Bounded parent t trials one two accepted K' := by
  obtain ⟨β, small, explained, survive⟩ := h
  refine ⟨β, small, by omega, ?_⟩
  rcases survive with enough | rare
  · exact .inl enough
  · exact .inr (by omega)

variable {x} in
open Classical in
/-- **Where SPOT meets Core's `Compute.accounting`.** The conclusion as
    the one disjunction a caller that prices survivors reads, with every
    error term in one number E. `accounting` takes this disjunction over
    `b.samples`, with `t.maxUndetected` and its own count of exceptional
    samples. To consume it over the joint experiment it would take

        spot : t.minSurvivors ≤ (credited b.positions b.needs M).length ∨
          hits (b.joint trials) one ≤ trials.length * t.maxUndetected + E

    for a list `trials` of further randomness and any number E, with
    `one`, `workError`, the circuit, the trace and the declared bits
    indexed by a run `(Pos × Fin b.children) × R` in place of a sample,
    and conclude the same event counted over `b.joint trials` with bound
    `trials.length * t.maxUndetected + E + hits (b.joint trials) workError`.
    Its proof is unchanged: it never reads the list it counts over. Here
    M is `incorrect` at the extracted stage-one trace. -/
theorem Bounded.spot {parent : Block → D.Gate → Prop} {t : Target} {trials : List R}
    {one : List (Entry D.Gate width)} {two : Pos → List (Entry D.Gate width)}
    {accepted : (Pos × Fin b.children) × R → Prop} {K : Nat}
    (h : x.Bounded parent t trials one two accepted K) :
    ∃ E : Nat, t.minSurvivors ≤ (credited b.positions b.needs fun j =>
        decide (incorrect D eval (fun g => some (x.first trials one g)) parent j)).length ∨
      hits (b.joint trials) accepted ≤ trials.length * t.maxUndetected + E := by
  obtain ⟨β, -, -, survive⟩ := h
  exact ⟨K + x.alone trials one two + β, by simpa only [Nat.add_assoc] using survive⟩

variable {x} in
open Classical in
/-- On runs where what they exhibit is binding, only the runs charged to
    the argument remain. A deployment charges the runs outside the binding
    event separately, as `pairs` and `alone`. -/
theorem Bounded.of_binding {parent : Block → D.Gate → Prop} {t : Target} {trials : List R}
    {one : List (Entry D.Gate width)} {two : Pos → List (Entry D.Gate width)}
    {accepted : (Pos × Fin b.children) × R → Prop} {K : Nat}
    (h : x.Bounded parent t trials one two accepted K)
    (binding : Commitment.Binding (x.shown (b.joint trials))) :
    x.unexplained parent trials one two accepted ≤ K ∧
      (t.minSurvivors ≤ (credited b.positions b.needs fun j =>
          decide (incorrect D eval (fun g => some (x.first trials one g)) parent j)).length ∨
        hits (b.joint trials) accepted ≤ trials.length * t.maxUndetected + K) := by
  obtain ⟨β, small, explained, survive⟩ := h
  obtain ⟨pairs, single⟩ := x.bound binding one two
  have none : x.alone trials one two = 0 := hits.zero _ fun u mem ⟨e, _, c⟩ => single u mem e c
  have zero : β = 0 := by
    rw [pairs, Nat.mul_zero] at small
    exact (Nat.mul_eq_zero.mp (Nat.le_zero.mp small)).elim id id
  rw [none, zero] at explained survive
  exact ⟨explained, survive⟩

/-- Where the runs that exhibit a stage-one entry all read it as τ, and
    one does, the extracted stage-one trace is τ on its gates. -/
theorem first_at {trials : List R} {one : List (Entry D.Gate width)} {e : Entry D.Gate width} {g : D.Gate} {τ : D.Trace}
    (he : e ∈ one) (hg : g ∈ e.1.gates) (unique : ∀ e' ∈ one, g ∈ e'.1.gates → e' = e)
    (some : ∃ u ∈ b.joint trials, (x.value e u).isSome)
    (all : ∀ u ∈ b.joint trials, ∀ v, x.value e u = .some v → v = e.1.gates.map τ) :
    x.first trials one g = τ g := by
  refine table_at he hg unique ?_
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (mode_isSome some)
  obtain ⟨u, hu, shown⟩ := mode_mem hv
  rw [hv, all u hu v shown]

/-- The extracted stage-one trace is false on an entry no run exhibits. -/
theorem first_default {trials : List R} {one : List (Entry D.Gate width)} {g : D.Gate}
    (none : ∀ e ∈ one, g ∈ e.1.gates → ∀ u ∈ b.joint trials, x.value e u = .none) :
    x.first trials one g = false := by
  unfold first table
  split
  · next h =>
    cases hm : mode (x.value h.choose) (b.joint trials) with
    | none => simp [hm]
    | some v =>
      obtain ⟨u, hu, shown⟩ := mode_mem hm
      rw [none _ h.choose_spec.1 h.choose_spec.2 u hu] at shown
      cases shown
  · rfl

end Extracted

/-- The departures of `two_stage_binding` over all its entries: their
    square is at most the number of entries times the colliding pairs,
    summed over entries. -/
private theorem departures_total {E : Type} (positions : List Pos) (one : List E) (two : Pos → List E)
    (depart₁ collisions₁ : E → Nat) (depart₂ collisions₂ : Pos → E → Nat)
    (h₁ : ∀ e, depart₁ e * depart₁ e ≤ collisions₁ e)
    (h₂ : ∀ i e, depart₂ i e * depart₂ i e ≤ collisions₂ i e) :
    ((one.map depart₁).sum + (positions.map fun i => ((two i).map (depart₂ i)).sum).sum) *
      ((one.map depart₁).sum + (positions.map fun i => ((two i).map (depart₂ i)).sum).sum) ≤
    (one.length + (positions.map fun i => (two i).length).sum) *
      ((one.map collisions₁).sum + (positions.map fun i => ((two i).map (collisions₂ i)).sum).sum) := by
  let all := one.map Sum.inl ++ positions.flatMap fun i => (two i).map fun e => Sum.inr (i, e)
  have split (g : E ⊕ (Pos × E) → Nat) : (all.map g).sum =
      (one.map fun e => g (.inl e)).sum + (positions.map fun i => ((two i).map fun e => g (.inr (i, e))).sum).sum := by
    simp only [all, List.map_append, List.sum_append, List.map_map]
    congr 1
    induction positions with
    | nil => simp
    | cons i is ih => simp [List.flatMap_cons, ih, Function.comp_def]
  let f : E ⊕ (Pos × E) → Nat := fun | .inl e => depart₁ e | .inr (i, e) => depart₂ i e
  let c : E ⊕ (Pos × E) → Nat := fun | .inl e => collisions₁ e | .inr (i, e) => collisions₂ i e
  have ones {X : Type} (l : List X) : (l.map fun _ => 1).sum = l.length := by
    induction l with
    | nil => rfl
    | cons _ _ ih => simp [ih, Nat.add_comm]
  have size : all.length = one.length + (positions.map fun i => (two i).length).sum := by
    have := split fun _ => 1
    simp only [ones] at this
    exact this
  have squares : (all.map fun k => f k * f k).sum ≤ (all.map c).sum :=
    sum_le _ fun k _ => by cases k with | inl e => exact h₁ e | inr p => exact h₂ p.1 p.2
  have := Nat.le_trans (sum_mul_sum_le all f) (Nat.mul_le_mul_left _ squares)
  rw [split f, split c, size] at this
  exact this

variable {b : Batch Pos Block} {D : CircuitDescription Op} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op n → Bits n → Bool} {parent : Block → D.Gate → Prop}
  (x : Extracted b R D commit eval) (T : Tables b D parent x.ports) (trials : List R)
  (accepted : (Pos × Fin b.children) × R → Prop)

/-- Two-stage SPOT over the circuit argument, binding charged to
    collisions. Against the extracted traces, which read no challenge, the
    runs accepted with an unexplained block are at most those where
    extraction failed, those unbound alone at an entry, and β departures
    from the references, where β² is at most the number of entries times
    `Extracted.pairs`. -/
theorem two_stage_binding :
    ∃ β : Nat,
      β * β ≤ (T.one.length + (b.positions.map fun i => (T.two i).length).sum) * x.pairs trials T.one T.two ∧
      x.unexplained parent trials T.one T.two accepted ≤
        x.lost trials accepted + x.alone trials T.one T.two + β := by
  let ref₁ e := mode (x.value e) (b.joint trials)
  let ref₂ i e := mode (x.value e) (b.under trials i)
  let first := x.first trials T.one
  let second := x.second trials T.one T.two
  have charged (runs : List ((Pos × Fin b.children) × R)) (e : Entry D.Gate width) :
      hits (twice runs) (collide (x.value e)) ≤ hits (twice runs) fun p => x.unbound [p.1, p.2] e :=
    hits.mono _ fun p ⟨r, r', hr, hr', differ⟩ =>
      ⟨r, r', ⟨p.1, List.mem_cons_self, List.mem_of_head? hr⟩,
        ⟨p.2, List.mem_cons_of_mem _ List.mem_cons_self, List.mem_of_head? hr'⟩, differ⟩
  refine ⟨_, departures_total b.positions T.one T.two
    (fun e => hits (b.joint trials) (departs (x.value e) (ref₁ e))) _
    (fun i e => hits (b.under trials i) (departs (x.value e) (ref₂ i e))) _
    (fun e => Nat.le_trans (mode_departs _ _) (charged _ e))
    (fun i e => Nat.le_trans (mode_departs _ _) (charged _ e)), ?_⟩
  let lost u := accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none
  let within u := ∃ e ∈ T.one ++ T.two u.1.1, x.unbound [u] e
  let early u := ∃ e ∈ T.one, departs (x.value e) (ref₁ e) u
  let late u := ∃ e ∈ T.two u.1.1, departs (x.value e) (ref₂ u.1.1 e) u
  -- Each run with an unexplained block is lost, unbound or departs.
  have cases : ∀ u, (accepted u ∧ ∃ j ∈ b.needs u.1.1,
      ¬Explained D eval commit parent x.child x.ports first second u.1 j) →
      lost u ∨ within u ∨ early u ∨ late u := by
    rintro u ⟨acc, j, hj, none⟩
    cases hw : x.witness u.1 u.2 j with
    | none => exact .inl ⟨acc, j, hj, hw⟩
    | some a =>
      refine Classical.byContradiction fun rest => none ⟨a, x.holds _ _ j a hw, fun p => ?_⟩
      have rest : ¬within u ∧ ¬early u ∧ ¬late u := by
        refine ⟨fun h => rest (.inr (.inl h)), fun h => rest (.inr (.inr (.inl h))),
          fun h => rest (.inr (.inr (.inr h)))⟩
      let e := (x.ports u.1 j).get p
      have he : e ∈ x.ports u.1 j := List.get_mem _ _
      have hr : e.1.gates.map a.trace ∈ x.readings u e := x.mem_readings.mpr ⟨j, hj, a, hw, he, rfl⟩
      have inTable : e ∈ T.one ++ T.two u.1.1 := by
        rcases T.shared u.1 j hj e he with h | h
        · exact List.mem_append_left _ h
        · exact List.mem_append_right _ h.1
      have shown : x.value e u = some (e.1.gates.map a.trace) := by
        obtain ⟨r, hr0⟩ : ∃ r, x.value e u = some r := Option.isSome_iff_exists.mp (by
          unfold Extracted.value
          cases h : x.readings u e with
          | nil => rw [h] at hr; simp at hr
          | cons => rfl)
        rw [hr0]
        refine congrArg some (Classical.byContradiction fun differ =>
          rest.1 ⟨e, inTable, r, _, ⟨u, List.mem_singleton_self u, List.mem_of_head? hr0⟩,
            ⟨u, List.mem_singleton_self u, hr⟩, differ⟩)
      have agree : ∀ g ∈ e.1.gates, refine D (parent j) first (second u.1.1) g = a.trace g := by
        intro g hg
        by_cases first_stage : e ∈ T.one
        · have hr₁e : ref₁ e = some (e.1.gates.map a.trace) := Classical.byContradiction fun ne =>
            rest.2.1 ⟨e, first_stage, _, shown, fun same => ne same.symm⟩
          have value : first g = a.trace g := table_at first_stage hg
            (fun e' he' hg' => T.separate u.1.1 e' (List.mem_append_left _ he') e inTable g hg' hg) hr₁e
          unfold refine
          split
          · exact value
          · simp only [second, Extracted.second]
            rw [ite_eq_left ⟨e, first_stage, hg⟩]
            exact value
        · obtain ⟨second_stage, inside⟩ := (T.shared u.1 j hj e he).resolve_left first_stage
          have hr₂e : ref₂ u.1.1 e = some (e.1.gates.map a.trace) := Classical.byContradiction fun ne =>
            rest.2.2 ⟨e, second_stage, _, shown, fun same => ne same.symm⟩
          unfold refine
          rw [ite_eq_right (inside g hg)]
          simp only [second, Extracted.second]
          rw [ite_eq_right fun ⟨e', he', hg'⟩ => first_stage
            (T.separate u.1.1 e' (List.mem_append_left _ he') e inTable g hg' hg ▸ he')]
          exact table_at second_stage hg
            (fun e' he' hg' => T.separate u.1.1 e' (List.mem_append_right _ he') e inTable g hg' hg) hr₂e
      funext k
      exact (agree _ (List.get_mem _ _)).symm
  have bound₁ : hits (b.joint trials) early ≤
      (T.one.map fun e => hits (b.joint trials) (departs (x.value e) (ref₁ e))).sum :=
    hits.union _ _ _ _ fun _ _ => Nat.le_refl _
  have bound₂ : hits (b.joint trials) late ≤ (b.positions.map fun i =>
      ((T.two i).map fun e => hits (b.under trials i) (departs (x.value e) (ref₂ i e))).sum).sum := by
    rw [b.joint_eq, hits.flatMap]
    refine sum_le _ fun i _ => Nat.le_trans (hits.mono_mem _ fun u mem h => ?_)
      (hits.union _ _ _ _ fun _ _ => Nat.le_refl _)
    rw [← Batch.first_of_under mem]
    exact h
  simp only [Nat.add_assoc]
  exact Nat.le_trans (hits.split _ cases) (Nat.add_le_add_left
    (Nat.le_trans (hits.split _ fun _ h => h) (Nat.add_le_add_left
      (Nat.le_trans (hits.split _ fun _ h => h) (Nat.add_le_add bound₁ bound₂)) _)) _)

variable {t : Target} (ρ : Refinement b t D parent x.child x.ports)
include ρ

/-- **Two-stage SPOT over extracted witnesses**: the conclusion, with
    the runs where extraction failed charged to the argument. -/
theorem two_stage_extracted : x.Bounded parent t trials T.one T.two accepted (x.lost trials accepted) := by
  obtain ⟨β, small, explained⟩ := two_stage_binding x T trials accepted
  refine ⟨β, small, explained, ?_⟩
  rcases two_stage_argument ρ eval commit (x.first trials T.one) (x.second trials T.one T.two) trials accepted
    with enough | rare
  · exact .inl enough
  · exact .inr (Nat.le_trans rare (Nat.le_trans (Nat.add_le_add_left explained _) (by omega)))

end Verity.Security.Sampled
