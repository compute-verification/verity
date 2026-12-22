import security.Proofs.Accounting.Compute.Argument
import security.Proofs.Protocols.Binding

/-! Two-stage SPOT over the circuit argument with its references fixed
    by the runs. A run is a pair of samples with the further randomness
    its extracted witnesses depend on. Stage-one entries are fixed before
    the first challenge and stage-two entries given the first sample, so
    the reference of a stage-one entry is its most frequent reading over
    all runs and that of a stage-two entry over the runs under one first
    sample. Each accepted run with an unexplained block is lost to
    extraction, reads an entry two ways itself, or departs from a
    reference. Departures are charged to pairs of runs that read the entry
    differently, each a collision of the commitment. -/
set_option autoImplicit false
namespace Verity.Compute
open Security PoUW
variable {Block Pos R : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}

/-- A port with its commitment, as a statement lists it. -/
abbrev Entry (D : CircuitDescription Op) (width : Nat) := Port D.Gate × Bits width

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

/-- For each run and needed block, the statement SPOT selects and the
    witness the argument's extractor returned for it, or none when
    extraction failed. The statement depends on the samples alone. -/
structure Extracted (b : Batch Pos Block) (R : Type) (D : CircuitDescription Op) (commit : Commitment Blind width) where
  child : Block → Fin b.children → D.Gate → Prop
  ports : Pos × Fin b.children → Block → Ports D.Gate width
  witness : ∀ (w : Pos × Fin b.children) (_ : R) j, Option (⟨child j w.2, ports w j⟩ : CircuitStatement D commit).Witness

open Classical in
/-- The trace that reads each entry of a table as its reference, where
    some entry lists the gate. -/
noncomputable def table {D : CircuitDescription Op} (entries : List (Entry D width))
    (ref : Entry D width → Option (List Bool)) (default : D.Trace) : D.Trace := fun g =>
  if h : ∃ e ∈ entries, g ∈ e.1.gates then
    ((ref h.choose).getD []).getD (h.choose.1.gates.idxOf g) false
  else default g

theorem table_at {D : CircuitDescription Op} {entries : List (Entry D width)}
    {ref : Entry D width → Option (List Bool)} {default t : D.Trace} {e : Entry D width} {g : D.Gate}
    (he : e ∈ entries) (hg : g ∈ e.1.gates) (unique : ∀ e' ∈ entries, g ∈ e'.1.gates → e' = e)
    (hr : ref e = some (e.1.gates.map t)) : table entries ref default g = t g := by
  unfold table
  split
  · next h =>
    rw [unique _ h.choose_spec.1 h.choose_spec.2, hr, Option.getD_some, List.getD_eq_getElem?_getD,
      List.getElem?_map, List.getElem?_eq_getElem (List.idxOf_lt_length_of_mem hg)]
    simp [List.getElem_idxOf]
  · next h => exact absurd ⟨e, he, hg⟩ h

namespace CircuitStatement
variable {D : CircuitDescription Op} {commit : Commitment Blind width} {eval : ∀ {n}, Op n → Bits n → Bool}

theorem read_ne {p : Port D.Gate} {u v : D.Trace} (differ : p.gates.map u ≠ p.gates.map v) :
    p.read u ≠ p.read v := fun same => differ (List.map_eq_map_iff.mpr fun g mem => by
  obtain ⟨k, rfl⟩ := List.get_of_mem mem
  exact congrFun same k)

/-- Witnesses of two statements that list one entry, reading it
    differently, give a collision. -/
noncomputable def Holds.entry_collision {s s' : CircuitStatement D commit} {u : s.Witness} {w : s'.Witness}
    (hu : s.Holds eval u) (hw : s'.Holds eval w) {e : Entry D width} (he : e ∈ s.ports) (he' : e ∈ s'.ports)
    (differ : e.1.gates.map u.trace ≠ e.1.gates.map w.trace) : Collision commit :=
  hu.collision hw (List.get_of_mem he).choose (List.get_of_mem he').choose
    ((List.get_of_mem he).choose_spec.trans (List.get_of_mem he').choose_spec.symm)
    (by rw [(List.get_of_mem he).choose_spec]; exact read_ne differ)

end CircuitStatement

namespace Extracted
variable {b : Batch Pos Block} {D : CircuitDescription Op} {commit : Commitment Blind width}
  (x : Extracted b R D commit)

open Classical in
/-- What the run's extracted witnesses read at one entry, one value per
    needed block whose statement lists it. -/
noncomputable def readings (u : (Pos × Fin b.children) × R) (e : Entry D width) : List (List Bool) :=
  (b.needs u.1.1).flatMap fun j => match x.witness u.1 u.2 j with
    | some a => if e ∈ x.ports u.1 j then [e.1.gates.map a.trace] else []
    | none => []

/-- The value the run exhibits for an entry, for `Security.mode`. -/
noncomputable def value (e : Entry D width) (u : (Pos × Fin b.children) × R) : Option (List Bool) :=
  (x.readings u e).head?

/-- Two witnesses of one run read the entry differently. -/
def conflict (u : (Pos × Fin b.children) × R) (e : Entry D width) : Prop :=
  ∃ r ∈ x.readings u e, ∃ r' ∈ x.readings u e, r ≠ r'

/-- The extracted stage-one trace: each stage-one entry read as its most
    frequent reading over all runs, and false where no run exhibits one. It
    is fixed by the prover and the extractor alone. -/
noncomputable def first (trials : List R) (one : List (Entry D width)) : D.Trace :=
  table one (fun e => mode (x.value e) (b.joint trials)) fun _ => false

open Classical in
/-- The extracted stage-two trace under first sample i: the stage-one
    trace on stage-one entries, and each stage-two entry read as its most
    frequent reading over the runs under i. -/
noncomputable def second (trials : List R) (one : List (Entry D width)) (two : Pos → List (Entry D width))
    (i : Pos) : D.Trace := fun g =>
  if ∃ e ∈ one, g ∈ e.1.gates then x.first trials one g
  else table (two i) (fun e => mode (x.value e) (b.under trials i)) (x.first trials one) g

/-- Ordered pairs of runs whose witnesses read an entry differently,
    summed over the entries: pairs of any two runs for a stage-one entry,
    and of two runs under one first sample for a stage-two entry. Each is
    a collision (`pair_collides`), found by extracting from two runs. -/
noncomputable def pairs (trials : List R) (one : List (Entry D width)) (two : Pos → List (Entry D width)) : Nat :=
  (one.map fun e => hits (twice (b.joint trials)) (collide (x.value e))).sum +
    (b.positions.map fun i => ((two i).map fun e => hits (twice (b.under trials i)) (collide (x.value e))).sum).sum

theorem mem_readings {u : (Pos × Fin b.children) × R} {e : Entry D width} {r : List Bool} :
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

variable {eval : ∀ {n}, Op n → Bits n → Bool}

/-- Readings of one entry that differ, in one run or two, are a
    collision of the commitment. -/
theorem collides (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    {u u' : (Pos × Fin b.children) × R} {e : Entry D width} {r r' : List Bool}
    (hr : r ∈ x.readings u e) (hr' : r' ∈ x.readings u' e) (differ : r ≠ r') :
    Nonempty (Collision commit) := by
  obtain ⟨j, -, a, ha, he, rfl⟩ := x.mem_readings.mp hr
  obtain ⟨j', -, a', ha', he', rfl⟩ := x.mem_readings.mp hr'
  exact ⟨CircuitStatement.Holds.entry_collision (sound _ _ j a ha) (sound _ _ j' a' ha') he he' differ⟩

theorem conflict_collides (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    {u : (Pos × Fin b.children) × R} {e : Entry D width} (h : x.conflict u e) : Nonempty (Collision commit) :=
  let ⟨_, hr, _, hr', differ⟩ := h
  x.collides sound hr hr' differ

theorem pair_collides (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    {e : Entry D width} {pair : ((Pos × Fin b.children) × R) × ((Pos × Fin b.children) × R)}
    (h : collide (x.value e) pair) : Nonempty (Collision commit) := by
  obtain ⟨r, r', hr, hr', differ⟩ := h
  exact x.collides sound (List.mem_of_head? hr) (List.mem_of_head? hr') differ

/-- Where the runs that exhibit a stage-one entry all read it as τ, and
    one does, the extracted stage-one trace is τ on its gates. -/
theorem first_at {trials : List R} {one : List (Entry D width)} {e : Entry D width} {g : D.Gate} {τ : D.Trace}
    (he : e ∈ one) (hg : g ∈ e.1.gates) (unique : ∀ e' ∈ one, g ∈ e'.1.gates → e' = e)
    (some : ∃ u ∈ b.joint trials, (x.value e u).isSome)
    (all : ∀ u ∈ b.joint trials, ∀ v, x.value e u = .some v → v = e.1.gates.map τ) :
    x.first trials one g = τ g := by
  refine table_at he hg unique ?_
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (mode_isSome some)
  obtain ⟨u, hu, shown⟩ := mode_mem hv
  rw [hv, all u hu v shown]

/-- The extracted stage-one trace is false on an entry no run exhibits. -/
theorem first_default {trials : List R} {one : List (Entry D width)} {g : D.Gate}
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

/-- A reading is an opening of the entry's commitment. -/
theorem reading_opens (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    {u : (Pos × Fin b.children) × R} {e : Entry D width} {r : List Bool} (hr : r ∈ x.readings u e) :
    ∃ τ : D.Trace, r = e.1.gates.map τ ∧ Commitment.opens commit (e.1.slot, e.2) ⟨_, e.1.read τ⟩ := by
  obtain ⟨j, -, a, ha, he, rfl⟩ := x.mem_readings.mp hr
  obtain ⟨i, rfl⟩ := List.get_of_mem he
  exact ⟨a.trace, rfl, a.blind i, (sound _ _ j a ha).2 i⟩

/-- The opening relation the runs exhibit: some witness extracted on one
    of them reads the entry as this value. -/
def shown (runs : List ((Pos × Fin b.children) × R)) (e : Entry D width) (v : List Bool) : Prop :=
  ∃ u ∈ runs, v ∈ x.readings u e

/-- Binding of the commitment is binding of what any runs exhibit. -/
theorem shown_binding (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    (binding : Commitment.Binding (Commitment.opens commit)) (runs : List ((Pos × Fin b.children) × R)) :
    Commitment.Binding (x.shown runs) := by
  rintro e v v' ⟨u, -, hv⟩ ⟨u', -, hv'⟩
  obtain ⟨τ, rfl, opens⟩ := x.reading_opens sound hv
  obtain ⟨τ', rfl, opens'⟩ := x.reading_opens sound hv'
  exact Classical.byContradiction fun differ =>
    CircuitStatement.read_ne differ (eq_of_heq (Sigma.mk.inj (binding _ _ _ opens opens')).2)

/-- On runs where what they exhibit is binding, no run reads an entry two
    ways and no pair of runs does. -/
theorem bound {trials : List R} (binding : Commitment.Binding (x.shown (b.joint trials)))
    (one : List (Entry D width)) (two : Pos → List (Entry D width)) :
    x.pairs trials one two = 0 ∧ ∀ u ∈ b.joint trials, ∀ e, ¬x.conflict u e := by
  have none (runs : List ((Pos × Fin b.children) × R)) (sub : ∀ u ∈ runs, u ∈ b.joint trials) (e : Entry D width) :
      hits (twice runs) (collide (x.value e)) = 0 :=
    List.countP_eq_zero.mpr fun pair mem => by
      simp only [decide_eq_true_eq]
      rintro ⟨r, r', hr, hr', differ⟩
      obtain ⟨u, hu, mem⟩ := List.mem_flatMap.mp mem
      obtain ⟨u', hu', rfl⟩ := List.mem_map.mp mem
      exact differ (binding e r r' ⟨u, sub u hu, List.mem_of_head? hr⟩ ⟨u', sub u' hu', List.mem_of_head? hr'⟩)
  refine ⟨?_, fun u hu e ⟨r, hr, r', hr', differ⟩ => differ (binding e r r' ⟨u, hu, hr⟩ ⟨u, hu, hr'⟩)⟩
  have zero {I : Type} (l : List I) (f : I → Nat) (h : ∀ i ∈ l, f i = 0) : (l.map f).sum = 0 := by
    rw [List.map_congr_left h, sum_const]
    exact Nat.mul_zero _
  unfold pairs
  rw [zero _ _ fun e _ => none _ (fun _ h => h) e, zero _ _ fun i hi => zero _ _ fun e _ =>
    none _ (fun u hu => by rw [b.joint_eq]; exact List.mem_flatMap.mpr ⟨i, hi, hu⟩) e]

end Extracted

private theorem two_mul_le (a b : Nat) : 2 * (a * b) ≤ a * a + b * b := by
  rcases Nat.le_total a b with h | h
  · obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [Nat.mul_add, Nat.add_mul]
    have : c * a = a * c := Nat.mul_comm _ _
    omega
  · obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [Nat.mul_add, Nat.add_mul]
    have : c * b = b * c := Nat.mul_comm _ _
    omega

/-- Cauchy–Schwarz over a list, as a product of counts. -/
theorem sum_mul_sum_le {I : Type} (l : List I) (f : I → Nat) :
    (l.map f).sum * (l.map f).sum ≤ l.length * (l.map fun i => f i * f i).sum := by
  induction l with
  | nil => simp
  | cons i is ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have cross : 2 * (f i * (is.map f).sum) ≤
        is.length * (f i * f i) + (is.map fun i => f i * f i).sum := by
      clear ih
      induction is with
      | nil => simp
      | cons k ks ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_add, Nat.add_mul, Nat.one_mul]
        have := two_mul_le (f i) (f k)
        omega
    simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul]
    have : (is.map f).sum * f i = f i * (is.map f).sum := Nat.mul_comm _ _
    omega

/-- The binding term of `two_stage_binding` over all its entries: its
    square is at most the number of entries times the colliding pairs,
    summed over entries. -/
theorem binding_total {E : Type} (positions : List Pos) (one : List E) (two : Pos → List E)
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

/-- Two-stage SPOT over the circuit argument, binding charged to
    collisions. Entries of `one` are fixed before the first challenge,
    entries of `two i` given first sample i. Within the table for one
    first sample each gate lies in at most one entry, and a statement's
    port that carries a parent's boundary gate is an entry of `one`. Then
    against the extracted traces, which read no challenge, the runs
    accepted with an unexplained block are at most those where extraction
    failed, those whose own witnesses read an entry differently, and β
    departures, where β² is at most the number of entries times
    `Extracted.pairs`. Each such pair, and each run in the second term,
    gives a `Collision` (`Extracted.pair_collides`,
    `Extracted.conflict_collides`). -/
theorem two_stage_binding (b : Batch Pos Block)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width) (trials : List R) (x : Extracted b R D commit)
    (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    (parent : Block → D.Gate → Prop)
    (one : List (Entry D width)) (two : Pos → List (Entry D width))
    (separate : ∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e')
    (shared : ∀ w, ∀ j ∈ b.needs w.1, ∀ p ∈ x.ports w j,
      p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬D.boundary (parent j) g)
    (accepted : (Pos × Fin b.children) × R → Prop) :
    ∃ β : Nat,
      β * β ≤ (one.length + (b.positions.map fun i => (two i).length).sum) * x.pairs trials one two ∧
      hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1,
          ¬Explained D eval commit parent x.child x.ports (x.first trials one) (x.second trials one two) u.1 j) ≤
        hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none)
          + hits (b.joint trials) (fun u => ∃ e ∈ one ++ two u.1.1, x.conflict u e) + β := by
  let ref₁ e := mode (x.value e) (b.joint trials)
  let ref₂ i e := mode (x.value e) (b.under trials i)
  let first := x.first trials one
  let second := x.second trials one two
  refine ⟨_, binding_total b.positions one two
    (fun e => hits (b.joint trials) (departs (x.value e) (ref₁ e))) _
    (fun i e => hits (b.under trials i) (departs (x.value e) (ref₂ i e))) _
    (fun e => mode_departs _ _) (fun i e => mode_departs _ _), ?_⟩
  let lost u := accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none
  let within u := ∃ e ∈ one ++ two u.1.1, x.conflict u e
  let early u := ∃ e ∈ one, departs (x.value e) (ref₁ e) u
  let late u := ∃ e ∈ two u.1.1, departs (x.value e) (ref₂ u.1.1 e) u
  -- Each run with an unexplained block is lost, conflicted or departs.
  have cases : ∀ u, (accepted u ∧ ∃ j ∈ b.needs u.1.1,
      ¬Explained D eval commit parent x.child x.ports first second u.1 j) →
      lost u ∨ within u ∨ early u ∨ late u := by
    rintro u ⟨acc, j, hj, none⟩
    cases hw : x.witness u.1 u.2 j with
    | none => exact .inl ⟨acc, j, hj, hw⟩
    | some a =>
      refine Classical.byContradiction fun rest => none ⟨a, sound _ _ j a hw, fun p => ?_⟩
      have rest : ¬within u ∧ ¬early u ∧ ¬late u := by
        refine ⟨fun h => rest (.inr (.inl h)), fun h => rest (.inr (.inr (.inl h))),
          fun h => rest (.inr (.inr (.inr h)))⟩
      let e := (x.ports u.1 j).get p
      have he : e ∈ x.ports u.1 j := List.get_mem _ _
      have hr : e.1.gates.map a.trace ∈ x.readings u e := x.mem_readings.mpr ⟨j, hj, a, hw, he, rfl⟩
      have inTable : e ∈ one ++ two u.1.1 := by
        rcases shared u.1 j hj e he with h | h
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
          rest.1 ⟨e, inTable, r, List.mem_of_head? hr0, _, hr, differ⟩)
      have agree : ∀ g ∈ e.1.gates, refine D (parent j) first (second u.1.1) g = a.trace g := by
        intro g hg
        by_cases first_stage : e ∈ one
        · have hr₁e : ref₁ e = some (e.1.gates.map a.trace) := Classical.byContradiction fun ne =>
            rest.2.1 ⟨e, first_stage, _, shown, fun same => ne same.symm⟩
          have value : first g = a.trace g := table_at first_stage hg
            (fun e' he' hg' => separate u.1.1 e' (List.mem_append_left _ he') e inTable g hg' hg) hr₁e
          unfold refine
          split
          · exact value
          · simp only [second, Extracted.second]
            rw [ite_eq_left ⟨e, first_stage, hg⟩]
            exact value
        · obtain ⟨second_stage, inside⟩ := (shared u.1 j hj e he).resolve_left first_stage
          have hr₂e : ref₂ u.1.1 e = some (e.1.gates.map a.trace) := Classical.byContradiction fun ne =>
            rest.2.2 ⟨e, second_stage, _, shown, fun same => ne same.symm⟩
          unfold refine
          rw [ite_eq_right (inside g hg)]
          simp only [second, Extracted.second]
          rw [ite_eq_right fun ⟨e', he', hg'⟩ => first_stage
            (separate u.1.1 e' (List.mem_append_left _ he') e inTable g hg' hg ▸ he')]
          exact table_at second_stage hg
            (fun e' he' hg' => separate u.1.1 e' (List.mem_append_right _ he') e inTable g hg' hg) hr₂e
      funext k
      exact (agree _ (List.get_mem _ _)).symm
  have bound₁ : hits (b.joint trials) early ≤
      (one.map fun e => hits (b.joint trials) (departs (x.value e) (ref₁ e))).sum :=
    hits.union _ _ _ _ fun _ _ => Nat.le_refl _
  have bound₂ : hits (b.joint trials) late ≤ (b.positions.map fun i =>
      ((two i).map fun e => hits (b.under trials i) (departs (x.value e) (ref₂ i e))).sum).sum := by
    rw [b.joint_eq, hits.flatMap]
    refine sum_le _ fun i _ => Nat.le_trans (hits.mono_mem _ fun u mem h => ?_)
      (hits.union _ _ _ _ fun _ _ => Nat.le_refl _)
    rw [← Batch.first_of_under mem]
    exact h
  simp only [Nat.add_assoc]
  exact Nat.le_trans (hits.split _ cases) (Nat.add_le_add_left
    (Nat.le_trans (hits.split _ fun _ h => h) (Nat.add_le_add_left
      (Nat.le_trans (hits.split _ fun _ h => h) (Nat.add_le_add bound₁ bound₂)) _)) _)

open Classical in
/-- Two-stage SPOT over extracted witnesses. `two_stage_binding`, and
    with it either enough positions survive the blocks incorrect at the
    extracted stage-one trace, or the accepted runs are at most the
    undetected sample pairs, once for each trial, and the same three
    terms. -/
theorem two_stage_extracted (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width) (trials : List R) (x : Extracted b R D commit)
    (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    (parent : Block → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, x.child j k g)
    (apart : ∀ j k l g, x.child j k g → x.child j l g → k = l)
    (ported : ∀ w j g, D.boundary (x.child j w.2) g → ∃ p ∈ x.ports w j, g ∈ p.1.gates)
    (one : List (Entry D width)) (two : Pos → List (Entry D width))
    (separate : ∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e')
    (shared : ∀ w, ∀ j ∈ b.needs w.1, ∀ p ∈ x.ports w j,
      p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬D.boundary (parent j) g)
    (accepted : (Pos × Fin b.children) × R → Prop) :
    ∃ β : Nat,
      β * β ≤ (one.length + (b.positions.map fun i => (two i).length).sum) * x.pairs trials one two ∧
      hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1,
          ¬Explained D eval commit parent x.child x.ports (x.first trials one) (x.second trials one two) u.1 j) ≤
        hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none)
          + hits (b.joint trials) (fun u => ∃ e ∈ one ++ two u.1.1, x.conflict u e) + β ∧
      (t.minSurvivors ≤ (credited b.positions b.needs fun j =>
          decide (incorrect D eval (fun g => some (x.first trials one g)) parent j)).length ∨
        hits (b.joint trials) accepted ≤ trials.length * t.maxUndetected
          + hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none)
          + hits (b.joint trials) (fun u => ∃ e ∈ one ++ two u.1.1, x.conflict u e) + β) := by
  obtain ⟨β, small, explained⟩ := two_stage_binding b D eval commit trials x sound parent one two separate shared
    accepted
  refine ⟨β, small, explained, ?_⟩
  rcases two_stage_argument b t check D eval commit parent x.child cover apart (x.first trials one)
    (x.second trials one two) x.ports ported trials accepted with enough | rare
  · exact .inl enough
  · exact .inr (by omega)

open Classical in
/-- `two_stage_extracted` on runs where what they exhibit is binding:
    only the runs where extraction failed remain. A deployment charges the
    runs outside the binding event separately, as `Extracted.pairs`. -/
theorem two_stage_bound (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width) (trials : List R) (x : Extracted b R D commit)
    (sound : ∀ w r j a, x.witness w r j = some a → CircuitStatement.Holds _ eval a)
    (binding : Commitment.Binding (x.shown (b.joint trials)))
    (parent : Block → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, x.child j k g)
    (apart : ∀ j k l g, x.child j k g → x.child j l g → k = l)
    (ported : ∀ w j g, D.boundary (x.child j w.2) g → ∃ p ∈ x.ports w j, g ∈ p.1.gates)
    (one : List (Entry D width)) (two : Pos → List (Entry D width))
    (separate : ∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e')
    (shared : ∀ w, ∀ j ∈ b.needs w.1, ∀ p ∈ x.ports w j,
      p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬D.boundary (parent j) g)
    (accepted : (Pos × Fin b.children) × R → Prop) :
    hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1,
        ¬Explained D eval commit parent x.child x.ports (x.first trials one) (x.second trials one two) u.1 j) ≤
      hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none) ∧
    (t.minSurvivors ≤ (credited b.positions b.needs fun j =>
        decide (incorrect D eval (fun g => some (x.first trials one g)) parent j)).length ∨
      hits (b.joint trials) accepted ≤ trials.length * t.maxUndetected
        + hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, x.witness u.1 u.2 j = none)) := by
  obtain ⟨β, small, explained, survive⟩ := two_stage_extracted b t check D eval commit trials x sound parent
    cover apart ported one two separate shared accepted
  obtain ⟨pairs, single⟩ := x.bound binding one two
  have conflicts : hits (b.joint trials) (fun u => ∃ e ∈ one ++ two u.1.1, x.conflict u e) = 0 :=
    List.countP_eq_zero.mpr fun u mem => by
      simp only [decide_eq_true_eq]
      exact fun ⟨e, _, c⟩ => single u mem e c
  have zero : β = 0 := by
    rw [pairs, Nat.mul_zero] at small
    exact (Nat.mul_eq_zero.mp (Nat.le_zero.mp small)).elim id id
  rw [conflicts, zero] at explained survive
  exact ⟨explained, survive⟩

end Verity.Compute
