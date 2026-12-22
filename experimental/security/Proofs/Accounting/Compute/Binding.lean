import security.Proofs.Accounting.Compute.Argument
import security.Proofs.Protocols.Binding

/-! Two-stage SPOT over the circuit argument with its references fixed
    by the runs. Stage-one entries are fixed before the first challenge
    and stage-two entries given the first sample. Each accepted sample is
    undetected, lost to extraction, or one whose witnesses read a shared
    entry differently from its most frequent value. Departures from that
    value are charged to pairs of runs that read the entry differently,
    each a collision of the commitment. -/
set_option autoImplicit false
namespace Verity.Compute
open Security PoUW
variable {Block Pos : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}

/-- A port with its commitment, as a statement lists it. -/
abbrev Entry (D : CircuitDescription Op) (width : Nat) := Port D.Gate × Bits width

/-- The second samples under one first sample. -/
def Batch.row (b : Batch Pos Block) (i : Pos) : List (Pos × Fin b.children) :=
  (List.finRange b.children).map (Prod.mk i)

/-- For each sample and needed block, the statement SPOT selects and the
    witness the argument's extractor returned for it, or none when
    extraction failed. -/
structure Extracted (b : Batch Pos Block) (D : CircuitDescription Op) (commit : Commitment Blind width) where
  child : Block → Fin b.children → D.Gate → Prop
  ports : Pos × Fin b.children → Block → Ports D.Gate width
  witness : ∀ w j, Option (⟨child j w.2, ports w j⟩ : CircuitStatement D commit).Witness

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
  (x : Extracted b D commit)

open Classical in
/-- What the sample's extracted witnesses read at one entry, one value
    per needed block whose statement lists it. -/
noncomputable def readings (w : Pos × Fin b.children) (e : Entry D width) : List (List Bool) :=
  (b.needs w.1).flatMap fun j => match x.witness w j with
    | some a => if e ∈ x.ports w j then [e.1.gates.map a.trace] else []
    | none => []

/-- The value the sample exhibits for an entry, for `Security.reference`. -/
noncomputable def value (e : Entry D width) (w : Pos × Fin b.children) : Option (List Bool) :=
  (x.readings w e).head?

/-- Two witnesses of one sample read the entry differently. -/
def conflict (w : Pos × Fin b.children) (e : Entry D width) : Prop :=
  ∃ r ∈ x.readings w e, ∃ r' ∈ x.readings w e, r ≠ r'

theorem mem_readings {w : Pos × Fin b.children} {e : Entry D width} {r : List Bool} :
    r ∈ x.readings w e ↔ ∃ j ∈ b.needs w.1, ∃ a, x.witness w j = some a ∧ e ∈ x.ports w j ∧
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

/-- Readings of one entry that differ, in one sample or two, are a
    collision of the commitment. -/
theorem collides (sound : ∀ w j a, x.witness w j = some a → CircuitStatement.Holds _ eval a)
    {w w' : Pos × Fin b.children} {e : Entry D width} {r r' : List Bool}
    (hr : r ∈ x.readings w e) (hr' : r' ∈ x.readings w' e) (differ : r ≠ r') :
    Nonempty (Collision commit) := by
  obtain ⟨j, -, a, ha, he, rfl⟩ := x.mem_readings.mp hr
  obtain ⟨j', -, a', ha', he', rfl⟩ := x.mem_readings.mp hr'
  exact ⟨CircuitStatement.Holds.entry_collision (sound w j a ha) (sound w' j' a' ha') he he' differ⟩

theorem conflict_collides (sound : ∀ w j a, x.witness w j = some a → CircuitStatement.Holds _ eval a)
    {w : Pos × Fin b.children} {e : Entry D width} (h : x.conflict w e) : Nonempty (Collision commit) :=
  let ⟨_, hr, _, hr', differ⟩ := h
  x.collides sound hr hr' differ

theorem pair_collides (sound : ∀ w j a, x.witness w j = some a → CircuitStatement.Holds _ eval a)
    {e : Entry D width} {pair : (Pos × Fin b.children) × (Pos × Fin b.children)}
    (h : collide (x.value e) pair) : Nonempty (Collision commit) := by
  obtain ⟨r, r', hr, hr', differ⟩ := h
  exact x.collides sound (List.mem_of_head? hr) (List.mem_of_head? hr') differ

end Extracted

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

private theorem hits_flatMap {R I : Type} (l : List I) (f : I → List R) (event : R → Prop) :
    hits (l.flatMap f) event = (l.map fun i => hits (f i) event).sum := by
  unfold hits
  rw [List.countP_flatMap]
  rfl

private theorem hits_mono_mem {R : Type} (runs : List R) {a c : R → Prop} (sub : ∀ w ∈ runs, a w → c w) :
    hits runs a ≤ hits runs c := by
  apply List.countP_mono_left
  simpa only [decide_eq_true_eq] using sub

private theorem sum_le {I : Type} (l : List I) {f g : I → Nat} (le : ∀ i ∈ l, f i ≤ g i) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons i is ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (le i List.mem_cons_self) (ih fun k hk => le k (List.mem_cons_of_mem _ hk))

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

open Classical in
/-- Two-stage SPOT over the circuit argument, binding charged to
    collisions. Entries of `one` are fixed before the first challenge,
    entries of `two i` given first sample i. Within the table for one
    first sample each gate lies in at most one entry, and a statement's
    port that carries a parent's boundary gate is an entry of `one`. Then
    one stage-one trace, fixed for the whole experiment, decides which
    blocks are incorrect, and the accepted samples are at most the
    undetected ones, the samples where extraction failed, those whose own
    witnesses read an entry differently, and the departures from each
    entry's reference. The square of each entry's departures is at most
    the pairs of runs, of whole samples for stage one and of second
    samples under one first sample for stage two, whose witnesses read it
    differently. Each such pair, and each sample in the third term, gives
    a `Collision` (`Extracted.pair_collides`, `Extracted.conflict_collides`). -/
theorem two_stage_binding (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width) (x : Extracted b D commit)
    (sound : ∀ w j a, x.witness w j = some a → CircuitStatement.Holds _ eval a)
    (parent : Block → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, x.child j k g)
    (apart : ∀ j k l g, x.child j k g → x.child j l g → k = l)
    (ported : ∀ w j g, D.boundary (x.child j w.2) g → ∃ p ∈ x.ports w j, g ∈ p.1.gates)
    (one : List (Entry D width)) (two : Pos → List (Entry D width))
    (separate : ∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e')
    (shared : ∀ w, ∀ j ∈ b.needs w.1, ∀ p ∈ x.ports w j,
      p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬D.boundary (parent j) g)
    (accepted : Pos × Fin b.children → Prop) :
    ∃ first : D.Trace, ∃ depart₁ : Entry D width → Nat, ∃ depart₂ : Pos → Entry D width → Nat,
      (∀ e, depart₁ e * depart₁ e ≤ hits (twice b.samples) (collide (x.value e))) ∧
      (∀ i e, depart₂ i e * depart₂ i e ≤ hits (twice (b.row i)) (collide (x.value e))) ∧
      (t.budget ≤ (credited b.positions b.needs fun j =>
          decide (incorrect D eval (fun g => some (first g)) parent j)).length + t.residual ∨
        hits b.samples accepted ≤ t.maxUndetected
          + hits b.samples (fun w => accepted w ∧ ∃ j ∈ b.needs w.1, x.witness w j = none)
          + hits b.samples (fun w => ∃ e ∈ one ++ two w.1, x.conflict w e)
          + (one.map depart₁).sum + (b.positions.map fun i => ((two i).map (depart₂ i)).sum).sum) := by
  let ref₁ e := (Security.reference (x.value e) b.samples).choose
  have hr₁ e := (Security.reference (x.value e) b.samples).choose_spec
  let ref₂ i e := (Security.reference (x.value e) (b.row i)).choose
  have hr₂ i e := (Security.reference (x.value e) (b.row i)).choose_spec
  let first : D.Trace := table one ref₁ fun _ => false
  let second : Pos → D.Trace := fun i g =>
    if ∃ e ∈ one, g ∈ e.1.gates then first g else table (two i) (ref₂ i) first g
  refine ⟨first, fun e => hits b.samples (departs (x.value e) (ref₁ e)),
    fun i e => hits (b.row i) (departs (x.value e) (ref₂ i e)), hr₁, hr₂, ?_⟩
  rcases two_stage_argument b t check D eval commit parent x.child cover apart first
    (fun i _ => second i) _ (fun _ => decide_eq_true_iff) accepted x.ports ported with enough | rare
  · exact Or.inl enough
  right
  let lost w := accepted w ∧ ∃ j ∈ b.needs w.1, x.witness w j = none
  let within w := ∃ e ∈ one ++ two w.1, x.conflict w e
  let early w := ∃ e ∈ one, departs (x.value e) (ref₁ e) w
  let late w := ∃ e ∈ two w.1, departs (x.value e) (ref₂ w.1 e) w
  -- Each exceptional sample is lost, conflicted or departs.
  have cases : ∀ w, (accepted w ∧ ∃ j ∈ b.needs w.1,
      ¬∃ a : (⟨x.child j w.2, x.ports w j⟩ : CircuitStatement D commit).Witness,
        CircuitStatement.Holds _ eval a ∧
          CircuitStatement.Follows _ a (refine D (parent j) first (second w.1))) →
      lost w ∨ within w ∨ early w ∨ late w := by
    rintro w ⟨acc, j, hj, none⟩
    cases hw : x.witness w j with
    | none => exact .inl ⟨acc, j, hj, hw⟩
    | some a =>
      refine Classical.byContradiction fun rest => none ⟨a, sound w j a hw, fun p => ?_⟩
      have rest : ¬within w ∧ ¬early w ∧ ¬late w := by
        refine ⟨fun h => rest (.inr (.inl h)), fun h => rest (.inr (.inr (.inl h))),
          fun h => rest (.inr (.inr (.inr h)))⟩
      let e := (x.ports w j).get p
      have he : e ∈ x.ports w j := List.get_mem _ _
      have hr : e.1.gates.map a.trace ∈ x.readings w e := x.mem_readings.mpr ⟨j, hj, a, hw, he, rfl⟩
      have inTable : e ∈ one ++ two w.1 := by
        rcases shared w j hj e he with h | h
        · exact List.mem_append_left _ h
        · exact List.mem_append_right _ h.1
      have shown : x.value e w = some (e.1.gates.map a.trace) := by
        obtain ⟨r, hr0⟩ : ∃ r, x.value e w = some r := Option.isSome_iff_exists.mp (by
          unfold Extracted.value
          cases h : x.readings w e with
          | nil => rw [h] at hr; simp at hr
          | cons => rfl)
        rw [hr0]
        refine congrArg some (Classical.byContradiction fun differ =>
          rest.1 ⟨e, inTable, r, List.mem_of_head? hr0, _, hr, differ⟩)
      have agree : ∀ g ∈ e.1.gates, refine D (parent j) first (second w.1) g = a.trace g := by
        intro g hg
        by_cases first_stage : e ∈ one
        · have hr₁e : ref₁ e = some (e.1.gates.map a.trace) := Classical.byContradiction fun ne =>
            rest.2.1 ⟨e, first_stage, _, shown, fun same => ne same.symm⟩
          have value : first g = a.trace g := table_at first_stage hg
            (fun e' he' hg' => separate w.1 e' (List.mem_append_left _ he') e inTable g hg' hg) hr₁e
          unfold refine
          split
          · exact value
          · simp only [second]
            rw [ite_eq_left ⟨e, first_stage, hg⟩]
            exact value
        · obtain ⟨second_stage, inside⟩ := (shared w j hj e he).resolve_left first_stage
          have hr₂e : ref₂ w.1 e = some (e.1.gates.map a.trace) := Classical.byContradiction fun ne =>
            rest.2.2 ⟨e, second_stage, _, shown, fun same => ne same.symm⟩
          unfold refine
          rw [ite_eq_right (inside g hg)]
          simp only [second]
          rw [ite_eq_right fun ⟨e', he', hg'⟩ => first_stage
            (separate w.1 e' (List.mem_append_left _ he') e inTable g hg' hg ▸ he')]
          exact table_at second_stage hg
            (fun e' he' hg' => separate w.1 e' (List.mem_append_right _ he') e inTable g hg' hg) hr₂e
      funext k
      exact (agree _ (List.get_mem _ _)).symm
  have bound₁ : hits b.samples early ≤ (one.map fun e => hits b.samples (departs (x.value e) (ref₁ e))).sum :=
    hits.union _ _ _ _ fun _ _ => Nat.le_refl _
  have bound₂ : hits b.samples late ≤
      (b.positions.map fun i => ((two i).map fun e => hits (b.row i) (departs (x.value e) (ref₂ i e))).sum).sum := by
    change hits (b.positions.flatMap b.row) late ≤ _
    rw [hits_flatMap]
    refine sum_le _ fun i _ => Nat.le_trans (hits_mono_mem _ fun w mem h => ?_)
      (hits.union _ _ _ _ fun _ _ => Nat.le_refl _)
    obtain ⟨k, -, rfl⟩ := List.mem_map.mp mem
    exact h
  refine Nat.le_trans rare ?_
  simp only [Nat.add_assoc]
  exact Nat.add_le_add_left (Nat.le_trans (hits.split b.samples cases) (Nat.add_le_add_left
    (Nat.le_trans (hits.split b.samples fun _ h => h) (Nat.add_le_add_left
      (Nat.le_trans (hits.split b.samples fun _ h => h) (Nat.add_le_add bound₁ bound₂)) _)) _)) _

open Classical in
/-- `two_stage_binding` with one binding term β over all entries: β² is
    at most the number of entries, `one` plus every `two i`, times the
    colliding pairs summed over entries. -/
theorem two_stage_binding_total (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width) (x : Extracted b D commit)
    (sound : ∀ w j a, x.witness w j = some a → CircuitStatement.Holds _ eval a)
    (parent : Block → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, x.child j k g)
    (apart : ∀ j k l g, x.child j k g → x.child j l g → k = l)
    (ported : ∀ w j g, D.boundary (x.child j w.2) g → ∃ p ∈ x.ports w j, g ∈ p.1.gates)
    (one : List (Entry D width)) (two : Pos → List (Entry D width))
    (separate : ∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e')
    (shared : ∀ w, ∀ j ∈ b.needs w.1, ∀ p ∈ x.ports w j,
      p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬D.boundary (parent j) g)
    (accepted : Pos × Fin b.children → Prop) :
    ∃ first : D.Trace, ∃ β : Nat,
      β * β ≤ (one.length + (b.positions.map fun i => (two i).length).sum) *
        ((one.map fun e => hits (twice b.samples) (collide (x.value e))).sum +
          (b.positions.map fun i => ((two i).map fun e => hits (twice (b.row i)) (collide (x.value e))).sum).sum) ∧
      (t.budget ≤ (credited b.positions b.needs fun j =>
          decide (incorrect D eval (fun g => some (first g)) parent j)).length + t.residual ∨
        hits b.samples accepted ≤ t.maxUndetected
          + hits b.samples (fun w => accepted w ∧ ∃ j ∈ b.needs w.1, x.witness w j = none)
          + hits b.samples (fun w => ∃ e ∈ one ++ two w.1, x.conflict w e) + β) := by
  obtain ⟨first, d₁, d₂, h₁, h₂, result⟩ := two_stage_binding b t check D eval commit x sound parent cover apart
    ported one two separate shared accepted
  refine ⟨first, _, binding_total b.positions one two d₁ _ d₂ _ h₁ h₂, ?_⟩
  rcases result with enough | rare
  · exact .inl enough
  · exact .inr (by omega)

end Verity.Compute
