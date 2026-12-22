import security.Proofs.Accounting.Compute.Binding
import evidence.Examples.Circuit

/-! Two-stage SPOT binding on one input gate read by two needed blocks.
    When both statements list one stage-one entry, an accepted sample
    credits its position. When each lists its own commitment to the gate,
    every sample is exceptional for every reference, no extraction fails
    and no entry is ever read two ways: no collision exists, and the
    layout breaks the separation `two_stage_binding` requires. -/
set_option autoImplicit false
namespace Verity.Examples.Binding
open Security Compute PoUW
open Circuit (Op eval padded bit)

/-- One input gate. -/
def single : CircuitDescription Op where
  size := 1
  gate | ⟨0, _⟩ => .input
  outputCount := 0
  output := Fin.elim0

def g0 : single.Gate := ⟨0, Nat.zero_lt_one⟩

/-- One first sample, one second sample, two needed blocks. -/
def batch : Batch Unit Bool := ⟨[()], fun _ => [false, true], 1⟩

def target : Target := ⟨1, 0, 0⟩

theorem check : sufficient batch.positions.length batch.children target = true := by decide

/-- Every block is the whole circuit, refined into itself. -/
def parent : Bool → single.Gate → Prop := fun _ _ => True

def port : Port single.Gate := ⟨0, [g0]⟩

/-- Block j commits to g0 as `v j` and its witness reads g0 as `v j`. -/
def layout (v : Bool → Bool) : Extracted batch single padded where
  child _ _ _ := True
  ports _ j := [(port, bit (v j))]
  witness _ j := some ⟨fun _ => v j, fun _ => false⟩

theorem sound (v : Bool → Bool) : ∀ w j a, (layout v).witness w j = some a →
    CircuitStatement.Holds _ eval a := by
  intro w j a h
  cases h
  refine ⟨fun g _ => ?_, fun i => ?_⟩
  · match g with
    | ⟨0, _⟩ => trivial
  · match i with
    | ⟨0, _⟩ => rfl

theorem gate (g : single.Gate) : g = g0 := Fin.ext (Nat.lt_one_iff.mp g.isLt)

theorem boundary (inside : single.Gate → Prop) (h : inside g0) (g : single.Gate) :
    single.boundary inside g := by
  rw [gate g]
  exact .inl (.inl ⟨h, rfl⟩)

theorem sample (w : Unit × Fin batch.children) : w = ((), ⟨0, Nat.zero_lt_one⟩) :=
  Prod.ext rfl (Fin.ext (Nat.lt_one_iff.mp w.2.isLt))

theorem samples : batch.samples = [((), ⟨0, Nat.zero_lt_one⟩)] := rfl

theorem hits_zero {R : Type} (runs : List R) {event : R → Prop} (never : ∀ w, ¬event w) :
    hits runs event = 0 :=
  List.countP_eq_zero.mpr fun w _ h => never w (by simpa using h)

theorem hits_all {R : Type} (runs : List R) {event : R → Prop} (always : ∀ w, event w) :
    hits runs event = runs.length :=
  List.countP_eq_length.mpr fun w _ => by simpa using always w

theorem bit_inj {a c : Bool} (h : bit a = bit c) : a = c := by
  have := congrFun h ⟨1, by decide⟩
  cases a <;> cases c <;> simp_all [bit, padded]

/-- Every reading of an entry in one sample is the same. -/
theorem consistent (v : Bool → Bool) (w) (e : Entry single 2) : ¬(layout v).conflict w e := by
  rintro ⟨r, hr, r', hr', differ⟩
  obtain ⟨j, -, a, ha, he, rfl⟩ := (layout v).mem_readings.mp hr
  obtain ⟨j', -, a', ha', he', rfl⟩ := (layout v).mem_readings.mp hr'
  cases ha
  cases ha'
  simp only [layout, List.mem_singleton] at he he'
  have := bit_inj (congrArg Prod.snd (he.symm.trans he'))
  exact differ (by simp [this])

/-- With one sample, no pair of runs reads an entry two ways. -/
theorem no_pairs (v : Bool → Bool) (e : Entry single 2) :
    hits (twice batch.samples) (collide ((layout v).value e)) = 0 := by
  refine hits_zero _ fun pair h => ?_
  obtain ⟨r, r', hr, hr', differ⟩ := h
  rw [sample pair.1, sample pair.2] at *
  exact differ (Option.some.inj (hr.symm.trans hr'))

theorem no_failures (v : Bool → Bool) (accepted : Unit × Fin batch.children → Prop) :
    hits batch.samples (fun w => accepted w ∧ ∃ j ∈ batch.needs w.1, (layout v).witness w j = none) = 0 := by
  refine hits_zero _ fun w ⟨_, j, _, failed⟩ => ?_
  cases failed

theorem no_conflicts (v : Bool → Bool) (table : Unit → List (Entry single 2)) :
    hits batch.samples (fun w => ∃ e ∈ table w.1, (layout v).conflict w e) = 0 := by
  exact hits_zero _ fun w ⟨e, _, c⟩ => consistent v w e c

open Classical in
/-- Both blocks list the stage-one entry g0 ↦ true. The accepted
    sample credits its position: neither block is incorrect at the
    stage-one trace the theorem fixes. -/
theorem positive : ∃ first : single.Trace, target.budget ≤
    (credited batch.positions batch.needs fun j =>
      decide (incorrect single eval (fun g => some (first g)) parent j)).length + target.residual := by
  obtain ⟨first, β, small, result⟩ := two_stage_binding_total batch target check single eval padded
    (layout fun _ => true) (sound _) parent (fun _ _ => ⟨fun _ => ⟨⟨0, Nat.zero_lt_one⟩, trivial⟩, fun _ => trivial⟩)
    (fun _ k l _ _ _ => Fin.ext ((Nat.lt_one_iff.mp k.isLt).trans (Nat.lt_one_iff.mp l.isLt).symm))
    (fun _ _ g _ => ⟨_, List.mem_singleton_self _, by rw [gate g]; exact List.mem_singleton_self _⟩)
    [(port, bit true)] (fun _ => [])
    (fun _ e he e' he' _ _ _ => by simp at he he'; rw [he, he'])
    (fun _ _ _ p hp => .inl (by simpa [layout] using hp)) fun _ => True
  refine ⟨first, result.resolve_right fun bound => ?_⟩
  simp only [no_pairs] at small
  have square : β * β = 0 := by simpa [batch] using small
  have zero : β = 0 := (Nat.mul_eq_zero.mp square).elim id id
  have lost : hits batch.samples (fun w => True ∧ ∃ j ∈ batch.needs w.1,
      (layout fun _ => true).witness w j = none) = 0 := no_failures _ _
  have within : hits batch.samples (fun w => ∃ e ∈ [(port, bit true)] ++ [],
      (layout fun _ => true).conflict w e) = 0 := no_conflicts _ fun _ => _
  have one : hits batch.samples (fun _ => True) = 1 := by rw [samples]; simp [hits]
  have : target.maxUndetected = 0 := rfl
  omega

/-- Block j commits to g0 as !j. -/
abbrev split := layout not

/-- Without shared entries, every sample is exceptional for every
    stage-one and stage-two reference, as in `two_stage_argument`. -/
theorem exceptional (first : single.Trace) (second : Unit → Bool → single.Trace) :
    hits batch.samples (fun w => ∃ j ∈ batch.needs w.1,
      ¬∃ a : (⟨split.child j w.2, split.ports w j⟩ : CircuitStatement single padded).Witness,
        CircuitStatement.Holds _ eval a ∧
          CircuitStatement.Follows _ a (refine single (parent j) first (second w.1 j))) =
      batch.samples.length := by
  refine hits_all _ fun w => ⟨first g0, by cases first g0 <;> simp [batch], ?_⟩
  rintro ⟨a, holds, follows⟩
  have pad := congrFun (holds.2 ⟨0, Nat.zero_lt_one⟩) ⟨0, by decide⟩
  have value := congrFun (holds.2 ⟨0, Nat.zero_lt_one⟩) ⟨1, by decide⟩
  have read := congrFun (follows ⟨0, Nat.zero_lt_one⟩) ⟨0, Nat.zero_lt_one⟩
  change a.blind ⟨0, Nat.zero_lt_one⟩ = false at pad
  change (a.trace g0 ^^ a.blind ⟨0, Nat.zero_lt_one⟩) = (!first g0 ^^ false) at value
  change a.trace g0 = refine single (parent (first g0)) first (second w.1 (first g0)) g0 at read
  have edge : refine single (parent (first g0)) first (second w.1 (first g0)) g0 = first g0 := by
    unfold refine
    exact ite_eq_left (boundary _ trivial g0)
  rw [pad, read, edge] at value
  revert value
  cases first g0 <;> decide

/-- No extraction fails, no sample reads an entry two ways and no pair
    of runs does: the exceptional count has no collision to charge. -/
theorem uncharged (accepted : Unit × Fin batch.children → Prop) (e : Entry single 2) :
    hits batch.samples (fun w => accepted w ∧ ∃ j ∈ batch.needs w.1, split.witness w j = none) = 0 ∧
      (∀ w, ¬split.conflict w e) ∧ hits (twice batch.samples) (collide (split.value e)) = 0 :=
  ⟨no_failures _ _, fun w => consistent _ w e, no_pairs _ e⟩

/-- Every table that lists both statements' ports, as `shared` requires
    since g0 lies on each parent's boundary, puts g0 in two entries. -/
theorem not_separate (one : List (Entry single 2)) (two : Unit → List (Entry single 2))
    (shared : ∀ w, ∀ j ∈ batch.needs w.1, ∀ p ∈ split.ports w j,
      p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬single.boundary (parent j) g) :
    ¬∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e' := by
  intro separate
  have listed (j : Bool) : (port, bit !j) ∈ one ++ two () := by
    rcases shared ((), ⟨0, Nat.zero_lt_one⟩) j (by cases j <;> simp [batch]) _ List.mem_cons_self with h | h
    · exact List.mem_append_left _ h
    · exact absurd (boundary _ trivial g0) (h.2 g0 List.mem_cons_self)
  have := separate () _ (listed false) _ (listed true) g0 List.mem_cons_self List.mem_cons_self
  exact absurd (bit_inj (congrArg Prod.snd this)) (by decide)

end Verity.Examples.Binding
