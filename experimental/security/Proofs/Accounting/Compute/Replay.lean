module

public import verity.circuits.Evaluation
public import security.Proofs.Complexity
public import security.Proofs.Correspondence

@[expose] public section

/- One circuit covering the periods being priced. Positions can refer to
   different periods. Replacing a gate requires one fixed source over
   the whole set of runs, including all variation of the public salts. -/
namespace Verity.Replay
open CircuitDescription
variable {Op : Nat → Type} {Run Pos : Type} (C : CircuitDescription Op)
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- A supplied bit becomes an input at the same index. Output and wire
    indices stay valid, but old block descriptions no longer apply. -/
def substitute (r : List (C.Gate × Pos)) : CircuitDescription Op where
  size := C.size
  gate g := if (r.lookup g).isNone then C.gate g else .input
  outputCount := C.outputCount
  output := C.output

theorem substitute_count (r : List (C.Gate × Pos)) :
    ((substitute C r).computedGates).length =
      (C.computedGates.filter fun g => (r.lookup g).isNone).length := by
  unfold CircuitDescription.computedGates
  rw [List.filter_filter]
  apply congrArg List.length
  apply congrArg (fun f => (List.finRange C.size).filter f)
  funext g
  change C.Gate at g
  cases hit : r.lookup g <;> cases gate : C.gate g <;>
    simp [CircuitDescription.computed, substitute, hit, gate]

def supplied (r : List (C.Gate × Pos)) (x : C.Trace) (v : Pos → Bool) : C.Trace :=
  fun g => match r.lookup g with
    | some p => v p
    | none => x g

def run (r : List (C.Gate × Pos)) (x : C.Trace) (v : Pos → Bool) : C.Trace :=
  evaluate (substitute C r) eval (supplied C r x v)

/-- No computed value is available in the original input. -/
def inputs (x : C.Trace) : C.Trace := fun g => if C.computed g then false else x g

theorem run_eq (r : List (C.Gate × Pos)) (x : C.Trace) (v : Pos → Bool)
    (honest : ∀ g, C.correctAt eval x g)
    (agrees : ∀ p ∈ r, x p.1 = v p.2) :
    run C eval r (inputs C x) v = x := by
  apply evaluate_eq (substitute C r) eval
  · intro g
    change C.Gate at g
    have ok := honest g
    cases hit : r.lookup g <;> cases gate : C.gate g <;>
      simp [CircuitDescription.correctAt, substitute, hit, gate] at ok ⊢
    exact ok
  · intro g hg
    change C.Gate at g
    cases hit : r.lookup g with
    | some p =>
      obtain ⟨l,t,eq,_⟩ := List.lookup_eq_some_iff.mp hit
      simpa [supplied, hit] using (agrees (g,p) (by rw [eq]; simp)).symm
    | none =>
      have free : C.computed g = false := by
        cases gate : C.gate g <;> simp [CircuitDescription.computed, substitute, hit, gate] at hg ⊢
      simp [supplied, hit, inputs, free]

/-- Choose distinct gates in the supplied list. Each position may use a different
    source, but the positions and the rewiring are fixed on the same E. -/
theorem of_matches (E : Run → Prop) (x : Run → C.Trace) (v : Run → Pos → Bool)
    (honest : ∀ w, E w → ∀ g, C.correctAt eval (x w) g)
    (ops : List C.Gate) (positions : List Pos)
    (supply : Matches E x v (· ∈ ops) (· ∈ positions))
    (distinct : DistinctOn E v positions) :
    ∃ r : List (C.Gate × Pos), r.map Prod.snd = positions ∧
      (r.map Prod.fst).Nodup ∧ (∀ p ∈ r, p.1 ∈ ops) ∧
      ∀ w, E w → run C eval r (inputs C (x w)) (v w) = x w := by
  obtain ⟨r,eq,unique,ok⟩ := supply.assign distinct
  refine ⟨r,eq,unique,fun p h => (ok p h).1,fun w h => run_eq C eval r (x w) (v w) (honest w h)
    (fun p hp => (ok p hp).2 w h)⟩

/-- Charge the same rewiring against any collection containing its
    sources, for instance a selected block or the entire circuit. -/
theorem charge (ops : List C.Gate) (once : ops.Nodup) (r : List (C.Gate × Pos))
    (unique : (r.map Prod.fst).Nodup) (inside : ∀ p ∈ r, p.1 ∈ ops) :
    (ops.filter fun g => (r.lookup g).isNone).length + r.length ≤ ops.length := by
  let left := ops.filter fun g => (r.lookup g).isNone
  have nodup : (left ++ r.map Prod.fst).Nodup := by
    refine List.nodup_append.mpr ⟨once.filter _,unique,?_⟩
    intro g hg i hi same
    obtain ⟨p,inside,e⟩ := List.mem_map.mp hi
    have used : (r.lookup g).isSome := List.lookup_isSome_iff.mpr
      ⟨p,inside,beq_iff_eq.mpr (same.trans e.symm)⟩
    have free := (List.mem_filter.mp hg).2
    cases h : r.lookup g <;> simp_all only [Option.isSome_none,Option.isNone_some,Bool.false_eq_true]
  have subset : left ++ r.map Prod.fst ⊆ ops := by
    intro g mem
    rcases List.mem_append.mp mem with rem | used
    · exact (List.mem_filter.mp rem).1
    obtain ⟨p,h,rfl⟩ := List.mem_map.mp used
    exact inside p h
  simpa only [List.length_append,List.length_map] using nodup.length_le_of_subset subset
/-- Supply distinct positions from fixed computed gates. One rewiring
    replays every trace on E and removes one gate per supplied position. -/
theorem residual_of_matches (E : Run → Prop) (x : Run → C.Trace) (v : Run → Pos → Bool)
    (valid : ∀ w, E w → ∀ g, C.correctAt eval (x w) g) (positions : List Pos)
    (matched : Matches E x v (· ∈ C.computedGates) (· ∈ positions))
    (distinct : DistinctOn E v positions) :
    ∃ r : List (C.Gate × Pos), r.map Prod.snd = positions ∧
      (C.computedGates.filter fun g => (r.lookup g).isNone).length +
        positions.length ≤ C.computedGates.length ∧
      ∀ w, E w → run C eval r (inputs C (x w)) (v w) = x w := by
  obtain ⟨r,used,unique,inside,ok⟩ := of_matches C eval E x v valid C.computedGates
    positions matched distinct
  refine ⟨r,used,?_,ok⟩
  rw [← used,List.length_map]
  exact charge C _ ((List.nodup_finRange _).filter _) r unique inside

end Verity.Replay
