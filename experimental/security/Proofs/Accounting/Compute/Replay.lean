module

public import verity.circuits.Evaluation
public import security.Proofs.Complexity
public import security.Proofs.Protocols.PoUW
meta import verity.circuits.Evaluation
meta import security.Proofs.Complexity
meta import security.Proofs.Protocols.PoUW

@[expose] public section

/- One circuit covering the periods being priced. Positions can refer to
   different periods. Replacing a gate requires one fixed source over
   the whole set of runs, including all variation of the public salts. -/
namespace Verity.PoUW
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

def replay (r : List (C.Gate × Pos)) (x : C.Trace) (v : Pos → Bool) : C.Trace :=
  evaluate (substitute C r) eval (supplied C r x v)

/-- No computed value is available in the original input. -/
def inputs (x : C.Trace) : C.Trace := fun g => if C.computed g then false else x g

theorem replay_eq (r : List (C.Gate × Pos)) (x : C.Trace) (v : Pos → Bool)
    (honest : ∀ g, C.correctAt eval x g)
    (agrees : ∀ p ∈ r, x p.1 = v p.2) :
    replay C eval r (inputs C x) v = x := by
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
theorem joint (E : Run → Prop) (x : Run → C.Trace) (v : Run → Pos → Bool)
    (honest : ∀ w, E w → ∀ g, C.correctAt eval (x w) g)
    (ops : List C.Gate) (positions : List Pos)
    (supply : Matches E x v (· ∈ ops) (· ∈ positions))
    (distinct : DistinctOn E v positions) :
    ∃ r : List (C.Gate × Pos), r.map Prod.snd = positions ∧
      (r.map Prod.fst).Nodup ∧ (∀ p ∈ r, p.1 ∈ ops) ∧
      ∀ w, E w → replay C eval r (inputs C (x w)) (v w) = x w := by
  obtain ⟨r,eq,unique,ok⟩ := supply.assign distinct
  refine ⟨r,eq,unique,fun p h => (ok p h).1,fun w h => replay_eq C eval r (x w) (v w) (honest w h)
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
end Verity.PoUW

namespace Verity.PoUW
variable {Op : Nat → Type} {Run Pos Block : Type}

/-- A conditional bound for one family of runs. A position can stand for
    one recoverable bit in any period. The caller must justify the block
    dependencies, source coverage and separation across the entire family. -/
theorem residual (C : CircuitDescription Op) (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)
    (E : Run → Prop) (x : Run → C.Trace) (v : Run → Pos → Bool)
    (valid : ∀ w, E w → ∀ g, C.correctAt eval (x w) g)
    (positions : List Pos) (needs : Pos → List Block) (excluded : Block → Bool)
    (good : Run → Block → Prop)
    (clear : ∀ b, excluded b = false → ∀ w, E w → good w b)
    (work : Matches E x v (· ∈ C.computedGates) (eligible E positions needs good))
    (distinct : DistinctOn E v (credited positions needs excluded)) :
    ∃ r : List (C.Gate × Pos),
      r.map Prod.snd = credited positions needs excluded ∧
      (C.computedGates.filter fun g => (r.lookup g).isNone).length +
        (credited positions needs excluded).length ≤ C.computedGates.length ∧
      ∀ w, E w → replay C eval r (inputs C (x w)) (v w) = x w := by
  obtain ⟨r,used,unique,inside,ok⟩ := joint C eval E x v valid C.computedGates
    (credited positions needs excluded) (work.after_exclusions excluded clear) distinct
  refine ⟨r,used,?_,ok⟩
  rw [← used,List.length_map]
  exact charge C _ ((List.nodup_finRange _).filter _) r unique inside

-- Two excluded prerequisites of the same bit cost one candidate.
#guard credited [0,1,2] (fun p => if p == 0 then [0,1] else [2]) (· < 2) == [1,2]
end Verity.PoUW
