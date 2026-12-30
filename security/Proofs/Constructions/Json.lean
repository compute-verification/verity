module

public import Proofs.Flock.Claims.Complete.Json.Record

/-!
# Literal JSON objects

What every package's codec proof says of an object it writes out: its keys are distinct, and it is printable.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions

open Lean (Json)
open FlockComplete.JsonRT (Distinct good_mkObj)

/-- Keys with no repeat are distinct under the object's order. -/
theorem distinct_of {l : List (String × Json)} (h : (l.map (·.1)).Nodup) : Distinct l :=
  (List.pairwise_map.1 h).imp fun ne eq => ne (Std.LawfulEqCmp.compare_eq_iff_eq.1 eq)

/-- The keys of a literal object are distinct. -/
macro "distinct" : tactic =>
  `(tactic| (refine distinct_of ?_; simp only [List.map_cons, List.map_nil]; decide))

/-- A literal object is printable where each of its values is. -/
macro "printable" "[" ts:term,* "]" : tactic => `(tactic| (
  refine good_mkObj (by distinct) ?_
  simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
  exact ⟨$ts,*⟩))

end Verity.Constructions
