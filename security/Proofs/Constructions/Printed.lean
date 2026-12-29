module

import all Init.Data.Ord.String
import all Lean.Data.Json.Basic
public import Proofs.Flock.Soundness.Discharge.Hidden.CanonOk
public import Proofs.Properties.Challenger.CanonRead

/-!
# Printed JSON values

`Printed`: a value `Flock.canon` prints, whose objects hold their keys in order. `printed_obj`: `Json.mkObj` of printed
values is one, in whatever order its keys are listed.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions

open Lean (Json)
open Spot (sortedKeys)
open Properties.Challenger.CanonRead (increasing_iff sortedKeys_obj sortedKeys_arr)
open FlockSoundness.Discharge.Hidden (canon_mkObj canon_str canon_arr mem_insertMany)

/-- A value with its keys in order, which `Flock.canon` prints. -/
def Printed (j : Json) : Prop := sortedKeys j = true ∧ (Flock.canon j).isOk = true

theorem Printed.text {j : Json} (h : Printed j) : ∃ s, Flock.canon j = .ok s := by
  cases e : Flock.canon j with
  | ok s => exact ⟨s, rfl⟩
  | error => have := h.2; rw [e] at this; cases this

theorem printed_null : Printed .null := ⟨by unfold sortedKeys; rfl, by rw [Flock.canon]; rfl⟩
theorem printed_str (s : String) : Printed (.str s) := ⟨by unfold sortedKeys; rfl, canon_str s⟩
theorem printed_int (n : Int) : Printed (.num ⟨n, 0⟩) := ⟨by unfold sortedKeys; rfl, by rw [Flock.canon]; rfl⟩
theorem printed_nat (n : Nat) : Printed (Lean.toJson n) := printed_int n

theorem printed_arr {α : Type} {f : α → Json} (h : ∀ a, Printed (f a)) (l : List α) : Printed (.arr (l.map f).toArray) := by
  have all : ∀ x ∈ (l.map f).toArray, Printed x := fun x hx => by
    obtain ⟨a, -, rfl⟩ := List.mem_map.1 (List.mem_toArray.1 hx)
    exact h a
  exact ⟨sortedKeys_arr.2 fun x hx => (all x hx).1, canon_arr fun x hx => (all x hx).2⟩

theorem printed_obj {l : List (String × Json)} (h : ∀ v ∈ l.map (·.2), Printed v) : Printed (Json.mkObj l) := by
  have wf : (Std.TreeMap.Raw.ofList l compare).WF := .ofList
  refine ⟨?_, canon_mkObj fun v hv => (h v hv).2⟩
  rw [Json.mkObj, sortedKeys_obj, increasing_iff, Std.TreeMap.Raw.toList_toArray]
  refine ⟨?_, fun p hp => ?_⟩
  · rw [List.pairwise_map]
    exact (Std.TreeMap.Raw.ordered_keys_toList wf).imp fun hab => compareOfLessAndEq_eq_lt.1 hab
  · rw [Std.TreeMap.Raw.ofList_eq_insertMany_empty] at hp
    rcases mem_insertMany .emptyc hp with hp | hp
    · have none : (∅ : Std.TreeMap.Raw String Json compare).toArray = #[] :=
        Array.isEmpty_iff.1 (by rw [Std.TreeMap.Raw.isEmpty_toArray]; exact Std.TreeMap.Raw.isEmpty_emptyc)
      exact absurd (none ▸ hp) (Array.not_mem_empty _)
    · exact (h _ hp).1

/-- A literal object is printed where each of its values is. -/
macro "printed" "[" ts:term,* "]" : tactic => `(tactic| (
  refine printed_obj ?_
  simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  exact ⟨$ts,*⟩))

end Verity.Constructions
