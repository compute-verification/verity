module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Algebra.Order.Floor.Semiring
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Algebra.Order.Archimedean.Real.Basic
public import security.Definitions.Finite
public import Definitions.Core.Uniform

/-!
# A probability over a finite uniform space as a count over trials

`Verity.Security.Sampled.two_stage_sound` (`experimental/security/Proofs/Protocols/SPOT/Sound.lean`) reads a base
argument's bound as a count over one list of trials (`counted`). A bound proved as a uniform average over a finite
type `Ω`, read through a map `e` into the trials' type, is that count over the list that enumerates `Ω` once.

* `trials e`: the enumeration, `e ω` once for each `ω`.
* `hits_trials`: the count of an event over it is the sum of the event's indicator over `Ω`.
* `hits_eq_card`: the count over any list that holds each value of an injective `e` once is one over `Ω`.
* `hits_le_of_pr`: a probability (`Claims.Pr`) of at most `ε` gives a count of at most `⌊ε · |Ω|⌋`.
-/

@[expose] public section

namespace Verity

open Classical

variable {Ω C : Type} [Fintype Ω]

/-- **A finite uniform space as trials**: each point once, read through `e`. -/
noncomputable def trials (e : Ω → C) : List C := (Finset.univ : Finset Ω).toList.map e

theorem trials_length (e : Ω → C) : (trials e).length = Fintype.card Ω := by
  simp [trials]

/-- The count of an event over the trials is the sum of its indicator over the space. -/
theorem hits_trials (e : Ω → C) (event : C → Prop) :
    (hits (trials e) event : ℝ) = ∑ ω, if event (e ω) then (1 : ℝ) else 0 := by
  have count : hits (trials e) event = (Finset.univ.filter fun ω => event (e ω)).card := by
    unfold hits trials
    rw [List.countP_map]
    show List.countP (fun ω => decide (event (e ω))) _ = _
    rw [← Multiset.coe_countP, Finset.coe_toList, Multiset.countP_eq_card_filter]
    rfl
  rw [count, Finset.natCast_card_filter]

/-- A count over a list that holds each value of an injective `e` once, and nothing else, is one over `e`'s space. -/
theorem hits_eq_card {e : Ω → C} {l : List C} (inj : Function.Injective e) (mem : ∀ ω, e ω ∈ l)
    (len : l.length ≤ Fintype.card Ω) (P : C → Prop) :
    hits l P = (Finset.univ.filter fun ω => P (e ω)).card := by
  have perm : (trials e).Perm l :=
    (List.subperm_of_subset ((Finset.nodup_toList _).map inj) fun v m => by
      obtain ⟨ω, -, rfl⟩ := List.mem_map.1 m
      exact mem ω).perm_of_length_le (len.trans_eq (trials_length e).symm)
  have h := hits_trials e P
  rw [← Finset.natCast_card_filter] at h
  rw [← Nat.cast_injective h]
  exact (perm.countP_eq _).symm

/-- **A probability of at most `ε` is a count of at most `⌊ε · |Ω|⌋` over the trials.** -/
theorem hits_le_of_pr (e : Ω → C) (event : C → Prop) {ε : ℝ} (bound : Claims.Pr (fun ω => event (e ω)) ≤ ε) :
    hits (trials e) event ≤ ⌊ε * Fintype.card Ω⌋₊ := by
  refine Nat.le_floor ?_
  rw [hits_trials, ← Finset.natCast_card_filter]
  rcases Nat.eq_zero_or_pos (Fintype.card Ω) with empty | positive
  · have : IsEmpty Ω := Fintype.card_eq_zero_iff.mp empty
    simp
  · exact (div_le_iff₀ (by exact_mod_cast positive)).mp bound

end Verity
