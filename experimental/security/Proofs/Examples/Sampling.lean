import security.Proofs.Examples.Outcome

namespace Verity.Example
open Salted

variable {k r : Nat} (commit : Commit r k)

/-- Only the commitments sent before the first sample and the initial
    registration are assumed to fix bits. τ at the four masks is unused. -/
def fixed (d : Declaration k) (τ : Bits 19) : Prop :=
  τ salt = d.salt ∧ Opening.fixes commit d.left (τ 0) ∧
    ∀ i : Fin 13, Opening.fixes commit (word d.sent i) (τ (early i))

/-- With direct disclosure the first bit of each word fixes its value.
    Only the salt and the initial input need separate checks. -/
theorem fixed_disclosure (left : Bits (r+1)) (s : Bool) (w : Witness r)
    (hs : (w s salt).value = s) (hl : left 0 = (w s 0).value) :
    fixed Opening.encode ⟨left,s,(declare Opening.encode s w).get⟩ (Opening.value ∘ w s) := by
  refine ⟨hs,(Opening.fixes_encode ..).mpr hl,fun i => ?_⟩
  rw [Opening.fixes_encode,declare,word_pack]
  exact congrArg Opening.value (Opening.roundtrip _)

/-- Every transparent declaration fixes its early bits, including one
    supplied by an arbitrary sender. Unseen mask gates are free. -/
theorem readable (d : Declaration (r+1)) : ∃ τ, fixed Opening.encode d τ := by
  have unique : ∀ i, early i ≠ 0 ∧ early i ≠ salt ∧
      ∀ j, early i = early j → i = j := by decide
  let bits := fun i (_ : Fin 1) => word d.sent i 0
  obtain ⟨τ,agree⟩ := (Opening.trace_iff (arity := fun _ : Fin 13 => 1)
    (fun i _ => early i) bits).mpr fun i _ j _ eq => congrFun (congrArg bits ((unique i).2.2 j eq)) 0
  refine ⟨fun g => if g = 0 then d.left 0 else if g = salt then d.salt else τ g,
    rfl,(Opening.fixes_encode ..).mpr rfl,fun i => ?_⟩
  have equal : τ (early i) = word d.sent i 0 := congrFun (agree i) 0
  simp only [ite_eq_right (unique i).1,ite_eq_right (unique i).2.1,equal]
  exact (Opening.fixes_encode ..).mpr rfl

/-- M contains the products inconsistent on the early bits. It is
    independent of which masks are subsequently supplied. -/
def M (τ : Bits 19) (j : Fin 4) : Prop :=
  ¬ (τ noisy = xor (τ 0) (τ salt) ∧
     τ (witness j) = (τ noisy && τ (right j)) ∧
     τ (resultGate j) = (τ 0 && τ (right j)))

/-- For every possible pair of later messages, a successful opening
    forces the correction bit and excludes this index from M. -/
theorem forced (d : Declaration k) (τ : Bits 19) (pinned : fixed commit d τ)
    (a b : Bits 1) (m : Bits (2*k)) (v : Fin 6 → Opening r)
    (ok : selected commit d a m b v) :
    let j := index (a 0) (b 0)
    (v 4).value = (τ salt && τ (right j)) ∧ ¬ M τ j := by
  obtain ⟨s,hs,ok⟩ := ok
  obtain ⟨opens,eq⟩ := checked commit s v ok
  have prod := eq.product
  obtain ⟨n,p,maskEq,_⟩ := eq
  obtain ⟨σ,l,roots⟩ := pinned
  cases Option.some.inj hs
  let j := index (a 0) (b 0)
  have left := l (v 0) (opens 0)
  have mid : (v 2).value = τ noisy := roots 4 (v 2) (opens 2)
  have rightEq := roots (rightSlot j) (v 1) (opens 1)
  have mul := roots (witnessSlot j) (v 3) (opens 3)
  have out := roots (resultSlot j) (v 5) (opens 5)
  simp only [early_rightSlot, early_witnessSlot, early_resultSlot] at rightEq mul out
  change (v 4).value = (τ salt && τ (right j)) ∧ ¬ M τ j
  refine ⟨?_,fun bad => bad ⟨?_,?_,?_⟩⟩
  · rw [σ,← rightEq]; exact maskEq
  · rw [← mid,← left,σ]; exact n
  · rw [← mul,← mid,← rightEq]; exact p
  · rw [← out,← left,← rightEq]; exact prod

/-- Fill in just the selected correction mask. This is a local completion,
    not a claim that the mask was fixed before sampling. -/
def complete (τ : Bits 19) (j : Fin 4) : Bits 19 := fun g =>
  if g = mask j then τ salt && τ (right j) else τ g

theorem complete_left (τ : Bits 19) (j : Fin 4) : complete τ j 0 = τ 0 :=
  ite_eq_right (by revert j; decide)

theorem complete_salt (τ : Bits 19) (j : Fin 4) : complete τ j salt = τ salt :=
  ite_eq_right (by revert j; decide)

theorem complete_early (τ : Bits 19) (j : Fin 4) (i : Fin 13) :
    complete τ j (early i) = τ (early i) :=
  ite_eq_right (by revert j i; decide)

theorem complete_result (τ : Bits 19) (j i : Fin 4) :
    complete τ j (resultGate i) = τ (resultGate i) := by
  simpa using complete_early τ j (resultSlot i)

theorem complete_correct (τ : Bits 19) (j : Fin 4) :
    correct (complete τ j) j ↔ ¬ M τ j := by
  have rightEq := complete_early τ j (rightSlot j)
  have mulEq := complete_early τ j (witnessSlot j)
  simp only [early_rightSlot,early_witnessSlot] at rightEq mulEq
  have mid : complete τ j noisy = τ noisy := complete_early τ j 4
  have maskEq : complete τ j (mask j) = (τ salt && τ (right j)) := ite_eq_left rfl
  simp only [correct_iff,equations,complete_left,complete_result,mid,complete_salt,rightEq,mulEq,maskEq,
    true_and,eq_self,M,Decidable.not_not]
  refine and_congr_right fun n => and_congr_right fun p => ?_
  rw [p,n]
  cases τ 0 <;> cases τ salt <;> cases τ (right j) <;> rfl

theorem complete_openings (d : Declaration k) (τ : Bits 19) (pinned : fixed commit d τ)
    (a b : Bits 1) (m : Bits (2*k)) (v : Fin 6 → Opening r)
    (ok : selected commit d a m b v) :
    let j := index (a 0) (b 0)
    ∀ i, complete τ j (wanted j i) = (v i).value := by
  have late := (forced commit d τ pinned a b m v ok).1
  obtain ⟨s,hs,h⟩ := ok
  have opens := (checked commit s v h).1
  cases Option.some.inj hs
  intro j i
  have atSlot (t : Fin 13) (u : Opening r) (eq : (commit u).get = word d.sent t) :=
    (complete_early τ j t).trans (pinned.2.2 t u eq).symm
  match i with
  | ⟨0,_⟩ => exact (complete_left τ j).trans (pinned.2.1 _ (opens 0)).symm
  | ⟨1,_⟩ => exact atSlot (rightSlot j) _ (opens 1)
  | ⟨2,_⟩ => exact atSlot 4 _ (opens 2)
  | ⟨3,_⟩ => exact atSlot (witnessSlot j) _ (opens 3)
  | ⟨4,_⟩ => exact (ite_eq_left rfl).trans late.symm
  | ⟨5,_⟩ => exact atSlot (resultSlot j) _ (opens 5)

end Verity.Example
