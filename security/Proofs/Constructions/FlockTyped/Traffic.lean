module
public import Proofs.Constructions.FlockTyped.FixedPlan
public import Proofs.Constructions.FlockTyped.BitPrefix

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds

/-- Predict the traffic of a fixed request from reply lengths alone.
Use zero for each hidden bit. The receiver stops partway through the
first oversized reply. A data-dependent request needs a separate proof
that following its empty-input continuations gives the right traffic. -/
def traffic (k : Nat) : Endpoint Party Message Bool → List Nat → List (Party × Bool)
  | .done _, _ => []
  | .send _ bs q, ns => bs.map (Prod.mk verifier) ++ traffic k q ns
  | .recv _ _, [] => []
  | .recv _ q, n :: ns =>
    if k < n then List.replicate k (prover,false)
    else List.replicate n (prover,false) ++ traffic k (q []) ns

theorem traffic_senders (k : Nat) (p : Endpoint Party Message Bool) (ns : List Nat) :
    ∀ x ∈ traffic k p ns, x.1 = prover ∨ x.1 = verifier := by
  induction p generalizing ns with
  | done => simp [traffic]
  | send l bs q ih =>
    simp only [traffic,List.mem_append,List.mem_map]
    rintro x (⟨_,_,rfl⟩ | h)
    · exact .inr rfl
    · exact ih ns _ h
  | recv l q ih =>
    cases ns with
    | nil => simp [traffic]
    | cons n ns =>
      rw [traffic]
      split
      · intro x hx
        exact .inl (congrArg Prod.fst (List.mem_replicate.mp hx).2)
      · intro x hx
        rcases List.mem_append.mp hx with h | h
        · exact .inl (congrArg Prod.fst (List.mem_replicate.mp h).2)
        · exact ih [] ns _ h

theorem traffic_fragment (k : Nat) (p : Endpoint Party Message Bool) (ns : List Nat) :
    traffic k (fragment p) ns = traffic k p ns := by
  induction p generalizing ns with
  | done => rfl
  | recv l q ih => cases ns <;> simp [fragment,traffic,ih]
  | send l bs q ih =>
    rw [fragment,traffic]
    induction bs <;> simp [traffic, *]

namespace Phase
/-- This is the only use of the reference turns. -/
theorem traffic_request (k : Nat) (ts : List Move) (ms ds : List Message) :
    (frameLog k (Network.grouped ts ms ds)).map publicBit =
      (traffic k (request ts ds) (ms.map List.length)).map publicBit := by
  induction ts generalizing ms ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      cases ms with
      | nil => rfl
      | cons m ms =>
        unfold Network.grouped
        simp only [weave,List.zipWith_cons_cons,frameLog,request,List.map_cons,traffic,true_and]
        split
        · simp [Function.comp_def,publicBit,List.map_const']; omega
        · rw [List.map_append,List.map_append]
          exact congrArg₂ List.append (by simp [Function.comp_def,publicBit,List.map_const']) (ih ms ds)
    | draw w =>
      cases ds with
      | nil => rfl
      | cons d ds =>
        unfold Network.grouped
        simp only [weave,List.zipWith_cons_cons,frameLog,request,traffic,verifier_ne_prover,false_and,
          ite_false,List.map_append]
        exact congrArg₂ List.append rfl (ih ms ds)

end Phase
end Constructions.FlockTyped
