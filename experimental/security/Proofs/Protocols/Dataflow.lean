import verity.runtime.Runtime
import security.Proofs.Dataflow

set_option autoImplicit false
namespace Verity.Dataflow
universe u
variable {Op : Nat → Type u} {W : Nat → Type → Type} {I J K O S X Y V : Type}

private theorem operations_plug (p : Dataflow Op W I J) (q : Dataflow Op W (I ⊕ J) O) :
    (p.plug q).operations = p.operations ++ q.operations := by
  induction p <;> simp_all [plug,operations,operations_rewire]

private theorem operations_unrollLoop {n : Nat} (body : Fin n → Dataflow Op W (S ⊕ X) (S ⊕ Y)) :
    (unrollLoop body).operations = (List.finRange n).flatMap (fun i => (body i).operations) := by
  induction n with
  | zero => simp [unrollLoop,operations]
  | succ n ih => simp [unrollLoop, operations_plug, operations_rewire, operations,
      List.finRange_succ, ih, List.flatMap_map]

private theorem operations_unroll (p : Dataflow Op W X Y) :
    p.unrollLoops.operations = p.operations := by
  induction p <;> simp_all [unrollLoops,operations,operations_plug,operations_rewire,operations_unrollLoop]

variable {m : Type → Type} [Monad m] [LawfulMonad m]
    (perform : ∀ {n}, Op n → (Fin n → V) → m V)
    (compute : ∀ {n k}, W n k → (Fin n → V) → m (Thunk (k → V)))
    (choose : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) →
      V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

private theorem precomp (f : J → V) (g : I → J) (h : K → J) :
    f ∘ Sum.elim g h = Sum.elim (fun i => f (g i)) (fun k => f (h k)) := by
  funext a; cases a <;> rfl

private theorem foldM_unrollLoop {n : Nat} (p : Fin n → Dataflow Op W (S ⊕ X) (S ⊕ Y)) (x : Batch S n X → V) :
    (unrollLoop p).foldM perform compute choose x = iterateM (fun i => (p i).foldM perform compute choose) x := by
  induction n with
  | zero =>
    simp only [unrollLoop,foldM,iterateM]
    congr 1
    funext i
    cases i with
    | inl => rfl
    | inr z => exact Fin.elim0 z.1
  | succ n ih =>
    simp only [unrollLoop,iterateM,foldM_plug,foldM_rewire,foldM,ih]
    have head : (x ∘ Sum.map id (fun a : X => ((0 : Fin (n+1)),a))) =
        Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)) := by
      funext j; cases j <;> rfl
    rw [head]
    simp only [precomp,Sum.elim_inl,Sum.elim_inr]
    congr 1
    funext first
    congr 1
    funext tail
    congr 1
    funext i
    cases i with
    | inl s => rfl
    | inr z => obtain ⟨i,y⟩ := z; cases i using Fin.cases <;> rfl

theorem foldM_unrollLoops (p : Dataflow Op W X Y) (x : X → V) :
    p.unrollLoops.foldM perform compute choose x = p.foldM perform compute choose x := by
  induction p <;> simp_all only [unrollLoops,foldM,foldM_plug,foldM_rewire,foldM_unrollLoop,
    operations_unroll]
  case loop ih _ =>
    congr 2
    funext i y
    exact ih i y

end Verity.Dataflow

namespace Rounds
open Verity
variable {I : Inputs} {X Y Z : Type} {m : Type → Type} [Monad m]
    (p : Party) (supply : LocalProvider I p m) (port : Channel m)

/-- A remote action cannot consult this party's private inputs or channel. -/
theorem Action.runAt_other {n : Nat} (a : Action I n) (h : a.party ≠ p) :
    a.runAt p supply port = pure () := by simp [Action.runAt, h]

/-- Changing addresses is exclusively the router's job. Given the same
    deliveries the party program is identical. -/
theorem runParty_rewire (g : Dataflow (Action I) WireFn X Y) (f : X → Z) :
    runParty (g.rewire f) p supply port = runParty g p supply port := by
  simp only [runParty, Dataflow.foldM_rewire, Function.comp_def]

variable [LawfulMonad m]

theorem Action.runAt_skip {n : Nat} (a : Action I n) (h : port.receive n = pure none) :
    a.runAt p supply port = pure () := by
  unfold Action.runAt
  split <;> simp [h]

/-- Composition at the graph level is ordinary sequencing at each endpoint. -/
theorem runParty_pipe (g : Dataflow (Action I) WireFn X Y) (k : Dataflow (Action I) WireFn Y Z) :
    runParty (g.pipe k) p supply port = (do runParty g p supply port; runParty k p supply port) := by
  simp only [runParty, Dataflow.foldM_pipe, bind_assoc, pure_bind]

theorem runParty_plug (g : Dataflow (Action I) WireFn X Y) (k : Dataflow (Action I) WireFn (X ⊕ Y) Z) :
    runParty (g.plug k) p supply port = (do runParty g p supply port; runParty k p supply port) := by
  simp only [runParty, Dataflow.foldM_plug, bind_assoc, pure_bind]

/-- Expanding a loop leaves every party's requests and channel effects unchanged. -/
theorem runParty_unroll (g : Dataflow (Action I) WireFn X Y) :
    runParty g.unrollLoops p supply port = runParty g p supply port := by
  simp only [runParty, Dataflow.foldM_unrollLoops]

end Rounds
