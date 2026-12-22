import verity.runtime.Dataflow
import security.Proofs.Dataflow

set_option autoImplicit false
namespace Rounds.Action
variable {I : Inputs} {n : Nat} {m : Type → Type} [Monad m]

/-- Assigning global addresses leaves dispatch unchanged, including
    whether an absent dependency suppresses the private request. -/
theorem run_wire (a : Action I n) (provide : Provider I m)
    (args : Fin n → Nat) (read : Nat → Option Message) :
    (a.wire args).run provide read =
      (a.wire Fin.val).run provide (fun j => if h : j < n then read (args ⟨j,h⟩) else none) := by
  let f := fun j => if h : j < n then args ⟨j,h⟩ else 0
  have eq : (a.wire Fin.val).reindex f = a.wire args := by
    have ports : f ∘ Fin.val = args := by funext i; simp [f]
    simp [wire,Round.reindex,List.map_ofFn,ports]
  rw [← eq]
  apply Round.run_reindex
  intro j hj
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hj
  simp [f]

end Rounds.Action

namespace Verity.Dataflow
universe u
variable {Op : Nat → Type u} {I J K O S X Y V : Type}

private theorem operations_plug (p : Dataflow Op I J) (q : Dataflow Op (I ⊕ J) O) :
    (p.plug q).operations = p.operations ++ q.operations := by
  induction p <;> simp_all [plug,operations,operations_rewire]

private theorem operations_unrollLoop {n : Nat} (body : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) :
    (unrollLoop body).operations = (List.finRange n).flatMap (fun i => (body i).operations) := by
  induction n with
  | zero => simp [unrollLoop,operations]
  | succ n ih => simp [unrollLoop, operations_plug, operations_rewire, operations,
      List.finRange_succ, ih, List.flatMap_map]

private theorem operations_unroll (p : Dataflow Op X Y) :
    p.unrollLoops.operations = p.operations := by
  induction p <;> simp_all [unrollLoops,operations,operations_plug,operations_rewire,operations_unrollLoop]

variable {m : Type → Type} [Monad m] [LawfulMonad m]
    (perform : ∀ {n}, Op n → (Fin n → V) → m V)
    (choose : ∀ {k : Nat}, (Unit → List (Σ n, Op n)) →
      V → (Unit → m (Fin k → V)) → (Unit → m (Fin k → V)) → m (Fin k → V))

private theorem precomp (f : J → V) (g : I → J) (h : K → J) :
    f ∘ Sum.elim g h = Sum.elim (fun i => f (g i)) (fun k => f (h k)) := by
  funext a; cases a <;> rfl

private theorem foldM_unrollLoop {n : Nat} (p : Fin n → Dataflow Op (S ⊕ X) (S ⊕ Y)) (x : Batch S n X → V) :
    (unrollLoop p).foldM perform choose x = iterateM (fun i => (p i).foldM perform choose) x := by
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

theorem foldM_unrollLoops (p : Dataflow Op X Y) (x : X → V) :
    p.unrollLoops.foldM perform choose x = p.foldM perform choose x := by
  induction p <;> simp_all only [unrollLoops,foldM,foldM_plug,foldM_rewire,foldM_unrollLoop,
    operations_unroll]
  case loop ih _ =>
    congr 2
    funext i y
    exact ih i y

end Verity.Dataflow

namespace Rounds
open Verity
universe u
variable {I : Inputs} {X Y : Type} {Op : Nat → Type u}
  (p : Dataflow Op X Y) (action : ∀ {k}, Op k → Action I k)
  {next : Nat} (inputs : X → Fin next) {g : Protocol I} {outs : Y → Nat}

/-- All dependencies and results are in scope, including aliases to inputs. -/
private theorem scheduleFlat_valid (ok : scheduleFlat p (fun op => (action op).wire) next inputs = some (g,outs)) :
    g.valid next ∧ ∀ i, outs i < next + g.length := by
  induction p generalizing next g with
  | ret refs =>
    simp [scheduleFlat] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨rfl,fun i => (inputs (refs i)).isLt⟩
  | loop | cond => simp [scheduleFlat] at ok
  | apply op args rest ih =>
    simp only [scheduleFlat,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨gs,ys⟩,h,e⟩ := ok
    simp at e
    obtain ⟨rfl,rfl⟩ := e
    obtain ⟨valid,bound⟩ := ih _ h
    refine ⟨?_,by simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using bound⟩
    simp only [Protocol.valid,List.zipIdx_cons,List.all_cons,List.zipIdx_succ,List.all_map] at valid ⊢
    apply Bool.and_eq_true_iff.mpr
    constructor
    · apply List.all_eq_true.mpr
      intro j hj
      obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hj
      exact decide_eq_true (inputs (args i)).isLt
    · simpa [Function.comp_def,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using valid

variable {m : Type → Type} [Monad m] [LawfulMonad m]
    (provide : Provider I m) (deliver : List Party → Option Bool → m Unit)

/-- Starting after any prefix of the indicated length, the ordinary
    runtime loop returns the same outputs with the same effects. -/
private theorem scheduleFlat_run (ok : scheduleFlat p (fun op => (action op).wire) next inputs = some (g,outs))
    (h : History) (len : h.size = next) :
    (do let hs ← g.foldlM (Protocol.step (fun _ r xs => r.respond provide xs)) h
        pure fun i => hs[outs i]?.join) =
    runFlow p action provide deliver (fun i => h[(inputs i).val]?.join) := by
  induction p generalizing next g h with
  | ret refs =>
    simp [scheduleFlat] at ok
    obtain ⟨rfl,rfl⟩ := ok
    simp [runFlow,Dataflow.foldM,Function.comp_def]
  | loop | cond => simp [scheduleFlat] at ok
  | apply op args rest ih =>
    subst next
    simp only [scheduleFlat,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨gs,ys⟩,eq,e⟩ := ok
    simp at e
    obtain ⟨rfl,rfl⟩ := e
    simp only [List.foldlM_cons,Protocol.step,bind_assoc,pure_bind,runFlow,Dataflow.foldM]
    congr 1
    · exact (action op).run_wire provide (Fin.val ∘ inputs ∘ args) (fun i => h[i]?.join)
    · funext msg
      rw [ih _ eq (h.push msg) (by simp)]
      unfold runFlow
      congr 1
      funext j
      cases j with
      | inl i => simp [Array.getElem?_push,Nat.ne_of_lt (inputs i).isLt]
      | inr => simp

theorem schedule_valid (ok : schedule p action next inputs = some (g,outs)) :
    g.valid next ∧ ∀ i, outs i < next + g.length :=
  scheduleFlat_valid p.unrollLoops action inputs ok

theorem schedule_run (ok : schedule p action next inputs = some (g,outs))
    (h : History) (len : h.size = next) :
    (do let hs ← g.foldlM (Protocol.step (fun _ r xs => r.respond provide xs)) h
        pure fun i => hs[outs i]?.join) =
    runFlow p action provide deliver (fun i => h[(inputs i).val]?.join) := by
  rw [scheduleFlat_run p.unrollLoops action inputs provide deliver ok h len]
  simp only [runFlow, Dataflow.foldM_unrollLoops]
end Rounds
