import verity.runtime.Dataflow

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

namespace Rounds
open Verity
universe u
variable {I : Inputs} {X Y : Type} {Op : Nat → Type u}
  (p : Dataflow Op X Y) (action : ∀ {k}, Op k → Action I k)
  {next : Nat} (inputs : X → Fin next) {g : Protocol I} {outs : Y → Nat}

/-- All dependencies and results are in scope, including aliases to inputs. -/
theorem schedule_valid (ok : schedule p action next inputs = some (g,outs)) :
    g.valid next ∧ ∀ i, outs i < next + g.length := by
  induction p generalizing next g with
  | ret refs =>
    simp [schedule] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨rfl,fun i => (inputs (refs i)).isLt⟩
  | cond => simp [schedule] at ok
  | apply op args rest ih =>
    simp only [schedule,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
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
theorem schedule_run (ok : schedule p action next inputs = some (g,outs))
    (h : History) (len : h.size = next) :
    (do let hs ← g.foldlM (Protocol.step (fun _ r xs => r.respond provide xs)) h
        pure fun i => hs[outs i]?.join) =
    runFlow p action provide deliver (fun i => h[(inputs i).val]?.join) := by
  induction p generalizing next g h with
  | ret refs =>
    simp [schedule] at ok
    obtain ⟨rfl,rfl⟩ := ok
    simp [runFlow,Dataflow.foldM,Function.comp_def]
  | cond => simp [schedule] at ok
  | apply op args rest ih =>
    subst next
    simp only [schedule,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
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
end Rounds
