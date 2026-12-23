import security.Properties.Reference.Schedule
import verity.runtime.Runtime
import verity.protocols.Composition
import security.Proofs.Dataflow

set_option autoImplicit false
namespace Rounds.Action
variable {I : Inputs} {n : Nat} {m : Type → Type} [Monad m]

/-- Assigning global addresses leaves dispatch unchanged, including
    whether an absent dependency suppresses the private request. -/
theorem run_wire (a : Action I n) (provide : Provider I m)
    (args : Fin n → Nat) (read : Nat → Option Message) :
    (a.wire args).run provide read =
      match (List.ofFn (read ∘ args)).mapM id with
      | none => pure none
      | some xs => a.respond provide xs := by
  unfold Round.run Round.dispatch
  simp only [wire, ← List.map_ofFn, List.mapM_map, Function.id_comp]
  cases (List.ofFn args).mapM read <;> rfl

end Rounds.Action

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

namespace Rounds
open Verity
universe u
variable {I : Inputs} {X Y : Type} {Op : Nat → Type u}
  (p : Dataflow Op WireFn X Y) (action : ∀ {k}, Op k → Action I k)
  {next : Nat} (inputs : X → Fin next) {g : Protocol I} {outs : Y → Nat}

/-- All dependencies and results are in scope, including aliases to inputs. -/
private theorem scheduleFlat_valid (ok : scheduleFlat p (fun op => (action op).wire) next inputs = some (g,outs)) :
    g.valid next ∧ ∀ i, outs i < next + g.length := by
  induction p generalizing next g with
  | ret refs =>
    simp [scheduleFlat] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨rfl,fun i => (inputs (refs i)).isLt⟩
  | loop | cond | letMany => simp [scheduleFlat] at ok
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
    simp [runFlow,interactFlow,Dataflow.foldM,Function.comp_def]
  | loop | cond | letMany => simp [scheduleFlat] at ok
  | apply op args rest ih =>
    subst next
    simp only [scheduleFlat,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨gs,ys⟩,eq,e⟩ := ok
    simp at e
    obtain ⟨rfl,rfl⟩ := e
    simp only [List.foldlM_cons,Protocol.step,bind_assoc,pure_bind,runFlow,interactFlow,Dataflow.foldM]
    congr 1
    · exact (action op).run_wire provide (Fin.val ∘ inputs ∘ args) (fun i => h[i]?.join)
    · funext msg
      rw [ih _ eq (h.push msg) (by simp)]
      unfold runFlow interactFlow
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
  simp only [runFlow, interactFlow, Dataflow.foldM_unrollLoops]
end Rounds

namespace Rounds
variable {I : Inputs} {m : Type → Type} [Monad m]

def mark (g : Protocol I) (i : Nat) : Protocol I :=
  g.zipIdx.map fun (r,j) => {r with output := 0+j == i}

private theorem zipIdx_twice (g : Protocol I) :
    g.zipIdx.zipIdx = g.zipIdx.map (fun x => (x,x.2)) := by
  apply List.ext_getElem <;> simp

theorem marked_output (g : Protocol I) (i : Nat) (lt : i < g.length) :
    (mark g i).outputs = [i] := by
  simp only [Protocol.outputs,mark,List.zipIdx_map,List.filterMap_map,
    Function.comp_def,Prod.map, Nat.zero_add]
  rw [zipIdx_twice,List.filterMap_map]
  suffices pick : ∀ (xs : Protocol I) (k : Nat),
      (xs.zipIdx k).filterMap (fun x => if x.2 == i then some x.2 else none) =
        if k ≤ i ∧ i < k + xs.length then [i] else [] by
    simpa [lt,Function.comp_def] using pick g 0
  intro xs k
  induction xs generalizing k with
  | nil => simp
  | cons a xs ih =>
    simp only [List.zipIdx_cons,List.filterMap_cons,ih,List.length_cons]
    by_cases eq : k = i
    · subst k; simp; omega
    · simp only [beq_eq_false_iff_ne.mpr eq, Bool.false_eq_true, ↓reduceIte]
      congr 1; apply propext; omega

private theorem valid_mark (g : Protocol I) (i : Nat) :
    (mark g i).valid = g.valid := by
  simp only [Protocol.valid,mark,List.zipIdx_map,List.all_map,Function.comp_def,Prod.map]
  rw [zipIdx_twice,List.all_map]
  rfl

private theorem mark_run (g : Protocol I) (i : Nat) (provide : Provider I m) :
    (mark g i).foldlM (Protocol.step (fun _ r xs => r.respond provide xs)) #[] =
      g.foldlM (Protocol.step (fun _ r xs => r.respond provide xs)) #[] := by
  let f := Protocol.step (fun _ (r : Round I) xs => r.respond provide xs)
  have same (xs : List (Round I × Nat)) (h : History) :
      (xs.map fun (r,j) => {r with output := 0+j == i}).foldlM f h =
      (xs.map Prod.fst).foldlM f h := by
    induction xs generalizing h with
    | nil => rfl
    | cons x xs ih =>
      rcases x with ⟨⟨_,_,req,_,_⟩,j⟩
      simp only [List.map_cons,List.foldlM_cons,ih]
      cases req <;> rfl
  simpa [mark] using same g.zipIdx #[]

/-- Any closed graph that lowers successfully has one result. Runtime
    execution agrees with the graph, including aborts and provider effects. -/
theorem lower_run [LawfulMonad m] [MonadExceptOf String m]
    (p : Graph I 0) {g : Protocol I} (ok : lower p = .ok g)
    (provide : Provider I m) (deliver : List Party → Option Bool → m Unit) :
    g.results provide =
      (do let out ← runFlow p (fun op => op) provide deliver Fin.elim0
          pure [out ()]) := by
  unfold lower at ok
  cases eq : schedule p (fun op => op) 0 id with
  | none => rw [eq] at ok; contradiction
  | some pair =>
    rcases pair with ⟨rs,out⟩
    rw [eq] at ok
    change (Except.ok (mark rs (out ())) : Except String _) = .ok g at ok
    cases ok
    obtain ⟨valid,lt⟩ := schedule_valid p (fun op => op) id eq
    have run := schedule_run p (fun op => op) id provide deliver eq #[] rfl
    have inputs : (fun i : Fin 0 => (#[] : History)[(id i).val]?.join) = Fin.elim0 :=
      funext fun i => Fin.elim0 i
    rw [inputs] at run
    have len : out () < rs.length := by simpa using lt ()
    unfold Protocol.results Protocol.run Protocol.interact
    rw [marked_output rs (out ()) len,valid_mark,valid,← run]
    simp only [↓reduceIte, pure_bind, mark_run, bind_assoc]
    rfl
end Rounds
