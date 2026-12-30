module

public import evidence.Reference.Schedule
public import verity.runtime.Runtime
public import verity.protocols.Composition
public import security.Proofs.Protocols.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds.Protocol.Op
variable {I : Inputs} {n : Nat} {m : Type → Type} [Monad m]

theorem wire_dependencies (a : Protocol.Op I .any n) (args : Fin n → Nat) :
    (a.wire args).dependencies = List.ofFn args := by cases a; rfl

/-- Assigning global addresses leaves dispatch unchanged, including
    whether an absent dependency suppresses the private request. -/
theorem run_wire (a : Protocol.Op I .any n) (provide : Provider I m)
    (args : Fin n → Nat) (read : Nat → Option Message) :
    (a.wire args).run provide read =
      match (List.ofFn (read ∘ args)).mapM id with
      | none => pure none
      | some xs => a.respond provide xs := by
  cases a
  unfold Round.run Round.dispatch
  simp only [wire,number, ← List.map_ofFn, List.mapM_map, Function.id_comp]
  cases (List.ofFn args).mapM read <;> rfl

end Rounds.Protocol.Op

namespace Rounds
open Verity
universe u
variable {I : Inputs} {X Y : Type} {Op : Nat → Type u}
  (p : Dataflow (Instruction Op WireFn) X Y) (action : ∀ {k}, Op k → Protocol.Op I .any k)
  {next : Nat} (inputs : X → Fin next) {g : RoundList I} {outs : Y → Nat}

/-- All dependencies and results are in scope, including aliases to inputs. -/
private theorem scheduleFlat_valid (ok : scheduleFlat p (fun op => (action op).wire) next inputs = some (g,outs)) :
    g.valid next ∧ ∀ i, outs i < next + g.length := by
  induction p generalizing next g with
  | ret refs =>
    simp [scheduleFlat] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨rfl,fun i => (inputs (refs i)).isLt⟩
  | loop | cond => simp [scheduleFlat] at ok
  | letOp instr args rest ih =>
    cases instr with
    | compute => simp [scheduleFlat] at ok
    | action op =>
      simp only [scheduleFlat,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
      obtain ⟨⟨gs,ys⟩,h,e⟩ := ok
      simp at e
      obtain ⟨rfl,rfl⟩ := e
      obtain ⟨valid,bound⟩ := ih _ h
      refine ⟨?_,by simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using bound⟩
      simp only [RoundList.valid,List.zipIdx_cons,List.all_cons,List.zipIdx_succ,List.all_map] at valid ⊢
      apply Bool.and_eq_true_iff.mpr
      constructor
      · apply List.all_eq_true.mpr
        intro j hj
        rw [Protocol.Op.wire_dependencies] at hj
        obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hj
        exact decide_eq_true (inputs (args i)).isLt
      · simpa [Function.comp_def,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using valid

variable {m : Type → Type} [Monad m] [LawfulMonad m]
    (provide : Provider I m) (deliver : List Party → Option Bool → m Unit)

/-- Starting after any prefix of the indicated length, the ordinary
    runtime loop returns the same outputs with the same effects. -/
private theorem scheduleFlat_run (ok : scheduleFlat p (fun op => (action op).wire) next inputs = some (g,outs))
    (h : History) (len : h.size = next) :
    (do let hs ← g.foldlM (RoundList.step (fun _ r xs => r.respond provide xs)) h
        pure fun i => hs[outs i]?.join) =
    runFlow (action := action) p provide deliver (fun i => h[(inputs i).val]?.join) := by
  induction p generalizing next g h with
  | ret refs =>
    simp [scheduleFlat] at ok
    obtain ⟨rfl,rfl⟩ := ok
    simp [runFlow,interactFlow,Verity.Dataflow.foldActions_ret,Function.comp_def]
  | loop | cond => simp [scheduleFlat] at ok
  | letOp instr args rest ih =>
    cases instr with
    | compute => simp [scheduleFlat] at ok
    | action op =>
      subst next
      simp only [scheduleFlat,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
      obtain ⟨⟨gs,ys⟩,eq,e⟩ := ok
      simp at e
      obtain ⟨rfl,rfl⟩ := e
      simp only [List.foldlM_cons,RoundList.step,bind_assoc,pure_bind,runFlow,interactFlow,Verity.Dataflow.foldActions_action]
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
    (do let hs ← g.foldlM (RoundList.step (fun _ r xs => r.respond provide xs)) h
        pure fun i => hs[outs i]?.join) =
    runFlow (action := action) p provide deliver (fun i => h[(inputs i).val]?.join) := by
  rw [scheduleFlat_run p.unrollLoops action inputs provide deliver ok h len]
  simp only [runFlow, interactFlow, Dataflow.foldActions_unrollLoops]
end Rounds

namespace Rounds
variable {I : Inputs} {m : Type → Type} [Monad m]

def mark (g : RoundList I) (i : Nat) : RoundList I :=
  g.zipIdx.map fun (r,j) => {r with output := 0+j == i}

private theorem zipIdx_twice (g : RoundList I) :
    g.zipIdx.zipIdx = g.zipIdx.map (fun x => (x,x.2)) := by
  apply List.ext_getElem <;> simp

theorem marked_output (g : RoundList I) (i : Nat) (lt : i < g.length) :
    (mark g i).outputs = [i] := by
  simp only [RoundList.outputs,mark,List.zipIdx_map,List.filterMap_map,
    Function.comp_def,Prod.map, Nat.zero_add]
  rw [zipIdx_twice,List.filterMap_map]
  suffices pick : ∀ (xs : RoundList I) (k : Nat),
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

private theorem valid_mark (g : RoundList I) (i : Nat) :
    (mark g i).valid = g.valid := by
  simp only [RoundList.valid,mark,List.zipIdx_map,List.all_map,Function.comp_def,Prod.map]
  rw [zipIdx_twice,List.all_map]
  rfl

private theorem mark_run (g : RoundList I) (i : Nat) (provide : Provider I m) :
    (mark g i).foldlM (RoundList.step (fun _ r xs => r.respond provide xs)) #[] =
      g.foldlM (RoundList.step (fun _ r xs => r.respond provide xs)) #[] := by
  let f := RoundList.step (fun _ (r : Round I) xs => r.respond provide xs)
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
    (p : Protocol I (Fin 0) Unit) {g : RoundList I} (ok : lower p = .ok g)
    (provide : Provider I m) (deliver : List Party → Option Bool → m Unit) :
    g.results provide =
      (do let out ← runFlow p provide deliver Fin.elim0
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
    unfold RoundList.results RoundList.run RoundList.interact
    rw [marked_output rs (out ()) len,valid_mark,valid,← run]
    simp only [↓reduceIte, pure_bind, mark_run, bind_assoc]
    rfl
end Rounds
