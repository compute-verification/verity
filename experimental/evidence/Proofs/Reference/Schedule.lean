module

public import evidence.Reference.Schedule
public import evidence.Proofs.Reference.Interact
public import verity.runtime.Runtime
public import verity.protocols.Composition
public import security.Proofs.Protocols.Dataflow

@[expose] public section

set_option autoImplicit false
namespace Rounds.Local
variable {I : Inputs} {n : Nat} {m : Type → Type} [Monad m]

theorem wire_dependencies (a : Local I n) (args : Fin n → Nat) :
    (a.wire args).dependencies = List.ofFn args := by cases a; rfl

/-- Assigning global addresses leaves dispatch unchanged, including
    whether an absent dependency suppresses the private request. -/
theorem run_wire (a : Local I n) (provide : Provider I m)
    (args : Fin n → Nat) (read : Nat → Option Message) :
    (a.wire args).run provide read =
      match (List.ofFn (read ∘ args)).mapM id with
      | none => pure none
      | some xs => a.respond provide xs := by
  cases a
  unfold Round.run Round.dispatch
  simp only [wire,number, ← List.map_ofFn, List.mapM_map, Function.id_comp]
  cases (List.ofFn args).mapM read <;> rfl

end Rounds.Local

namespace Rounds
open Verity
open Dataflow.Program
universe u
variable {I : Inputs} {X Y : Type} {Op : Nat → Type u}
  (p : Dataflow.Program (Instruction Op WireFn) Empty X Y) (action : ∀ {k}, Op k → Local I k)
  {next : Nat} {g : RoundList I} {outs : Y → Nat}

/-- The scheduled child runs first. The rest sees the original inputs and
    the exact references returned by that child. -/
theorem scheduleWires_let {A B : Type} {child : Protocol Op A B} {args : A → X}
    {rest : Protocol Op (X ⊕ B) Y} {wire : ∀ {k}, Op k → (Fin k → Nat) → Round I}
    {inputs : X → Nat}
    (ok : scheduleWires (.let child args rest) wire next inputs = some (g,outs)) :
    ∃ before mid after, scheduleWires child wire next (inputs ∘ args) = some (before,mid) ∧
      scheduleWires rest wire (next + before.length) (Sum.elim inputs mid) = some (after,outs) ∧
      g = before ++ after := by
  simp only [scheduleWires,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨before,mid⟩,hp,⟨⟨after,outputs⟩,ht,e⟩⟩ := ok
  cases e
  exact ⟨before,mid,after,hp,ht,rfl⟩

/-- All dependencies and results are in scope, including aliases to inputs. -/
theorem scheduleWires_valid (inputs : X → Nat) (early : ∀ i, inputs i < next)
    (ok : scheduleWires p (fun op => (action op).wire) next inputs = some (g,outs)) :
    g.valid next ∧ ∀ i, outs i < next + g.length := by
  induction p generalizing next g with
  | ret refs =>
    simp [scheduleWires] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨rfl,fun i => early (refs i)⟩
  | branch | scan => simp [scheduleWires] at ok
  | annotate e _ _ => nomatch e
  | prim instr =>
    cases instr with
    | compute => simp [scheduleWires] at ok
    | action op =>
      simp [scheduleWires] at ok
      obtain ⟨rfl,rfl⟩ := ok
      refine ⟨?_,fun _ => Nat.lt_succ_self next⟩
      simp [RoundList.valid,Local.wire_dependencies,List.all_eq_true,List.mem_ofFn]
      exact early
  | «let» child args rest ip it =>
    obtain ⟨before,mid,after,hp,ht,rfl⟩ := scheduleWires_let ok
    obtain ⟨vp,bp⟩ := ip _ (fun i => early (args i)) hp
    have bound : ∀ i, Sum.elim inputs mid i < next + before.length := by
      rintro (i|j)
      · exact Nat.lt_add_right _ (early i)
      · exact bp j
    obtain ⟨vt,bt⟩ := it _ bound ht
    rw [RoundList.valid_append,vp,vt]
    exact ⟨rfl, by simpa only [List.length_append,Nat.add_assoc] using bt⟩

variable {m : Type → Type} [Monad m] [LawfulMonad m]

/-- A completed prefix appends one entry per round and preserves the
    original inputs. A refusal in the monad never reaches either continuation. -/
theorem RoundList.fold_congr {α : Type}
    (reply : Nat → Round I → List Message → m (Option Message))
    (g : RoundList I) (h : History) {f f' : History → m α}
    (same : ∀ hs : History, hs.size = h.size + g.length →
      (∀ i, i < h.size → hs[i]? = h[i]?) → f hs = f' hs) :
    (g.foldlM (RoundList.step reply) h >>= f) =
      (g.foldlM (RoundList.step reply) h >>= f') := by
  induction g generalizing h with
  | nil => simpa only [List.foldlM_nil,pure_bind] using same h rfl (fun _ _ => rfl)
  | cons r g ih =>
    simp only [List.foldlM_cons,RoundList.step,bind_assoc,pure_bind]
    apply bind_congr
    intro msg
    apply ih
    intro hs len keep
    refine same hs (by rw [Array.size_push] at len; simp; omega) ?_
    intro i lt
    rw [keep i (by simp; omega),Array.getElem?_push_lt lt,Array.getElem?_eq_getElem lt]

variable (inputs : X → Fin next)
variable (provide : Provider I m) (deliver : List Party → Option Bool → m Unit)

/-- Starting after any prefix of the indicated length, the ordinary
    runtime loop returns the same outputs with the same effects. -/
private theorem scheduleWires_run (inputs : X → Nat) (early : ∀ i, inputs i < next)
    (ok : scheduleWires p (fun op => (action op).wire) next inputs = some (g,outs))
    (h : History) (len : h.size = next) :
    (do let hs ← g.foldlM (RoundList.step (fun _ r xs => r.respond provide xs)) h
        pure fun i => hs[outs i]?.join) =
    runFlow (action := action) p provide deliver (fun i => h[inputs i]?.join) := by
  induction p generalizing next g h with
  | ret refs =>
    simp [scheduleWires] at ok
    obtain ⟨rfl,rfl⟩ := ok
    simp [runFlow,interactFlow,foldActions_ret,Function.comp_def]
  | branch | scan => simp [scheduleWires] at ok
  | annotate e _ _ => nomatch e
  | prim instr =>
    cases instr with
    | compute => simp [scheduleWires] at ok
    | action op =>
      subst next
      simp [scheduleWires] at ok
      obtain ⟨rfl,rfl⟩ := ok
      simp only [List.foldlM_cons,List.foldlM_nil,RoundList.step,bind_assoc,pure_bind,
        runFlow,interactFlow,foldActions,runWith,dispatch]
      congr 1
      · exact (action op).run_wire provide inputs (fun i => h[i]?.join)
      · funext msg; simp
  | «let» child args rest ip it =>
    subst next
    obtain ⟨before,mid,after,hp,ht,rfl⟩ := scheduleWires_let ok
    have e := fun i => early (args i)
    have bound := (scheduleWires_valid child action _ e hp).2
    have bound' : ∀ i, Sum.elim inputs mid i < h.size + before.length := by
      rintro (i|j)
      · exact Nat.lt_add_right _ (early i)
      · exact bound j
    have run := ip _ e hp h rfl
    unfold runFlow interactFlow at run ⊢
    erw [List.foldlM_append,foldActions_let,← run,bind_assoc,bind_assoc]
    simp only [pure_bind]
    apply RoundList.fold_congr
    intro hs size keep
    rw [it _ bound' ht hs size]
    unfold runFlow interactFlow
    congr 1
    funext j
    cases j with
    | inl i => exact congrArg Option.join (keep _ (early i))
    | inr i => rfl


theorem schedule_valid (ok : schedule p action next inputs = some (g,outs)) :
    g.valid next ∧ ∀ i, outs i < next + g.length :=
  scheduleWires_valid p action _ (fun i => (inputs i).isLt) ok

theorem schedule_run (ok : schedule p action next inputs = some (g,outs))
    (h : History) (len : h.size = next) :
    (do let hs ← g.foldlM (RoundList.step (fun _ r xs => r.respond provide xs)) h
        pure fun i => hs[outs i]?.join) =
    runFlow (action := action) p provide deliver (fun i => h[(inputs i).val]?.join) :=
  scheduleWires_run p action provide deliver _ (fun i => (inputs i).isLt) ok h len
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
    (p : Protocol (Local I) (Fin 0) Unit) {g : RoundList I} (ok : lower p = .ok g)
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
