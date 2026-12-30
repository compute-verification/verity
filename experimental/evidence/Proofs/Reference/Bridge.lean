module

public import evidence.Proofs.Reference.Schedule
public import evidence.Proofs.Reference.Interact
public import security.Properties.Argument

/-! A graph made of actions alone, executed against any handler, is the
    numbered loop on its scheduled rounds: the same result, the same record
    and the same effects. Proofs about the numbered loop are read at graph
    execution through this one equation. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds
open Verity
open Dataflow.Program
variable {I : Inputs} {m : Type → Type} [Monad m]

/-- The numbered reply a handler is. A round is answered as its action:
    its addresses and its output mark are not shown. -/
def Handler.numbered (reply : Handler I m) : Nat → Round I → List Message → m (Option Message) :=
  fun i r xs => reply (k := r.dependencies.length) i (.atParty r.party r.privateInput r.function) xs

omit [Monad m] in
private theorem Handler.arity (reply : Handler I m) (i : Nat) {k k' : Nat} (e : k' = k) {p : Party} {α : Type}
    (x : PrivateInput I p α) (f : α → List Message → Option Message) :
    reply (k := k') i (.atParty p x f) = reply (k := k) i (.atParty p x f) := by
  subst e; rfl

variable [LawfulMonad m]

/-- One recorded action is one step of the numbered loop on its round. -/
private theorem record_wire (reply : Handler I m) {k : Nat} (a : Local I k) (args : Fin k → Nat) (h : History) :
    ((Handler.record reply) a ((List.ofFn fun i => h[args i]?.join).mapM id)).run h =
      (fun msg => (msg,h.push msg)) <$>
        (a.wire args).dispatch ((Handler.numbered reply) h.size (a.wire args)) (fun i => h[i]?.join) := by
  obtain ⟨p,x,f⟩ := a
  let a : Local I k := .atParty p x f
  have read : (List.ofFn fun i => h[args i]?.join).mapM id = (List.ofFn args).mapM fun i => h[i]?.join := by
    rw [show (fun i => h[args i]?.join) = (fun i => h[i]?.join) ∘ args from rfl, ← List.map_ofFn, List.mapM_map]
    rfl
  rw [read]
  unfold StateT.run Handler.record Round.dispatch
  have deps : (a.wire args).dependencies = List.ofFn args := rfl
  rw [deps]
  cases (List.ofFn args).mapM fun i => h[i]?.join with
  | none => simp
  | some xs =>
    have same : Handler.numbered reply h.size (a.wire args) = reply h.size a :=
      Handler.arity reply h.size (List.length_ofFn (f := args)) x f
    dsimp only [a] at same
    simp [same]

variable {X Y : Type} {next : Nat} {g : RoundList I} {outs : Y → Nat}

/-- Starting after any prefix of the indicated length, execution against
    a handler is the numbered loop: the same outputs, record and effects. -/
private theorem scheduleWires_interact (reply : Handler I m) (deliver : List Party → Option Bool → StateT Record m Unit)
    (p : Protocol (Local I) X Y) (inputs : X → Nat) (early : ∀ i, inputs i < next)
    (ok : scheduleWires p (fun a => a.wire) next inputs = some (g,outs)) (h : History) (len : h.size = next) :
    (interactFlow p (fun a => a) (Handler.record reply) deliver (fun i => h[inputs i]?.join)).run h =
      (do let hs ← g.foldlM (RoundList.step (Handler.numbered reply)) h
          pure (fun i => hs[outs i]?.join,hs)) := by
  induction p generalizing next g h with
  | ret refs =>
    simp [scheduleWires] at ok
    obtain ⟨rfl,rfl⟩ := ok
    simp [interactFlow,foldActions_ret,Function.comp_def]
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
        interactFlow,foldActions,runWith,dispatch,StateT.run_bind,StateT.run_pure]
      erw [record_wire reply op inputs h,bind_map_left]
      simp
  | «let» child args rest ip it =>
    subst next
    obtain ⟨before,mid,after,hp,ht,rfl⟩ := scheduleWires_let ok
    have e := fun i => early (args i)
    have bound := (scheduleWires_valid child (fun a => a) _ e hp).2
    have bound' : ∀ i, Sum.elim inputs mid i < h.size + before.length := by
      rintro (i|j)
      · exact Nat.lt_add_right _ (early i)
      · exact bound j
    have run := ip _ e hp h rfl
    unfold interactFlow at run ⊢
    erw [List.foldlM_append,foldActions_let,StateT.run_bind,run,bind_assoc,bind_assoc]
    simp only [pure_bind]
    apply RoundList.fold_congr
    intro hs size keep
    rw [← it _ bound' ht hs size]
    unfold interactFlow
    congr 2
    funext j
    cases j with
    | inl i => exact congrArg Option.join (keep _ (early i)).symm
    | inr i => rfl

omit [LawfulMonad m] in
private theorem step_unmark (reply : Handler I m) (h : History) (r : Round I) :
    RoundList.step (Handler.numbered reply) h {r with output := false} = RoundList.step (Handler.numbered reply) h r := rfl

omit [LawfulMonad m] in
private theorem fold_unmark (reply : Handler I m) (g : RoundList I) (h : History) :
    g.unmark.foldlM (RoundList.step (Handler.numbered reply)) h = g.foldlM (RoundList.step (Handler.numbered reply)) h := by
  induction g generalizing h with
  | nil => rfl
  | cons r g ih =>
    simp only [RoundList.unmark,List.map_cons,List.foldlM_cons] at ih ⊢
    rw [step_unmark]
    exact congrArg _ (funext ih)

/-- When `schedule` succeeds, the numbered rounds have the same execution
    as the protocol for any handler in a lawful monad. Output marks play no part. -/
theorem Protocol.interact_eq {n : Nat} (g : Protocol (Local I) (Fin n) Unit) {rs : RoundList I} {out : Unit → Nat}
    (ok : schedule g (fun a => a) n id = some (rs.unmark,out)) (reply : Handler I m) (input : Fin n → Message) :
    g.interact reply input =
      (do let h ← rs.foldlM (RoundList.step (Handler.numbered reply)) (Array.ofFn (some ∘ input))
          pure (h[out ()]?.join,h)) := by
  have run := scheduleWires_interact reply (fun _ _ => pure ()) g _ (fun i => i.isLt) ok (Array.ofFn (some ∘ input)) (by simp)
  have inputs : (fun i : Fin n => (Array.ofFn (some ∘ input))[i.val]?.join) = some ∘ input := by
    funext i; simp
  rw [inputs] at run
  unfold Protocol.interact
  simp only [interactFlow] at run ⊢
  rw [run, fold_unmark]
  simp

/-- A closed graph's execution is `RoundList.interact` on its rounds. -/
theorem Protocol.interact_closed [MonadExceptOf String m] (g : Protocol (Local I) (Fin 0) Unit) {rs : RoundList I} {out : Unit → Nat}
    (ok : schedule g (fun a => a) 0 id = some (rs.unmark,out)) (reply : Handler I m) :
    g.interact reply Fin.elim0 =
      (do let h ← rs.interact (Handler.numbered reply)
          pure (h[out ()]?.join,h)) := by
  have valid : rs.valid = true := by
    have := (schedule_valid g (fun a => a) id ok).1
    simpa [RoundList.valid,RoundList.unmark,List.zipIdx_map,List.all_map,Function.comp_def] using this
  rw [Protocol.interact_eq g ok]
  simp [RoundList.interact,valid]

end Rounds
