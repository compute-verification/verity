import evidence.Proofs.Reference.Schedule
import evidence.Proofs.Reference.Interact
import security.Properties.Argument

/-! A graph made of actions alone, executed against any handler, is the
    numbered loop on its scheduled rounds: the same result, the same record
    and the same effects. Proofs about the numbered loop are read at graph
    execution through this one equation. -/
set_option autoImplicit false
namespace Rounds
open Verity
variable {I : Inputs} {m : Type → Type} [Monad m]

/-- The numbered reply a handler is. A round is answered as its action:
    its addresses and its output mark are not shown. -/
def Handler.numbered (reply : Handler I m) : Nat → Round I → List Message → m (Option Message) :=
  fun i r xs => reply (k := r.dependencies.length) i ⟨r.party,r.privateInput,r.function⟩ xs

theorem Handler.numbered_follows {v : Party} {reply : Handler I (Except String)} (honest : Handler.Follows v reply) :
    Rounds.Follows v (Handler.numbered reply) := fun i (r : Round I) own =>
  honest i (k := r.dependencies.length) ⟨r.party,r.privateInput,r.function⟩ own

omit [Monad m] in
private theorem Handler.arity (reply : Handler I m) (i : Nat) {k k' : Nat} (e : k' = k) (a : Action I k) :
    reply (k := k') i ⟨a.party,a.privateInput,a.function⟩ = reply i a := by
  subst e; rfl

variable [LawfulMonad m]

/-- One recorded action is one step of the numbered loop on its round. -/
private theorem record_wire (reply : Handler I m) {k : Nat} (a : Action I k) (args : Fin k → Nat) (h : History) :
    (Handler.record reply) a ((List.ofFn fun i => h[args i]?.join).mapM id) h =
      (fun msg => (msg,h.push msg)) <$>
        (a.wire args).dispatch ((Handler.numbered reply) h.size (a.wire args)) (fun i => h[i]?.join) := by
  have read : (List.ofFn fun i => h[args i]?.join).mapM id = (List.ofFn args).mapM fun i => h[i]?.join := by
    rw [show (fun i => h[args i]?.join) = (fun i => h[i]?.join) ∘ args from rfl, ← List.map_ofFn, List.mapM_map]
    rfl
  rw [read]
  unfold Handler.record Round.dispatch
  have deps : (a.wire args).dependencies = List.ofFn args := rfl
  rw [deps]
  cases (List.ofFn args).mapM fun i => h[i]?.join with
  | none => simp
  | some xs =>
    have same : Handler.numbered reply h.size (a.wire args) = reply h.size a :=
      Handler.arity reply h.size (List.length_ofFn (f := args)) a
    simp [same]

variable {X Y : Type} {next : Nat} {g : Protocol I} {outs : Y → Nat}

/-- Starting after any prefix of the indicated length, execution against
    a handler is the numbered loop: the same outputs, record and effects. -/
private theorem scheduleFlat_interact (reply : Handler I m) (deliver : List Party → Option Bool → StateT Record m Unit)
    (p : Dataflow (Action I) WireFn X Y) (inputs : X → Fin next)
    (ok : scheduleFlat p (fun a => a.wire) next inputs = some (g,outs)) (h : History) (len : h.size = next) :
    (interactFlow p (fun a => a) (Handler.record reply) deliver (fun i => h[(inputs i).val]?.join)).run h =
      (do let hs ← g.foldlM (Protocol.step (Handler.numbered reply)) h
          pure (fun i => hs[outs i]?.join,hs)) := by
  induction p generalizing next g h with
  | ret refs =>
    simp [scheduleFlat] at ok
    obtain ⟨rfl,rfl⟩ := ok
    simp [interactFlow,Dataflow.foldM,Function.comp_def]
  | loop | cond | letMany => simp [scheduleFlat] at ok
  | apply op args rest ih =>
    subst next
    simp only [scheduleFlat,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨gs,ys⟩,eq,e⟩ := ok
    simp at e
    obtain ⟨rfl,rfl⟩ := e
    simp only [List.foldlM_cons,Protocol.step,bind_assoc,pure_bind,interactFlow,Dataflow.foldM,StateT.run_bind]
    have one := record_wire reply op (Fin.val ∘ inputs ∘ args) h
    simp only [Function.comp_def] at one ⊢
    rw [show (StateT.run ((Handler.record reply) op ((List.ofFn fun i => h[(inputs (args i)).val]?.join).mapM id)) h) =
      (Handler.record reply) op ((List.ofFn fun i => h[(inputs (args i)).val]?.join).mapM id) h from rfl, one, bind_map_left]
    congr 1
    funext msg
    rw [← ih _ eq (h.push msg) (by simp)]
    unfold interactFlow
    congr 2
    funext j
    cases j with
    | inl i => simp [Array.getElem?_push,Nat.ne_of_lt (inputs i).isLt]
    | inr => simp

omit [LawfulMonad m] in
private theorem step_unmark (reply : Handler I m) (h : History) (r : Round I) :
    Protocol.step (Handler.numbered reply) h {r with output := false} = Protocol.step (Handler.numbered reply) h r := rfl

omit [LawfulMonad m] in
private theorem fold_unmark (reply : Handler I m) (g : Protocol I) (h : History) :
    g.unmark.foldlM (Protocol.step (Handler.numbered reply)) h = g.foldlM (Protocol.step (Handler.numbered reply)) h := by
  induction g generalizing h with
  | nil => rfl
  | cons r g ih =>
    simp only [Protocol.unmark,List.map_cons,List.foldlM_cons] at ih ⊢
    rw [step_unmark]
    exact congrArg _ (funext ih)

/-- **The bridge.** A graph that `schedule` numbers has only actions once
    its loops are unrolled. Against every handler, in every lawful monad,
    its execution is the numbered loop on the scheduled rounds. Output
    marks play no part. -/
theorem Graph.interact_eq {n : Nat} (g : Graph I n) {rs : Protocol I} {out : Unit → Nat}
    (ok : schedule g (fun a => a) n id = some (rs.unmark,out)) (reply : Handler I m) (input : Fin n → Message) :
    g.interact reply input =
      (do let h ← rs.foldlM (Protocol.step (Handler.numbered reply)) (Array.ofFn (some ∘ input))
          pure (h[out ()]?.join,h)) := by
  have run := scheduleFlat_interact reply (fun _ _ => pure ()) g.unrollLoops id ok (Array.ofFn (some ∘ input)) (by simp)
  have inputs : (fun i : Fin n => (Array.ofFn (some ∘ input))[(id i).val]?.join) = some ∘ input := by
    funext i; simp
  rw [inputs] at run
  unfold Graph.interact
  simp only [interactFlow] at run ⊢
  rw [← Dataflow.foldM_unrollLoops, run, fold_unmark]
  simp

/-- A closed graph's execution is `Protocol.interact` on its rounds. -/
theorem Graph.interact_closed [MonadExceptOf String m] (g : Graph I 0) {rs : Protocol I} {out : Unit → Nat}
    (ok : schedule g (fun a => a) 0 id = some (rs.unmark,out)) (reply : Handler I m) :
    g.interact reply Fin.elim0 =
      (do let h ← rs.interact (Handler.numbered reply)
          pure (h[out ()]?.join,h)) := by
  have valid : rs.valid = true := by
    have := (schedule_valid g (fun a => a) id ok).1
    simpa [Protocol.valid,Protocol.unmark,List.zipIdx_map,List.all_map,Function.comp_def] using this
  rw [Graph.interact_eq g ok]
  simp [Protocol.interact,valid]

end Rounds
