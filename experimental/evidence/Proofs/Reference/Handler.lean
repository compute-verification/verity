import security.Properties.Argument
import security.Proofs.Protocols.Strategy

/-! A handler's run of a graph, read on Core's execution: against a
    prover that answers from its arguments, with every other party
    following on pure inputs, `Graph.interact` returns the result of the
    strategy's run and the replies of its log. -/
set_option autoImplicit false
namespace Rounds.Execution
open Verity
variable {I : Inputs} {X Y : Type}

/-- A prover that answers from the arguments of its turn alone. -/
def Strategy.last (f : List Message → Option Message) : Strategy := fun d => d.getLast?.bind f

/-- Every turn's result in order, reached or not. Choices leave nothing. -/
def results (h : Log) : List (Option Message) := h.filterMap fun
  | .turn _ _ _ y => some y
  | .choice _ _ => none

/-- An action answered on inputs that never throw returns its answer on
    the same inputs read purely. -/
theorem respond_ok {k : Nat} (a : Action I k) {prov : LocalProvider I a.party (Except String)}
    {pv : LocalProvider I a.party Id} (same : ∀ {α : Type} (r : I a.party α), prov r = .ok (pv r))
    (xs : List Message) : a.respond prov xs = .ok (a.respond (m := Id) pv xs) := by
  obtain ⟨party,ask,function⟩ := a
  cases ask with
  | none => rfl
  | ask request => simp [Action.respond,PrivateInput.respond,same]; rfl
  | whenActive request active =>
    by_cases c : active xs <;> simp [Action.respond,PrivateInput.respond,same,c] <;> rfl

variable {base : Record}

/-- The first computation returns what the second does, and its record
    stays `base` followed by the results of the second's log. -/
private def Coupled (base : Record) (w : StateT Record (Except String) X) (v : StateM Log X) : Prop :=
  ∀ (r : Record) (h : Log), r = base ++ (results h).toArray →
    w.run r = .ok ((v.run h).1,base ++ (results (v.run h).2).toArray)

private theorem Coupled.pure (x : X) : Coupled base (pure x) (pure x) := fun _ _ eq => by
  subst eq; rfl

private theorem Coupled.bind {w : StateT Record (Except String) X} {v : StateM Log X}
    {f : X → StateT Record (Except String) Y} {k : X → StateM Log Y} (a : Coupled base w v)
    (b : ∀ x, Coupled base (f x) (k x)) : Coupled base (w >>= f) (v >>= k) := fun r h eq => by
  rw [StateT.run_bind,a r h eq]
  exact b _ _ _ rfl

variable {p : Party} {f : List Message → Option Message} {input : Provider I Id}
  {reply : Handler I (Except String)}

private theorem coupled_record
    (follows : ∀ (i : Nat) {k : Nat} (a : Action I k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    {n : Nat} (op : Action I n) (args : Option (List Message)) :
    Coupled base (reply.record op args) ((Strategy.last f).record p (fun _ => input) op args) := fun r h eq => by
  subst eq
  rcases args with _ | xs
  · simp [Handler.record,Strategy.record,StateT.run,results,bind,Except.bind,Pure.pure,Except.pure]
  · by_cases c : op.party = p <;>
      simp [Handler.record,Strategy.record,StateT.run,results,bind,Except.bind,Pure.pure,Except.pure,follows,c,
        Strategy.last]

private theorem coupled_select (ps : List Party) (b : Option Bool) :
    Coupled base (Pure.pure ()) (select ps b) := fun r h eq => by
  subst eq
  simp [select,StateT.run,results,Pure.pure,StateT.pure,Except.pure]

private theorem coupled_iterate {S : Type} {n : Nat}
    {w : Fin n → (S ⊕ X → Option Message) → StateT Record (Except String) (S ⊕ Y → Option Message)}
    {v : Fin n → (S ⊕ X → Option Message) → StateM Log (S ⊕ Y → Option Message)}
    (ok : ∀ i x, Coupled base (w i x) (v i x)) (x : Dataflow.Batch S n X → Option Message) :
    Coupled base (Dataflow.iterateM w x) (Dataflow.iterateM v x) := by
  induction n with
  | zero => exact Coupled.pure _
  | succ n ih =>
    simp only [Dataflow.iterateM]
    exact (ok 0 _).bind fun _ => (ih (fun i => ok i.succ) _).bind fun _ => Coupled.pure _

private theorem coupled_play
    (follows : ∀ (i : Nat) {k : Nat} (a : Action I k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :
    Coupled base (interactFlow g (fun a => a) reply.record (fun _ _ => Pure.pure ()) x)
      ((Strategy.last f).play p (fun _ => input) g x) := by
  unfold Strategy.play interactFlow
  induction g with
  | ret => exact Coupled.pure _
  | letOp instr args rest ih =>
    cases instr with
    | action op =>
      simp only [Verity.Dataflow.foldActions_action]
      exact (coupled_record follows _ _).bind fun _ => ih _
    | compute f =>
      simp only [Verity.Dataflow.foldActions_compute,localResults]
      split <;> exact (Coupled.pure _).bind fun _ => ih _
  | cond b t e rest it ie ih =>
    simp only [Verity.Dataflow.foldActions_cond,branch]
    refine Coupled.bind ((coupled_select _ _).bind fun _ => ?_) fun _ => ih _
    cases selectorBit (x b) with
    | none => exact Coupled.pure _
    | some v => cases v <;> first | exact it x | exact ie x
  | loop body args rest it ih =>
    simp only [Verity.Dataflow.foldActions_loop]
    exact (coupled_iterate it _).bind fun _ => ih _

/-- **A handler's run is the strategy's run on Core's execution.** The
    prover p answers each of its reached actions from the arguments
    delivered to it, by `f`; every other party follows the graph on the
    pure inputs `input`. Then `Graph.interact` returns: its result is the
    result of the strategy's run, and its record is the graph's inputs
    followed by the results that run's log holds. -/
theorem interact_play
    (follows : ∀ (i : Nat) {k : Nat} (a : Action I k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    {n : Nat} (g : Graph I n) (x : Fin n → Message) :
    g.interact reply x =
      .ok ((((Strategy.last f).play p (fun _ => input) g (some ∘ x)).run []).1 (),
        Array.ofFn (some ∘ x) ++ (results (((Strategy.last f).play p (fun _ => input) g (some ∘ x)).run []).2).toArray) := by
  unfold Graph.interact
  have ran := coupled_play (base := Array.ofFn (some ∘ x)) follows g (some ∘ x) (Array.ofFn (some ∘ x)) []
    (by simp [results])
  change (StateT.run _ _ >>= _) = _
  rw [ran]
  rfl

/-- The same run on Core's `play`, of the table the strategy induces:
    the handler's run is accepted exactly when Core's run returns one. -/
theorem accepted_iff_play
    (follows : ∀ (i : Nat) {k : Nat} (a : Action I k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    {n : Nat} (g : Graph I n) (x : Fin n → Message) :
    Accepted (g.interact reply x) ↔
      ((Execution.play ((Strategy.last f).answers p (fun _ => input) g (some ∘ x)) g (some ∘ x)).run []).1 () =
        some [true] := by
  rw [interact_play follows,Strategy.play_answers]
  simp [Accepted]

end Rounds.Execution
