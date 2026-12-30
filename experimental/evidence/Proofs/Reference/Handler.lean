module

public import security.Properties.Argument
public import security.Proofs.Protocols.Strategy

/-! A handler's run of a graph, read on Core's execution: against a
    prover that answers from its arguments, with every other party
    following on pure inputs, `Protocol.interact` returns the result of the
    strategy's run and the replies of its log. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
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
theorem respond_ok {k : Nat} (a : Protocol.Op I .any k) {prov : LocalProvider I a.party (Except String)}
    {pv : LocalProvider I a.party Id} (same : ∀ {α : Type} (r : I a.party α), prov r = .ok (pv r))
    (xs : List Message) : a.respond prov xs = .ok (a.respond (m := Id) pv xs) := by
  obtain ⟨party,ask,function⟩ := a
  cases ask with
  | none => rfl
  | ask request => simp [Protocol.Op.respond,PrivateInput.respond,same request]; rfl
  | whenActive request active =>
    by_cases c : active xs <;> simp [Protocol.Op.respond,PrivateInput.respond,same request,c] <;> rfl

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
    (follows : ∀ (i : Nat) {k : Nat} (a : Protocol.Op I .any k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    {n : Nat} (op : Protocol.Op I .any n) (args : Option (List Message)) :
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

private theorem coupled_play
    (follows : ∀ (i : Nat) {k : Nat} (a : Protocol.Op I .any k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    (g : Protocol I X Y) (x : X → Option Message) :
    Coupled base (interactFlow g (fun a => a) reply.record (fun _ _ => Pure.pure ()) x)
      ((Strategy.last f).play p (fun _ => input) g x) :=
  interactFlow_related (R := fun w v => Coupled base w v) Coupled.pure Coupled.bind (coupled_record follows)
    coupled_select g x

/-- **A handler's run is the strategy's run on Core's execution.** The
    prover p answers each of its reached actions from the arguments
    delivered to it, by `f`; every other party follows the graph on the
    pure inputs `input`. Then `Protocol.interact` returns: its result is the
    result of the strategy's run, and its record is the graph's inputs
    followed by the results that run's log holds. -/
theorem interact_play
    (follows : ∀ (i : Nat) {k : Nat} (a : Protocol.Op I .any k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    {n : Nat} (g : Protocol I (Fin n) Unit) (x : Fin n → Message) :
    g.interact reply x =
      .ok ((((Strategy.last f).play p (fun _ => input) g (some ∘ x)).run []).1 (),
        Array.ofFn (some ∘ x) ++ (results (((Strategy.last f).play p (fun _ => input) g (some ∘ x)).run []).2).toArray) := by
  unfold Protocol.interact
  have ran := coupled_play (base := Array.ofFn (some ∘ x)) follows g (some ∘ x) (Array.ofFn (some ∘ x)) []
    (by simp [results])
  change (StateT.run _ _ >>= _) = _
  rw [ran]
  rfl

/-- The same run on Core's `play`, of the table the strategy induces:
    the handler's run is accepted exactly when Core's run returns one. -/
theorem accepted_iff_play
    (follows : ∀ (i : Nat) {k : Nat} (a : Protocol.Op I .any k) (xs : List Message),
      reply i a xs = .ok (if a.party = p then f xs else a.respond input xs))
    {n : Nat} (g : Protocol I (Fin n) Unit) (x : Fin n → Message) :
    Accepted (g.interact reply x) ↔
      ((Execution.play ((Strategy.last f).answers p (fun _ => input) g (some ∘ x)) g (some ∘ x)).run []).1 () =
        some [true] := by
  rw [interact_play follows,Strategy.play_answers]
  simp [Accepted]

end Rounds.Execution
