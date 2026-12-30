module

public import security.Proofs.Protocols.Normalize
public import security.Proofs.Protocols.Strategy
public import security.Proofs.Dataflow
public import evidence.Proofs.Reference.Handler
public import Mathlib.Data.List.OfFn

/-!
# What Core's normalized graph delivers, turn by turn

ONE execution of the graph Core compiles from a source interaction (`Normalized.graph`), against any reply table: a
straight line of the source's replies and challenges, then the verdict. `Turns` says what each turn returns;
`graph_turns` is the whole run in that form.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution
open Rounds.Normalized

variable {I : Inputs} {p v : Party}

/-- A turn of the compiled graph: a challenge with its request and width, or a reply. -/
abbrev Kind (I : Inputs) (v : Party) := Option (I v Message × Nat)

/-- Whose turn it is. -/
abbrev Kind.party (p : Party) : Kind I v → Party
  | none => p
  | some _ => v

/-- What a turn returns once its arguments arrived: the prover's reply, or the verifier's coins at their width. -/
abbrev Kind.value (a : Answers I) (p : Party) (h : Log) : Kind I v → Option Message
  | none => a.reply (nextTurn h p)
  | some slot => (a.input (nextTurn h v) slot.1 : Option Message).bind (Message.sized slot.2)

/-- The log entry of one turn, played from the log `h`: its value where all its arguments arrived. -/
def Entry (a : Answers I) (p : Party) (h : Log) (e : Delivery) (kind : Kind I v) : Prop :=
  ∃ args, e = .turn (nextTurn h (kind.party p)) (kind.party p) args (args.bind fun _ => kind.value a p h)

/-- **The turns `ks` played from the log `h`** append `seg`: one entry for each, from the log before it. -/
def Turns (a : Answers I) (p : Party) : List (Kind I v) → Log → Log → Prop
  | [], _, seg => seg = []
  | kind :: ks, h, seg => ∃ e rest, seg = e :: rest ∧ Entry a p h e kind ∧ Turns a p ks (h ++ [e]) rest

theorem Turns.results_length {a : Answers I} : ∀ {ks : List (Kind I v)} {h seg : Log}, Turns a p ks h seg →
    (results seg).length = ks.length
  | [], _, _, one => by cases one; rfl
  | _ :: _, _, _, ⟨_, _, eq, ⟨_, entry⟩, tail⟩ => by
    subst eq entry
    exact congrArg (· + 1) tail.results_length

/-! ## One step of Core's run -/

theorem play_action (a : Answers I) {X Y : Type} {n : Nat} (op : Protocol.Op I .any n) (args : Fin n → X)
    (rest : Protocol I (X ⊕ Unit) Y) (x : X → Option Message) (h : Log) :
    (play a (.letOp (.action op) args rest) x).run h =
      (play a rest (Sum.elim x fun _ => answer a (nextTurn h op.party) op ((List.ofFn (x ∘ args)).mapM id))).run
        (h ++ [.turn (nextTurn h op.party) op.party ((List.ofFn (x ∘ args)).mapM id)
          (answer a (nextTurn h op.party) op ((List.ofFn (x ∘ args)).mapM id))]) := rfl

theorem play_comp_withInput (a : Answers I) {X Y Z : Type} (g : Protocol I X Y)
    (k : Protocol I (X ⊕ Y) Z) (x : X → Option Message) (h : Log) :
    (play a (k.comp g.withInput) x).run h =
      (play a k (Sum.elim x ((play a g x).run h).1)).run ((play a g x).run h).2 := by
  unfold play interactFlow
  rw [Dataflow.foldActions_comp_withInput]
  rfl

variable (a : Answers I) (prover : a.prover = p) (other : v ≠ p)
include prover other

/-- One entry per slot, including skips. Only the prefix and the slot
    determine the arguments, even when an earlier message is missing. -/
private theorem entry (slot : Slot I p v) (j : Nat) (h : Log) (xs : Option (List Message)) :
    let op : Protocol.Op I .any j := slot.action
    let i := nextTurn h op.party
    Entry a p h (.turn i op.party xs (answer a i op xs)) slot.challenge? := by
  refine ⟨xs, ?_⟩
  cases slot <;> cases xs <;>
    simp [Slot.action, Slot.challenge?, Kind.party, Kind.value, answer, Protocol.Op.respond, PrivateInput.respond,
      prover, other]
  rfl

private theorem emit_turns (n k : Nat) (ss : List (Slot I p v)) {X : Type}
    (past : List X) (size : past.length + ss.length = n + k) (x : X → Option Message) (h : Log) :
    ∃ seg : Log, Turns a p (ss.map Slot.challenge?) h seg ∧
      let run := (play a (emit n k ss past size) x).run h
      run.2 = h ++ seg ∧ List.ofFn run.1 = (past.map x ++ results seg).drop n := by
  induction ss generalizing X h with
  | nil =>
    refine ⟨[], rfl, (List.append_nil _).symm, ?_⟩
    have width : k = (past.drop n).length := by simp at size; simp; omega
    change List.ofFn (x ∘ (past.drop n).get ∘ Fin.cast width) = _
    change _ = (past.map x ++ []).drop n
    rw [List.append_nil, ← List.map_drop]
    apply List.ext_getElem
    · simpa using width
    · simp
  | cons slot ss ih =>
    let op : Protocol.Op I .any past.length := slot.action
    let i := nextTurn h op.party
    let xs := (List.ofFn (x ∘ past.get)).mapM id
    let y := answer a i op xs
    let e := Delivery.turn i op.party xs y
    obtain ⟨seg, turns, done, values⟩ := ih (past.map Sum.inl ++ [.inr ()])
      (by simp at size; simp; omega) (Sum.elim x fun _ => y) (h ++ [e])
    refine ⟨e :: seg, ⟨e, seg, rfl, entry a prover other slot past.length h xs, turns⟩, ?_⟩
    rw [emit, play_action]
    exact ⟨done.trans (by simp), values.trans (by simp [Function.comp_def, results, e])⟩

/-- The final verifier receives the statement followed by the results of
    exactly the slots that replay and concealment use. -/
theorem graph_turns {n : Nat} (N : Normalized I p v n) {g : Protocol I (Fin n) Unit} (prepared : N.graph = g)
    (x : Fin n → Option Message) :
    ∃ seg : Log,
      Turns a p (N.slots.map Slot.challenge?) [] seg ∧
        (play a g x).run [] =
          (fun _ => ((List.ofFn x ++ results seg).mapM id).map fun xs => [N.decide xs],
            seg ++ [.turn (nextTurn seg v) v ((List.ofFn x ++ results seg).mapM id)
              (((List.ofFn x ++ results seg).mapM id).map fun xs => [N.decide xs])]) := by
  subst g
  obtain ⟨seg, turns, done, values⟩ := emit_turns a prover other n N.slots.length N.slots
    (List.finRange n) (by simp) x []
  refine ⟨seg, turns, ?_⟩
  have inputs : (List.finRange n).map x = List.ofFn x := by
    apply List.ext_getElem <;> simp
  let run := (play a N.transcript x).run []
  change run.2 = seg at done
  change List.ofFn run.1 = _ at values
  rw [inputs, List.drop_left' (by simp : (List.ofFn x).length = n)] at values
  have args : List.ofFn (Sum.elim x run.1 ∘
      fun i => Fin.addCases Sum.inl Sum.inr i) = List.ofFn x ++ results seg := by
    have join : (Sum.elim x run.1 ∘ fun i => Fin.addCases Sum.inl Sum.inr i) =
        Fin.append x run.1 := by
      funext i
      refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;> simp [Fin.append]
    rw [join, List.ofFn_fin_append, values]
  have away : (v == a.prover) = false := by rw [prover]; exact beq_eq_false_iff_ne.mpr other
  have verdict : answer a (nextTurn seg v) (Protocol.Op.test v N.decide : Protocol.Op I .any (n + N.slots.length))
      ((List.ofFn x ++ results seg).mapM id) = ((List.ofFn x ++ results seg).mapM id).map fun xs => [N.decide xs] := by
    cases (List.ofFn x ++ results seg).mapM id with
    | none => rfl
    | some xs => simp [answer, Protocol.Op.test, away, Protocol.Op.respond, PrivateInput.respond]; rfl
  rw [Normalized.graph, play_comp_withInput, play_action]
  rw [show ((play a N.transcript x).run []).2 = seg from done, args]
  change ((fun _ => answer a (nextTurn seg v) (Protocol.Op.test v N.decide : Protocol.Op I .any (n + N.slots.length))
    ((List.ofFn x ++ results seg).mapM id)), seg ++ [.turn (nextTurn seg v) v ((List.ofFn x ++ results seg).mapM id)
      (answer a (nextTurn seg v) (Protocol.Op.test v N.decide : Protocol.Op I .any (n + N.slots.length))
        ((List.ofFn x ++ results seg).mapM id))]) = _
  rw [verdict]

end FlockArgument.Spot
