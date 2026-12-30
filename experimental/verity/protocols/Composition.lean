module

public import verity.protocols.Dataflow
public import verity.Projection

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Rounds
variable {I : Inputs}

/-- Every result must be exactly one bit. -/
def andBits (xs : List Message) : Option Message :=
  if xs.all (fun x => x.length == 1) then some [!xs.isEmpty && xs.all (· == [true])] else none

open Verity Verity.Dataflow
variable {X : Type} {n : Nat}

/-- Placement follows the source of the input. There is no second
    party argument that could disagree with it. -/
def Send.placed {p v : Party} {R : Type} (op : Send I p v R n) :
    Placed Party (Instruction (Send I p v R) WireFn) (Fin n) Unit :=
  ⟨op.party, .atom (.action op), inferInstance⟩

def Local.all (v : Party) : Local I n :=
  (.atParty v .none (fun _ => andBits))

def Protocol.source (p : Party) (request : I p X) (f : X → Message) : Protocol (Local I) (Fin 0) Unit :=
  .step (.source p request f) #v[] (.ret fun _ => 0)

/-- Each sibling retains its own scope. A selected arm is one turn.
    Only the party making the final decision can supply a result to it. -/
def weaveChecks (v : Party) (count : Nat) {X : Type} (owner : X → Option Party)
    (todo : List (Protocol (Local I) X Unit)) (done : List X) :
    Nat → Except String (Protocol (Local I) X (Fin count))
  | 0 => throw "incomplete interleaving"
  | fuel+1 => do
    match todo with
    | [] =>
      if h : done.length = count then
        return .ret fun i => done.reverse[i.val]'(by simp [h])
      else throw "missing result"
    | .ret out :: gs =>
      unless owner (out ()) == some v do throw "private output"
      weaveChecks v count owner gs (out () :: done) fuel
    | .letOp (.action op) args rest :: gs =>
      let others := gs.map (fun g => g.rewire Sum.inl)
      return .letOp (.action op) args (← weaveChecks v count (Sum.elim owner (fun _ => some op.party))
        (others ++ [rest]) (done.map Sum.inl) fuel)
    -- Local work precedes the same party turn and consumes no slot.
    | .letOp (.compute f) args rest :: gs =>
      let others := gs.map (fun g => g.rewire Sum.inl)
      return .letOp (.compute f) args (← weaveChecks v count (Sum.elim owner (fun _ => none))
        (rest :: others) (done.map Sum.inl) fuel)
    | .cond b yes no rest :: gs =>
      let others := gs.map (fun g => g.rewire Sum.inl)
      return .cond b yes no (← weaveChecks v count (Sum.elim owner (fun _ => none))
        (others ++ [rest]) (done.map Sum.inl) fuel)
    | .loop .. :: _ => throw "unexpanded loop"

private def turns {X : Type} : Protocol (Local I) X Unit → Nat
  | .ret _ => 1
  | .letOp _ _ rest | .cond _ _ _ rest => 1 + turns rest
  | .loop .. => 0

/-- Results are in completion order, for conjunction only. Each child
    has access to the same parent inputs and its own previous rounds. -/
def parallelChecks (v : Party) (checks : List (Protocol (Local I) (Fin n) Unit)) :
    Except String (Protocol (Local I) (Fin n) (Fin checks.length)) := do
  let queue := checks.map Dataflow.unrollLoops
  weaveChecks v checks.length (fun _ => none) queue [] ((queue.map turns).sum + 1)

def allChecks (v : Party) (checks : List (Protocol (Local I) (Fin n) Unit)) : Except String (Protocol (Local I) (Fin n) Unit) := do
  unless !checks.isEmpty do throw "expected checks"
  let batch ← parallelChecks v checks
  return Verity.Dataflow.comp (.letOp (.action (n := checks.length) (.all v)) Sum.inr (.ret Sum.inr)) batch.withInput

open Verity.Dataflow
universe u

/-- A local operation on wires carrying values of type V. -/
abbrev LocalFn (V A B : Type) := (A → V) → B → V

/-- The prover keeps B and the verifier keeps R. Before issuing a challenge,
    the verifier receives the commitment D, even if it ignores the value.
    The caller assigns a destination to each output of the response. -/
def commitChallengeRespond {L B R D C T : Type} {Op : Type → Type → Type u}
    [Numbering B] [Numbering R] [Numbering D] [Numbering C]
    (p v : L) (commit : Dataflow Op B D)
    (issue : Dataflow Op (R ⊕ D) C) (respond : Dataflow Op (B ⊕ C) T) :
    Dataflow (Placed L Op) (B ⊕ R) T :=
  let request := (place p commit).rewire (@Sum.inl B R)
  let challenge := (place v issue).rewire (Sum.map Sum.inr id)
  (request.withInput ≫ challenge).withInput ≫
    (place p respond).rewire (Sum.map Sum.inl id)

end Rounds
