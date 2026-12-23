import verity.protocols.Dataflow

namespace Rounds
variable {I : Inputs}

namespace Protocol

def unmark (g : Protocol I) : Protocol I :=
  g.map fun r => {r with output := false}

/-- Insert n earlier rounds, keeping the shared parent inputs in place. -/
def under (g : Protocol I) (n : Nat) (shared := 0) : Protocol I :=
  g.map (·.reindex (fun i => if i < shared then i else i + n))

/-- Run two protocols in order. Both retain their outputs. Only the
    shared parent inputs are available to both through dependencies. -/
def followedBy (a b : Protocol I) (shared := 0) : Except String (Protocol I) := do
  unless a.valid shared && b.valid shared do throw "invalid period"
  return a ++ b.under a.length shared

/-- Every result must be exactly one bit. -/
def andBits (xs : List Message) : Option Message :=
  if xs.all (fun x => x.length == 1) then some [!xs.isEmpty && xs.all (· == [true])] else none

end Protocol

open Verity
variable {X : Type} {n : Nat}

def Action.all (v : Party) : Action I n :=
  ⟨v,.none,fun _ => Protocol.andBits⟩

def Graph.source (p : Party) (request : I p X) (f : X → Message) : Graph I 0 :=
  .step (.source p request f) #v[] (.ret fun _ => 0)

/-- Lower at the runtime boundary. A live branch still needs direct
    execution or normalization. An input cannot serve as a new verdict. -/
def lower (g : Graph I n) : Except String (Protocol I) := do
  let some (rounds, out) := schedule g (fun op => op) n id
    | throw "unresolved branch"
  let i := out ()
  unless n ≤ i do throw "output refers to a parent input"
  return rounds.zipIdx.map fun (r,j) => {r with output := n+j == i}

-- The only place a previously scheduled proof supplies numeric addresses.
def readRounds {k : Nat} (out : Nat) : Protocol I → Option (Graph I k)
  | [] => if h : out < k then some (.ret fun _ => ⟨out,h⟩) else none
  | r :: rs => do
    let some args := r.dependencies.mapM (fun i =>
      if h : i < k then some (⟨i,h⟩ : Fin k) else none) | none
    return .step ⟨r.party,r.privateInput,r.function⟩ args.toArray.toVector
      (← readRounds (k := k+1) out rs)

/-- Import a scheduled argument, including the output of recursion. -/
def Graph.ofRounds (inputs : Nat) (g : Protocol I) : Except String (Graph I inputs) := do
  let [i] := g.outputs | throw "expected one result"
  let some body := readRounds (k := inputs) (inputs+i) g | throw "invalid dependency"
  return body

/-- Each sibling retains its own scope. A selected arm is one turn.
    Only the party making the final decision can supply a result to it. -/
def weaveChecks (v : Party) (count : Nat) {X : Type} (owner : X → Option Party)
    (todo : List (Dataflow (Action I) WireFn X Unit)) (done : List X) :
    Nat → Except String (Dataflow (Action I) WireFn X (Fin count))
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
    | .apply op args rest :: gs =>
      let others := gs.map (fun g => g.rewire Sum.inl)
      return .apply op args (← weaveChecks v count (Sum.elim owner (fun _ => some op.party))
        (others ++ [rest]) (done.map Sum.inl) fuel)
    -- Local work precedes the same party turn and consumes no slot.
    | .letMany f args rest :: gs =>
      let others := gs.map (fun g => g.rewire Sum.inl)
      return .letMany f args (← weaveChecks v count (Sum.elim owner (fun _ => none))
        (rest :: others) (done.map Sum.inl) fuel)
    | .cond b yes no rest :: gs =>
      let others := gs.map (fun g => g.rewire Sum.inl)
      return .cond b yes no (← weaveChecks v count (Sum.elim owner (fun _ => none))
        (others ++ [rest]) (done.map Sum.inl) fuel)
    | .loop .. :: _ => throw "unexpanded loop"

private def turns {X : Type} : Dataflow (Action I) WireFn X Unit → Nat
  | .ret _ => 1
  | .apply _ _ rest | .letMany _ _ rest | .cond _ _ _ rest => 1 + turns rest
  | .loop .. => 0

/-- Results are in completion order, for conjunction only. Each child
    has access to the same parent inputs and its own previous rounds. -/
def parallelChecks (v : Party) (checks : List (Graph I n)) :
    Except String (Dataflow (Action I) WireFn (Fin n) (Fin checks.length)) := do
  let queue := checks.map Dataflow.unrollLoops
  weaveChecks v checks.length (fun _ => none) queue [] ((queue.map turns).sum + 1)

def allChecks (v : Party) (checks : List (Graph I n)) : Except String (Graph I n) := do
  unless !checks.isEmpty do throw "expected checks"
  let batch ← parallelChecks v checks
  return batch.plug (.apply (n := checks.length) (.all v) Sum.inr (.ret Sum.inr))

end Rounds
