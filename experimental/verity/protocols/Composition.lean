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
    Program (Instruction (Send I p v R) WireFn) Party (Fin n) Unit :=
  place op.party (.prim (.action op))

/-- Keep received inputs at this endpoint for reuse in a later send. -/
def Send.placedWithInput {p v : Party} {R : Type} (op : Send I p v R n) :
    Program (Instruction (Send I p v R) WireFn) Party (Fin n) (Fin n ⊕ Unit) :=
  place op.party (Program.withInput (.prim (.action op)))

def Local.all (v : Party) : Local I n :=
  (.atParty v .none (fun _ => andBits))

def Protocol.source (p : Party) (request : I p X) (f : X → Message) : Protocol (Local I) (Fin 0) Unit :=
  .step (.source p request f) #v[] (.ret fun _ => 0)

namespace Interleave
variable {J O A B S X Y : Type}
local notation "P" => Protocol (Local I)

/-- Scheduling policy. A pure operation stays with its check. A message or
    the selected arm of a conditional gives the next check a turn. -/
def yields : {X Y : Type} → P X Y → Bool
  | _, _, .prim (.action _) | _, _, .branch .. => true
  | _, _, .prim (.compute _) | _, _, .ret _ | _, _, .scan 0 _ => false
  | _, _, .let p _ q => yields p || yields q
  | _, _, .scan (_+1) p => yields p
  | _, _, .annotate t _ => nomatch t

inductive Front (I : Inputs) (X O : Type) : Type 1 where
  | done (out : O → X)
  | next {A B : Type} (p : Protocol (Local I) A B) (args : A → X)
      (rest : Protocol (Local I) (X ⊕ B) O)

def Front.program : Front I X O → P X O
  | .done out => .ret out
  | .next p args rest => .let p args rest

def after (r : P (X ⊕ B) O) (a : X → J)
    (t : P (J ⊕ A) B) : P (J ⊕ A) O :=
  .let t id (r.rewire (Sum.map (Sum.inl ∘ a) id))

def restOfScan {n : Nat} (step : P (S ⊕ X) (S ⊕ Y)) :
    P (Batch S (n+1) X ⊕ (S ⊕ Y)) (Batch S (n+1) Y) :=
  .let (.scan n step)
    (Sum.elim (fun s => .inr (.inl s)) fun (i,x) => .inl (.inr (i.succ,x)))
    (.ret (Sum.elim (fun s => .inr (.inl s)) fun (i,y) =>
       Fin.cases (.inl (.inr (.inr y))) (fun j => .inr (.inr (j,y))) i))

-- A scan with a body made entirely of wire references can run locally.
def beginScan (n : Nat) (step : P (S ⊕ X) (S ⊕ Y))
    (a : Batch S (n+1) X → J) (body : Front I J (S ⊕ Y)) :
    Front I J (Batch S (n+1) Y) :=
  match body with
  | .done _ => .next (.scan (n+1) step) a (.ret Sum.inr)
  | .next q b t => .next q b (after (restOfScan step) a t)

/-- Expose one gate, conditional or local scan before any inputs arrive.
    A scan keeps the rest of its iterations as a scan. -/
def front : {X O J : Type} → P X O → (X → J) → Front I J O
  | _, _, _, .ret out, a => .done (a ∘ out)
  | _, _, _, .let p b r, a =>
    match front p (a ∘ b) with
    | .done out => front r (Sum.elim a out)
    | .next q c t => .next q c (after r a t)
  | _, _, _, .scan 0 _, a => .done (a ∘ Sum.elim Sum.inl fun z => Fin.elim0 z.1)
  | _, _, _, .scan (n+1) step, a =>
    if yields step then beginScan n step a (front step (a ∘ Sum.map id (fun x => (0,x))))
    else .next (.scan (n+1) step) a (.ret Sum.inr)
  | _, _, _, p@(.prim _), a
  | _, _, _, p@(.branch ..), a
    => .next p a (.ret Sum.inr)
  | _, _, _, .annotate t _, _ => nomatch t

/-- Owner of a result follows wires. A conditional's join and a computed
    value are private until an explicit operation supplies a result. -/
def owner : {X Y : Type} → P X Y →
    (X → Option Party) → Y → Option Party
  | _, _, .prim (.action op), _, _ => some op.party
  | _, _, .prim (.compute _), _, _ | _, _, .branch .., _, _ => none
  | _, _, .ret out, x, i => x (out i)
  | _, _, .let p a q, x, i => owner q (Sum.elim x fun j => owner p (x ∘ a) j) i
  | _, _, .annotate _ p, x, i => owner p x i
  | _, _, .scan n p, x, i =>
    (iterateM (m := Id) (n := n) (fun _ z j => owner p z j) x : _ → Option Party) i

/-- Upper bound on front inspections, excluding the final return. -/
def steps : {X Y : Type} → P X Y → Nat
  | _, _, .ret _ => 0
  | _, _, .let p _ q => steps p + steps q
  | _, _, .scan n p => if yields p then n * steps p else 1
  | _, _, _ => 1

/-- Only a message or a selected branch gives another check a turn.
    Retain a sole remaining check intact, even for a long scan. -/
def weave (count : Nat) {X : Type} (todo : List (P X Unit)) (done : List X) :
    Nat → Except String (P X (Fin count))
  | 0 => .error "incomplete interleaving"
  | fuel+1 => do
    match todo with
    | [] =>
      if h : done.length = count then
        return .ret fun i => done.reverse[i.val]'(by simp [h])
      else throw "missing result"
    | [p] =>
      return .let p id (← weave count [] (.inr () :: done.map Sum.inl) fuel)
    | p :: q :: ps =>
      match front p id with
      | .done out => weave count (q :: ps) (out () :: done) fuel
      | .next op args rest =>
        let others := (q :: ps).map fun g => g.rewire Sum.inl
        let queue := if yields op then others ++ [rest] else rest :: others
        return .let op args (← weave count queue (done.map Sum.inl) fuel)

end Interleave

/-- Each check has its own scope. Only the verifier can supply a result.
    Completion order is sufficient for conjunction. -/
def parallelChecks (v : Party) (checks : List (Protocol (Local I) (Fin n) Unit)) :
    Except String (Protocol (Local I) (Fin n) (Fin checks.length)) :=
  if checks.all (fun p => Interleave.owner p (fun _ => none) () == some v) then
    Interleave.weave checks.length checks [] ((checks.map (fun p => Interleave.steps p + 1)).sum + 1)
  else .error "private output"

def allChecks (v : Party) (checks : List (Protocol (Local I) (Fin n) Unit)) : Except String (Protocol (Local I) (Fin n) Unit) := do
  unless !checks.isEmpty do throw "expected checks"
  let batch ← parallelChecks v checks
  return Verity.Dataflow.Program.comp (.letOp (.action (n := checks.length) (.all v)) Sum.inr (.ret Sum.inr)) batch.withInput

open Verity.Dataflow
universe u

/-- A local operation on wires carrying values of type V. -/
abbrev LocalFn (V A B : Type) := (A → V) → B → V

/-- The prover keeps B and the verifier keeps R. Before issuing a challenge,
    the verifier receives the commitment D, even if it ignores the value.
    The caller assigns a destination to each output of the response. -/
def commitChallengeRespond {L B R D C T : Type} {Op : Type → Type → Type u}
    (p v : L) (commit : Program Op L B D)
    (issue : Program Op L (R ⊕ D) C) (respond : Program Op L (B ⊕ C) T) :
    Program Op L (B ⊕ R) T :=
  .let (place p commit) Sum.inl <|
  .let (place v issue) (Sum.map Sum.inr id) <|
  .let (place p respond) (Sum.map (Sum.inl ∘ Sum.inl) id) <|
  .ret Sum.inr

end Rounds
