module

public import verity.runtime.Runtime
public import verity.Projection
public import Std.Sync.Channel

/-! Project the message examples before running them. Each party executes
    its own program. Only the two endpoints of an edge get its queue. -/
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Examples
open Verity Verity.Dataflow
open scoped Verity.Dataflow.Program

namespace Transport
abbrev Value := Option Message
abbrev Effect (A B : Type) := (A → Value) → IO (B → Value)
abbrev Block := Dataflow.Program Effect Party Empty Empty
-- A location tests its own copy of the activation bit. A location outside
-- this block gets the same empty program in either arm, with no selector.
abbrev Code := Projection.Network Effect (id : Party → Party) (Empty.elim : Empty → Party)

def guarded (ps : List Party) (net : Projection.Network Effect
    (Empty.elim : Empty → Party) (Empty.elim : Empty → Party)) : Code :=
  let idle : Code := fun _ => .ret fun i => i.val.elim
  let active : Code := fun p =>
    if p ∈ ps then (net p).rewire (fun i => i.val.elim) else idle p
  let bit : ∀ p, Option (Projection.Here (id : Party → Party) p) :=
    fun p => if p ∈ ps then some ⟨p,rfl⟩ else none
  Projection.branch active idle bit (by
    intro p h
    by_cases mem : p ∈ ps
    · simp [bit,mem] at h
    · simp [active,mem])

abbrev Guard := Party → Option (IO Bool)
abbrev Build := ReaderT Guard (StateT (List (Party × IO Unit)) IO)
abbrev Wire := Party → Build (IO Value)

def enabled (p : Party) : Build (IO Bool) := do
  let some active := (← read) p | throw (IO.userError s!"{p} needs an undisclosed choice")
  return active

def emit (ps : List Party) (g : Block) (d : g.Orders := by deriveOrders) : Build Unit := do
  let some net := project? Empty.elim Empty.elim g d
    | throw (IO.userError "invalid placement")
  let code := guarded ps net
  -- A send finishes only when the peer accepts this occurrence.
  let channel ← Std.Channel.Sync.new (α := Value) (capacity := some 0)
  for p in ps do
    let active ← enabled p
    let step := code p
    let task : IO Unit := do
      let bit ← active
      let _ ← step.run (fun op x => match op with
        | .op f => f x
        | .send _ => do channel.send (x ()); return Empty.elim
        | .recv _ => do let y ← channel.recv; return fun _ => y)
        (fun v => selectorBit v == some true) (fun _ => some [bit])
    modify ((p, task) :: ·)

def localStep (p : Party) (job : IO Unit) : Build Unit :=
  emit [p] (place p (.prim fun _ => do job; return Empty.elim))

-- The local cell stays with its producer. A remote dependency is a
-- declared edge, with a fresh cell at the receiving end.
def wire (p : Party) (get : IO Value) : Wire := fun q => do
  if p == q then return get
  let cell ← IO.mkRef (none : Value)
  let send : Effect Empty Unit := fun _ => do
    let x ← get
    return fun _ => x
  let save : Effect Unit Empty := fun x => do cell.set (x ()); return Empty.elim
  emit [p,q] (place p (.prim send) ≫ place q (.prim save))
  return cell.get

-- The guard is a one-bit disclosure. Invalid selectors become absence.
-- Refuse the graph before running any provider if a peer lacks permission.
def choice {I : Inputs} {K : Type} (home : Party) (readers : List Party)
    (ops : Unit → List (Σ n, Local I n)) (test : Wire)
    (yes no : Unit → Build (K → Wire)) : Build (K → Wire) := do
  -- A selector must already be local. Never pull a private raw message
  -- from another party merely to decide which arm to run.
  let raw ← withReader (fun (outer : Guard) p => if p == home then outer p else none) (test home)
  let bit := wire home (do return (selectorBit (← raw)).map fun b => [b])
  let peers := (home :: participants (fun a => a) (ops ())).eraseDups
  let copies ← peers.mapM fun p => do
    unless p == home || readers.contains p do
      throw (IO.userError s!"choice at {home} is private to its declared readers, requested by {p}")
    return (p, ← bit p)
  let arm := fun (b : Bool) (outer : Guard) (p : Party) => do
    let active ← outer p
    let (_,get) ← copies.find? (·.1 == p)
    some (do
      if !(← active) then return false
      return selectorBit (← get) == some b : IO Bool)
  let y ← withReader (arm true) (yes ())
  let n ← withReader (arm false) (no ())
  return fun i q => do
    let a ← withReader (arm true) (y i q)
    let b ← withReader (arm false) (n i q)
    let some (_,get) := copies.find? (·.1 == q)
      | throw (IO.userError s!"{q} cannot select a branch result")
    return do
      match selectorBit (← get) with
      | some true => a
      | some false => b
      | none => return none

def arguments {n : Nat} (p : Party) (args : Fin n → Wire) :
    Build (IO (Fin n → Value)) := do
  let xs ← (Vector.ofFn args).mapM fun w => w p
  return do return (← xs.mapM id).get

def request {I : Inputs} {n : Nat} (a : Local I n)
    (provide : LocalProvider I a.party IO) (args : Fin n → Wire) : Build Wire := do
  let xs ← arguments a.party args
  let result ← IO.mkRef (none : Value)
  localStep a.party do
    let some values := (List.ofFn (← xs)).mapM id | return
    result.set (← a.respond provide values)
  return wire a.party result.get

def compile {I : Inputs} {X Y : Type} (g : Protocol (Local I) X Y)
    (home : Party) (readers : List Party) (provide : Provider I IO)
    (x : X → Value) : Build (Y → Wire) :=
  g.foldActions (fun a => request a provide)
    (fun f args => do
      let xs ← arguments home args
      let result ← IO.mkRef (Thunk.pure fun _ => (none : Value))
      localStep home do result.set (← localResults f (← xs))
      return .pure fun i => wire home (do return (← result.get).get i))
    (choice home readers) (fun i => wire home (pure (x i)))

end Transport
open Transport

/-- The fixtures place external messages, pure calculations and outputs at
    `home`. Only the listed peers may receive a choice. Build all local
    programs before starting any private input provider. -/
@[expose] public def separate {I : Inputs} {X Y : Type} [num : Numbering Y] (g : Protocol (Local I) X Y)
    (home : Party) (readers : List Party) (provide : Provider I IO)
    (x : X → Option Message) : IO (Y → Option Message) := do
  let build : Build _ := do
    let outputs ← compile g home readers provide x
    (Vector.ofFn num.name).mapM fun y => outputs y home
  let (results,rev) ← (build (fun _ => some (pure true))).run []
  let jobs := rev.reverse
  let programs := (jobs.map Prod.fst).eraseDups.map fun p =>
    jobs.filterMap fun (q,step) => if p == q then some step else none
  let tasks ← programs.mapM fun program => IO.asTask (prio := .dedicated) (program.forM id)
  for task in tasks do IO.ofExcept (← IO.wait task)
  let ys ← results.mapM id
  return fun i => ys.get (num.index i)

end Rounds.Examples
