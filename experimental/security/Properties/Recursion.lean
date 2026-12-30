module

public import security.Properties.Execution
public import security.Definitions.Goals
public import security.Definitions.Protocols.Recursion
public import verity.protocols.proof.Recursion
public import verity.runtime.Runtime

/-! Fix the auditor's auxiliary input and randomness in its algorithm. It sees
    the local channel, including skips and choices, with the newest event
    first. In this two-party experiment only reached prover actions
    advance the prover tape. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds
variable {I : Inputs} {n : Nat}

/-- Each send after the first depends on its predecessor. Transitivity
    orders all sends without requiring each one to read the entire prefix.
    The final index records whether the program includes the verdict. -/
inductive NormalFrom (p v : Party) : {X Y : Type} → Option X →
    Protocol (Local I) X Y → Bool → Prop where
  | ret {X Y : Type} {prev : Option X} (out : Y → X) :
      NormalFrom p v prev (.ret out) false
  | verdict {X : Type} {prev : Option X} {k : Nat} (args : Fin k → X)
      (check : List Message → Bool) :
      NormalFrom p v prev (.letOp (.action (.test v check)) args (.ret Sum.inr)) true
  | send {X Y : Type} {prev : Option X} {k : Nat} {op : Local I k}
      {args : Fin k → X} {rest : Protocol (Local I) (X ⊕ Unit) Y} {decided : Bool}
      (waits : ∀ x, prev = some x → ∃ i, args i = x)
      (sender : op.party = p ∨ ∃ key width, op = .issue v (key,width))
      (next : NormalFrom p v (some (.inr ())) rest decided) :
      NormalFrom p v prev (.letOp (.action op) args rest) decided
  | finish {X Y : Type} {prev : Option X} {k : Nat} {body : Protocol (Local I) X Y}
      (args : Fin k → X ⊕ Y) (check : List Message → Bool)
      (chain : NormalFrom p v prev body false) :
      NormalFrom p v prev (Verity.Dataflow.Program.comp
        (.letOp (.action (.test v check)) args (.ret Sum.inr)) body.withInput) true

/-- A chain of prover messages and verifier challenges followed by a
    verifier decision. Uniformity and cost are separate claims about runs. -/
def Normal (p v : Party) (g : Protocol (Local I) (Fin n) Unit) : Prop :=
  p ≠ v ∧ NormalFrom p v none g true

end Rounds

namespace Rounds.Recursion
open Verity
variable {I : Inputs} {p v : Party} {n : Nat} {X Y : Type}

abbrev Auditor := View → List Message → Option Message

/-- A fixed script indexed by the number of earlier observations. A skip
    or choice occupies a position even though it takes no answer. -/
def script (cs : Nat → Option Message) : Auditor := fun log _ => cs log.length

/-- Check answers against the entire earlier log, newest event first. -/
def Consistent (audit : Auditor) : View → Prop
  | [] => True
  | .action args m :: log => audit log args = m ∧ Consistent audit log
  | _ :: log => Consistent audit log

abbrev Supply (I : Inputs) := Nat → Provider I Id
abbrev State (X : Type) := (X → Option Message) × Nat × View

/-- Incremental evaluation of the auditor's part of the execution.
    `run_eq_view` proves the result is exactly the restriction of the log. -/
def observe (v : Party) (audit : Auditor) (supply : Supply I)
    (op : Local I n) (args : Option (List Message)) : StateM (Nat × View) (Option Message) :=
  fun (i,log) =>
    if op.party == v then
      match args with
      | none => (none,i,.skip :: log)
      | some xs =>
        let m := audit log xs
        (m,i,.action xs m :: log)
    else (args.bind fun xs => op.respond (supply i) xs, i + args.isSome.toNat, log)

def observeChoice (v : Party) (ps : List Party) (b : Option Bool) : StateM (Nat × View) Unit :=
  fun (i,log) => ((),i,match Delivery.atParty v (.choice ps b) with
    | some e => e :: log
    | none => log)

def run (v : Party) (g : Protocol (Local I) X Y) (audit : Auditor) (supply : Supply I)
    (start : State X) : State Y :=
  (interactFlow g (fun op => op) (observe v audit supply)
    (observeChoice v) start.1).run start.2

abbrev PrefixView := View × Option (List Message)
abbrev Prefix (a : Protocol.Concealed I p v n) := State (Fin a.publicSize ⊕ Fin a.privateSize)

def prefixView (a : Protocol.Concealed I p v n) (s : Prefix a) : PrefixView :=
  (s.2.2,(List.ofFn (s.1 ∘ Sum.inl)).mapM id)

def ready (a : Protocol.Concealed I p v n) (state : Prefix a) : Prop :=
  ∃ s w, (prefixView a state).2 = some s ∧
    (List.ofFn (state.1 ∘ Sum.inr)).mapM id = some w ∧ a.check s w = true

def start (inputs : Fin n → Message) : State (Fin n) := (some ∘ inputs,0,[])

/-- One execution of the composed graph per sample. The caller supplies
    the joint distribution, including any correlation between phases. -/
def views {R T : Type} (v : Party) (g : Protocol (Local I) (Fin n) Unit) (audit : Auditor)
    (inputs : Fin n → Message) (rs : List R) (ts : List T) (supply : R → T → Supply I) : List View :=
  rs.flatMap fun r => ts.map fun t => (run v g audit (supply r t) (start inputs)).2.2

/-- Count verifier actions in a fixed outer proof, including scan copies. -/
def verifierTurns (v : Party) (ops : List (Σ n, Local I n)) :=
  ops.countP (fun op => op.2.party == v)


/- The following observations are for soundness analysis on the
   reference log. None of these extra fields goes to the privacy auditor. -/
namespace Evidence
open Normalized

inductive Field where
  | raw
  | sealed

/-- Read either the prover's earlier answer or the later commitment.
    Both projections retain the same verifier deliveries. Stop at the
    boundary even when given the complete log of the recursive graph. -/
def messages (field : Field) : List (Slot I p v) → Log → Option (List Message)
  | [], _ => some []
  | .challenge .. :: ss, .turn _ _ _ c :: rest => do
    return (← c) :: (← messages field ss rest)
  | .reply .. :: ss, .turn _ _ _ m :: .turn .. :: .turn _ _ _ d :: rest => do
    let first ← match field with | .raw => m | .sealed => d
    return first :: (← messages field ss rest)
  | _, _ => none

/-- A local condition on each delivered commitment. A skipped or aborted
    commitment cannot contribute to a complete statement. -/
def ForCommits (test : Nat → Option Message → Option Message → Message → Prop) :
    List (Slot I p v) → Nat → Log → Prop
  | [], _, _ => True
  | .challenge .. :: ss, k, .turn .. :: rest => ForCommits test ss k rest
  | .reply .. :: ss, k, .turn _ _ _ m :: .turn _ _ _ r :: .turn _ _ _ d :: rest =>
    (∀ c, d = some c → test k m r c) ∧ ForCommits test ss (k+1) rest
  | _, _, _ => False

/-- Every possible opening of a delivered commitment agrees with the
    earlier answer. The mask itself need not be unique. -/
def Aligned (commit : Commit) :=
  ForCommits (I := I) (p := p) (v := v)
    (fun k m _ d => ∀ x r, commit k x r = d → m = some x)

/-- The honest formula at the commitment port, even for a dishonest
    prover. This is a separate premise about execution. -/
def Sourced (commit : Commit) :=
  ForCommits (I := I) (p := p) (v := v)
    (fun k m r d => ∃ x b, m = some x ∧ r = some b ∧ commit k x b = d)

/-- Check the actual padded answers before projection. -/
def Accepted (b : Normalized I p v n) (inputs : Fin n → Message) (log : Log) :=
  ∃ ms, messages .raw b.slots log = some ms ∧ b.decide (List.ofFn inputs ++ ms) = true

/-- The statement passed to the outer argument by Core. -/
def statement (a : Protocol.Concealed I p v n) (answers : Execution.Answers I)
    (inputs : Fin n → Message) :=
  let boundary := ((Execution.play answers a.body (some ∘ inputs)).run []).1
  (List.ofFn (boundary ∘ Sum.inl)).mapM id

/-- Outer soundness is needed on the statement produced in this run. -/
def Opened (a : Protocol.Concealed I p v n) (answers : Execution.Answers I)
    (inputs : Fin n → Message) :=
  ∃ s w, statement a answers inputs = some s ∧ a.check s w = true

end Evidence

namespace Online
open Normalized

/-- The committed prover can use the prior public transcript. The decoder
    sees that same transcript, the reply index and the new commitment. -/
abbrev Strategy := List Message → Option Message
abbrev Decoder := List Message → Nat → Message → Option Message

/-- Replay the public prover up to the next reply. Only past challenges
    come from the given plain history. Recompute all past commitments. -/
def next (send : Strategy) (decode : Decoder) :
    List (Slot I p v) → Nat → List Message → List Message → Option Message
  | [], _, _, _ => none
  | .challenge .. :: _, _, _, [] => none
  | .challenge .. :: ss, k, pub, c :: past => next send decode ss k (pub ++ [c]) past
  | .reply .. :: _, k, pub, [] => (send pub).bind (decode pub k)
  | .reply .. :: ss, k, pub, _ :: past =>
    (send pub).bind fun d => next send decode ss (k+1) (pub ++ [d]) past

/-- A padded inner prover with a fixed public input and fixed auxiliary
    data. It has no access to future challenges or to the outer proof. -/
def reduce (send : Strategy) (decode : Decoder) (ss : List (Slot I p v))
    (inputs : List Message) : Strategy :=
  fun history => next send decode ss 0 inputs (history.drop inputs.length)

/-- The decoder need only select one accepting opening per surviving
    run, consistently across shared public histories. -/
def Agrees (decode : Decoder) :
    List (Slot I p v) → Nat → List Message → List Message → List Message → Prop
  | [], _, _, [], [] => True
  | .challenge .. :: ss, k, pub, c :: ds, m :: ms =>
    c = m ∧ Agrees decode ss k (pub ++ [c]) ds ms
  | .reply .. :: ss, k, pub, d :: ds, m :: ms =>
    decode pub k d = some m ∧ Agrees decode ss (k+1) (pub ++ [d]) ds ms
  | _, _, _, _, _ => False

/-- One checked opening of the statement that agrees with the online
    decoder. The opening masks are existential, even for efficient provers. -/
def Selected (b : Normalized I p v n) (commit : Commit) (decode : Decoder)
    (inputs : Fin n → Message) (statement : Option (List Message)) :=
  ∃ ds ws ms, statement = some (List.ofFn inputs ++ ds) ∧
    restore (fun s : Slot I p v => s.challenge?.isSome) (fun _ => true)
      commit b.slots n 0 ds ws = some ms ∧
    b.decide (List.ofFn inputs ++ ms) = true ∧ Agrees decode b.slots 0 (List.ofFn inputs) ds ms

end Online
end Rounds.Recursion
