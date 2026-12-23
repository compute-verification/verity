import security.Definitions.Goals
import security.Definitions.Protocols.Recursion
import verity.protocols.proof.Recursion
import verity.runtime.Runtime

/-! Fix the auditor's auxiliary input and coins in its algorithm. It sees
    the local channel, including skips and choices, with the newest event
    first. The global tape position is private to the experiment. -/
set_option autoImplicit false
namespace Rounds.Recursion
open Verity
variable {I : Inputs} {p v : Party} {n : Nat} {X Y : Type}

inductive Observation where
  | action (args : List Message) (reply : Option Message)
  | skip
  | choice (selected : Option Bool)

abbrev View := List Observation
abbrev Auditor := View → List Message → Option Message
abbrev Supply (I : Inputs) := Nat → Provider I Id
abbrev State (X : Type) := (X → Option Message) × Nat × View

def observe (v : Party) (audit : Auditor) (supply : Supply I)
    (op : Action I n) (args : Option (List Message)) : StateM (Nat × View) (Option Message) :=
  fun (i,log) =>
    if op.party == v then
      match args with
      | none => (none,i+1,.skip :: log)
      | some xs =>
        let m := audit log xs
        (m,i+1,.action xs m :: log)
    else (args.bind fun xs => op.respond (supply i) xs, i+1,log)

def run (v : Party) (g : Dataflow (Action I) WireFn X Y) (audit : Auditor) (supply : Supply I)
    (start : State X) : State Y :=
  (interactFlow g (fun op => op) (observe v audit supply)
    (fun ps b (i,log) => ((),i+1,if ps.contains v then .choice b :: log else log)) start.1).run start.2

abbrev PrefixView := View × Option (List Message)
abbrev Prefix (a : Graph.Concealed I p v n) := State (Fin a.publicSize ⊕ Fin a.privateSize)

def prefixView (a : Graph.Concealed I p v n) (s : Prefix a) : PrefixView :=
  (s.2.2,(List.ofFn (s.1 ∘ Sum.inl)).mapM id)

def ready (a : Graph.Concealed I p v n) (state : Prefix a) : Prop :=
  ∃ s w, (prefixView a state).2 = some s ∧
    (List.ofFn (state.1 ∘ Sum.inr)).mapM id = some w ∧ a.check s w = true

def start (inputs : Fin n → Message) : State (Fin n) := (some ∘ inputs,0,[])

/-- One execution of the composed graph per sample. The caller supplies
    the joint distribution, including any correlation between phases. -/
def views {R T : Type} (v : Party) (g : Graph I n) (audit : Auditor)
    (inputs : Fin n → Message) (rs : List R) (ts : List T) (supply : R → T → Supply I) : List View :=
  rs.flatMap fun r => ts.map fun t => (run v g audit (supply r t) (start inputs)).2.2

end Rounds.Recursion
