import security.Definitions.Goals
import security.Definitions.Protocols.Recursion
import verity.protocols.proof.Recursion
import security.Properties.Reference.Recursion

/-! Fix the auditor's auxiliary input and random tape in its algorithm.
    The record contains every reached verifier step, most recent first.
    Its index identifies skipped steps on the public schedule. The auditor
    sees exactly the messages dispatched to it and its own replies.
    Timing, attesters and other external observations are outside this model. -/
set_option autoImplicit false
namespace Rounds.Recursion
variable {I : Inputs} {p v : Party} {n : Nat}

abbrev View := List (Nat × List Message × Option Message)
abbrev Auditor := Nat → View → List Message → Option Message
abbrev Supply (I : Inputs) := Nat → Provider I Id

def observe (v : Party) (audit : Auditor) (supply : Supply I)
    (i : Nat) (r : Round I) (xs : List Message) : StateM View (Option Message) :=
  if r.party == v then fun log =>
    let m := audit i log xs
    (m,(i,xs,m) :: log)
  else fun log => (r.respond (supply i) xs,log)

def run (v : Party) (g : Protocol I) (audit : Auditor) (supply : Supply I)
    (start : History × View) : History × View :=
  (g.foldlM (Protocol.step (observe v audit supply)) start.1).run start.2

/-- The outer simulator sees the auditor's state and the public
    statement, including whether the statement was ever completed. -/
abbrev PrefixView := View × Option (List Message)

def prefixView (a : Concealed I p v n) (state : History × View) : PrefixView :=
  (state.2,a.statement.mapM fun i => state.1[i]?.join)

/-- Only a true statement with the prover's actual openings can use
    the outer zero-knowledge guarantee. -/
def ready (a : Concealed I p v n) (state : History × View) : Prop :=
  ∃ s w, (prefixView a state).2 = some s ∧
    a.witness.mapM (fun i => state.1[i]?.join) = some w ∧ a.check s w = true

variable {R T : Type}

def start (inputs : Fin n → Message) : History × View :=
  ((List.ofFn (some ∘ inputs)).toArray,[])

/-- The prover uses independent tapes for the prefix and the proof.
    The proof can still use the prover's earlier tape and state. -/
def views (v : Party) (g : Protocol I) (cut : Nat) (audit : Auditor)
    (inputs : Fin n → Message) (rs : List R) (ts : List T)
    (first : R → Supply I) (last : R → T → Supply I) : List View :=
  rs.flatMap fun r => ts.map fun t =>
    (run v g audit (fun i => if i < n + cut then first r i else last r t i) (start inputs)).2

end Rounds.Recursion
