import verity.protocols.accounting.memory.PoUS
import verity.runtime.Runtime
import security.Properties.Execution
import PousVerifier.RunProtocol

/-!
# PoUS, the algorithm: Core's timed probes between the attester's commitment and the relay of its record

`graph` is `Rounds.pous`, unchanged, between the attester's commitment to its addresses (`header`) and its signed record
(`record`), which the prover relays (`relay`); the verifier's last test reads the declaration, Core's verdict on the
probes and the evidence, and is the deployed `RunProtocol.check` on the values `Boundary` decodes. Mathlib-free.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open Rounds Rounds.Execution
open PousVerifier MemoryAttester

/-- What is declared before the session: the check's parameters (the point, the session id, the trusted keys) and
setup's public outputs, the root of the encoded memory among them. -/
structure Declaration where
  params : RunProtocol.Params
  setup : SetupProtocol.Public

/-- Each message of the graph as the deployed code's value. -/
structure Boundary where
  declaration : Message → Option Declaration
  header : Message → Option ChallengePhaseCommitment
  address : Message → Option Nat
  block : Message → Option ByteArray
  evidence : Message → Option RunProtocol.Evidence

/-- An outcome's bit. -/
def accepted {P Q : Type} : Core.Outcome P Q → Bool
  | .accept .. => true
  | _ => false

theorem accepted_iff {P Q : Type} {o : Core.Outcome P Q} : accepted o = true ↔ ∃ x y, o = .accept x y := by
  cases o <;> simp [accepted]

/-- The attester's own test of a probe, on its two clock readings: the reply has a block's size and came by the
declared limit. It holds no encoded memory, so it compares the reply with nothing. -/
def Boundary.timely (B : Boundary) (clock : Nat × Nat) : List Message → Bool
  | [d, _, r] => (B.declaration d).any fun D => (B.block r).any fun b =>
      b.size == D.params.point.params.blockBytes && decide (clock.1 ≤ clock.2) &&
        decide (clock.2 ≤ clock.1 + D.params.point.limitNs)
  | _ => false

/-- The verifier's test: Core's conjunction of the attester's bits is true, and the deployed check accepts the decoded
declaration and evidence. -/
def Boundary.accepts (B : Boundary) : List Message → Bool
  | [d, b, e] => b == [true] && (B.declaration d).any fun D => (B.evidence e).any fun e => accepted (RunProtocol.check SCHEMES D.params D.setup e)
  | _ => false

variable {I : Inputs} {X : Type}

/-- **PoUS**: Core's timed probes between the attester's commitment to its addresses and the relay of its record. The
verifier's last test reads the declaration, Core's verdict on the probes and the evidence. -/
def graph (B : Boundary) (k : Nat) (p w v : Party) (witness : I p X) (header record : I w Message)
    (address : Fin k → I w Message × Nat) (clock : Fin k → I w (Nat × Nat)) (read : X → Message → Option Message)
    (relay : X → Message → Message → Option Message) : Graph I 1 :=
  .step (.source w header id) #v[] <|
  ((Rounds.pous p w v k witness address clock read fun _ => B.timely).rewire fun _ => (0 : Fin 2)).plug <|
  Dataflow.rewire (f := fun i : Fin 3 => if h : i.val < 2 then Sum.inl ⟨i.val, h⟩ else Sum.inr ()) <|
  .step ⟨w, .ask record, fun r _ => some r⟩ #v[1] <|
  .step (.reply₂ p witness relay) #v[1, 3] <|
  .step (.test v B.accepts) #v[0, 2, 4] (.ret fun _ => 5)

/-! ## One probe -/

/-- What one probe delivered, and the attester's reading of its clock. An absent message is a refusal, or a turn that
was not reached because an earlier message of the probe is absent. -/
structure Probe (Y : Type) where
  address : Option Message
  reply : Option Message
  clock : Option Y
  passed : Option Message

/-- A probe's three turns: the attester's address, the prover's reply on that address alone, the attester's test. -/
def Probe.log {Y : Type} (q : Probe Y) (p w : Party) (d : Message) (n : Fin 3 → Nat) : Log :=
  [.turn (n 0) w (some [d]) q.address,
   .turn (n 1) p ([q.address].mapM id) q.reply,
   .turn (n 2) w ([some d, q.address, q.reply].mapM id) q.passed]

/-! ## The whole run -/

/-- The messages of a run, in the order sent. -/
structure Transcript (k : Nat) where
  declaration : Message
  header : Message
  probes : Fin k → Probe (Nat × Nat)
  record : Message
  evidence : Message

/-- The run's deliveries, `n` and `i` its turn numbers. The prover's turn in probe `j` reads address `j`; the header,
which commits to the later addresses, reaches it only at its last turn. -/
def Transcript.log {k : Nat} (t : Transcript k) (p w v : Party) (n : Fin k → Fin 3 → Nat) (i : Fin 6 → Nat)
    (all : Option Message) : Log :=
  .turn (i 0) w (some []) (some t.header) ::
    ((List.ofFn fun j => (t.probes j).log p w t.declaration (n j)).flatten ++
      [.turn (i 1) w ((List.ofFn fun j => (t.probes j).passed).mapM id) all, .turn (i 2) v ([all].mapM id) (some [true]),
       .turn (i 3) w (some [t.header]) (some t.record),
       .turn (i 4) p (some [t.header, t.record]) (some t.evidence),
       .turn (i 5) v (some [t.declaration, [true], t.evidence]) (some [true])])

end Verity.Constructions.Pous
