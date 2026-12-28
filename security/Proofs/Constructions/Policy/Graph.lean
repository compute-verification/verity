import CoreProtocol.Cli
import InferenceOnlyVerifier.Protocol
import Proofs.Constructions.Policy.DecodeOne
import Proofs.Constructions.Policy.Sound
import security.Proofs.Protocols.Strategy
import verity.protocols.Encoding
import verity.protocols.Verity

/-!
# Policy: the deployed check as Core's graph

    verifier.check(declaration)

The graph is `Rounds.policyCheck`, one turn of the verifier's, and its test the deployed check
(`InferenceOnlyVerifier.Protocol.check`) on the case the declaration holds. The rate `alpha` and the size `gamma` are the
verifier's own, fixed before the declaration, and replace what the declaration says of them. The docket, the Program and its
parameters are the declaration's, as the lists take them from the prover's statement (`Core.Remote.policyTakes`).

The prover has no turn in this graph: it chooses the declaration, and every theorem is about any declaration.
-/

set_option autoImplicit false

namespace Verity.Constructions.Policy

open Lean (Json)
open Rounds Rounds.Execution
open InferenceOnlyVerifier.Protocol (Params Commitment Evidence protocol)

/-- The declaration as the deployed check's case. -/
structure Boundary where
  case : Message → Option (Params × Commitment × Evidence)

/-- The case's parameters at the verifier's own limits. -/
def limited (alpha gamma : Json) (p : Params) : Params := { p with alpha, gamma }

/-- **The policy test**: the declaration holds a case the deployed check accepts at the verifier's limits. -/
def policy (B : Boundary) (alpha gamma : Json) (d : Message) : Bool :=
  (B.case d).any fun (p, c, e) => accepts (limited alpha gamma p) c e

variable {I : Inputs}

/-- **The policy check as Core's graph.** -/
def declaredPolicy (B : Boundary) (alpha gamma : Json) (v : Party) : Graph I 1 := policyCheck v (policy B alpha gamma)

/-! ## An accepted run -/

/-- **An accepted run of `Rounds.policyCheck` is one turn of the verifier's, on a declaration that passes the test.** -/
theorem policyCheck_accepted {v : Party} {test : Message → Bool} {a : Answers I} (hv : v ≠ a.prover) {d : Message}
    {h : Log} {out : Unit → Option Message} (ran : Played a (policyCheck v test) (fun _ => some d) h out)
    (yes : out () = some [true]) : test d = true ∧ ∃ i, h = [.turn i v (some [d]) (some [true])] := by
  have hvb : (v == a.prover) = false := beq_eq_false_iff_ne.mpr hv
  obtain ⟨i, tail, rfl, r⟩ := Played.step.mp ran
  obtain ⟨rfl, rfl⟩ := Played.ret.mp r
  change answer a i (Action.test v fun xs => xs.head?.any test) (some [d]) = some [true] at yes
  refine ⟨?_, i, congrArg (fun y => [Delivery.turn i v (some [d]) y]) yes⟩
  simp only [answer, Action.test, Action.respond, PrivateInput.respond, hvb, Option.bind_eq_bind, Option.bind_some,
    Bool.false_eq_true, ↓reduceIte] at yes
  exact (List.cons.inj (Option.some.inj yes)).1

/-- **What an accepted execution establishes, against any strategy.** The declaration holds a case the deployed check accepts
at the verifier's limits; the case declares a registered circuit; and every circuit it declares, with gates of at most `width`
bits, satisfies the relation at its declared division (`sound`). -/
theorem play_accepted (σ : Strategy) {B : Boundary} {alpha gamma : Json} {l : Limits}
    (fixed : l.FixedIn ⟨alpha, gamma, #[], .null, ""⟩) {prover v : Party} (hv : v ≠ prover)
    {input : Nat → Provider I Id} {d : Message}
    (yes : ((σ.play prover input (declaredPolicy B alpha gamma v) fun _ => some d).run []).1 () = some [true]) :
    ∃ p c e, B.case d = some (p, c, e) ∧ accepts (limited alpha gamma p) c e = true ∧
      (∃ r, Declares (limited alpha gamma p) e r) ∧
      ∀ r, Declares (limited alpha gamma p) e r → (∀ g, r.D.w g ≤ l.width) → (statement l r).Holds (division l r) := by
  rw [← Strategy.play_answers] at yes
  obtain ⟨ok, -⟩ := policyCheck_accepted (a := σ.answers prover input _ _) hv (played _ _ _) yes
  obtain ⟨⟨p, c, e⟩, case_, ok⟩ := (Option.any_eq_true _ _).1 ok
  exact ⟨p, c, e, case_, ok, declared ok, fun r decl wide => sound ok fixed decl wide⟩

/-! ## The declaration as the deployed bytes -/

/-- A message of whole bytes, each byte's first bit its least significant. -/
def bytes? (m : Message) : Option ByteArray :=
  if m.length % 8 = 0 then some (Verity.bytesOfBits m.get) else none

/-- **The deployed boundary**: the declaration is one case as the check's executable reads it, canonical JSON of the
parameters, the commitment and the evidence (`Core.caseInputs`), each then read by the check's own decoder. -/
def Boundary.bytes : Boundary where
  case m := do
    let b ← bytes? m
    (do
      let (p, c, e) ← Core.canonicalJson b >>= Core.caseInputs
      pure (← Core.canonicalJson p >>= protocol.params, ← protocol.commitment c, ← protocol.evidence e)).toOption

/-! ## Two runs

The Program of one gate, a constant bit, in one block (`Flock.Program.Closed.programOne`), declared as deployed bytes. The runs are
checked by evaluation (`#guard`), not by the kernel. -/

namespace Example

/-- No party has a private input. -/
def NoInput : Inputs := fun _ _ => Empty

/-- The declaration's bytes: one gate in block 0, nothing registered, and the run's own record as the whole docket. -/
def text : Except String String := do
  let program := Flock.Program.Closed.programOne
  let P ← Flock.Program.decode program.toUTF8
  let hex (j : Json) : Except String Json := do pure (.str (Flock.hexOf (← Flock.canon j).toUTF8))
  Flock.canon (Json.mkObj [
    ("commitment", ← hex (Json.mkObj [("previous", .null), ("program", .str (Flock.hexOf P.sha512))])),
    ("evidence", ← hex (Json.mkObj [("owner", .arr #[.num 0]), ("provenance", .arr #[]), ("theta", .arr #[])])),
    ("params", Json.mkObj [("alpha", .arr #[.num 0, .num 1]), ("gamma", .num 1), ("log", .arr #[]), ("parameters", .arr #[]),
      ("program", .str program)])])

def declaration : Message := (text.toOption.map fun t => List.ofFn (Verity.bitsOfBytes t.toUTF8)).getD []

/-- The run's verdict at the verifier's `gamma`, no fresh bit allowed, against a prover that answers nothing. -/
def verdict (gamma : Nat) : Option Message :=
  ((Strategy.play (I := NoInput) (fun _ => none) "prover" (fun _ {_ _} i => nomatch i)
    (declaredPolicy .bytes (.arr #[.num 0, .num 1]) (.num gamma) "verifier") fun _ => some declaration).run []).1 ()

-- One gate a block is allowed: accepted.
#guard verdict 1 == some [true]
-- No gate is allowed, whatever the declaration says of `gamma`: rejected.
#guard verdict 0 == some [false]

end Example

end Verity.Constructions.Policy
