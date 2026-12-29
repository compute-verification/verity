import Proofs.Constructions.Poub.Verifier
import Proofs.Constructions.Outcome
import verity.protocols.accounting.memory.PoUB
import security.Proofs.Protocols.Execution
import evidence.Proofs.Reference.Helpers
import Proofs.Constructions.Bytes

/-!
# PoUB: P2 in the message order of Core's proof-of-useful-bandwidth graph

The deployed check's case, from the attester's signed log of the messages (`logOf`), at the byte boundary the receipts are
read through (`Boundary`). "The graph" is the order of Core's `Rounds.poub`; no theorem here reads that graph. It sends all six
challenges first and all closing coins after the last root, where the deployed session releases them window by window: what
is proved on the graph does not cover that order, nor tie a clock reading to a message's arrival.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph

open Rounds Rounds.Execution
open _root_.Poub
open Lean (Json)

/-- What the attester reads from its own device at its test: its clock at the session's start, at root `i` of window `t`,
at window `t`'s boundary and at its close; the key it signs with, and its signature on a close record. -/
structure Measurement where
  start : Nat
  root : Nat → Nat → Nat
  boundary : Nat → Nat
  close : Nat → Nat
  key : ByteArray
  sign : ByteArray → ByteArray

/-- Each message of the graph as the deployed check's values: the challenges in window order, each window's root lines in
pass order, the closing coins in window order, and each window's openings line. -/
structure Boundary where
  challenges : Message → Option (List ByteArray)
  roots : Message → Option (List (List ByteArray))
  coins : Message → Option (List ByteArray)
  openings : Message → Option (List ByteArray)

/-! ## The log the attester keeps -/

/-- A line of the log: the canonical text of `j` and the request `op` it stands for. -/
def line (j : Json) (op : P2Protocol.Op) : P2Protocol.Line := ⟨((Flock.canon j).toOption.getD "").toUTF8, op⟩

def natJ (n : Int) : Json := .num ⟨n, 0⟩

def hexJ (b : ByteArray) : Json := .str (Flock.hexOf b)

def eventLine (e : Session.Event) (ev : Json) (c : Option ByteArray) : P2Protocol.Line :=
  line (Json.mkObj [("coin", (c.map hexJ).getD .null), ("event", ev), ("op", .str "p2_event")]) (.event e c)

def startLine (now : Nat) (c : Option ByteArray) : P2Protocol.Line :=
  eventLine (.start now) (Json.mkObj [("kind", .str "start"), ("now", natJ now)]) c

def boundaryLine (now : Nat) (c : Option ByteArray) : P2Protocol.Line :=
  eventLine (.boundary now) (Json.mkObj [("kind", .str "boundary"), ("now", natJ now)]) c

def closeLine (t now : Nat) (c : Option ByteArray) : P2Protocol.Line :=
  eventLine (.close t now) (Json.mkObj [("kind", .str "close"), ("now", natJ now), ("t", natJ t)]) c

def rootLine (t i now : Nat) (l : ByteArray) : P2Protocol.Line :=
  line (Json.mkObj [("i", natJ i), ("line", hexJ l), ("now", natJ now), ("op", .str "p2_root"), ("t", natJ t)])
    (.root t i now l)

def openLine (t : Nat) (l : ByteArray) : P2Protocol.Line :=
  line (Json.mkObj [("line", hexJ l), ("op", .str "p2_openings"), ("t", natJ t)]) (.openings t l)

/-- Window `t`'s part of the log before any coin is closed: its roots in order, then its boundary, which releases the next
window's challenge (none after the last). -/
def windowLines (ch : List ByteArray) (roots : List (List ByteArray)) (z : Measurement) (t : Nat) :
    List P2Protocol.Line :=
  ((roots.getD t []).zipIdx.map fun (l, i) => rootLine t i (z.root t i) l) ++
    [boundaryLine (z.boundary t) ch[t + 1]?]

/-- Window `t`'s close, with its closing coins, and its openings line. -/
def auditLines (coins opens : List ByteArray) (z : Measurement) (t : Nat) : List P2Protocol.Line :=
  [closeLine t (z.close t) coins[t]?,
   openLine t (opens.getD t .empty)]

/-- The part of the log fixed before any closing coin: the start, then each window's roots and boundary. -/
def prefixLines (ch : List ByteArray) (roots : List (List ByteArray)) (z : Measurement) : List P2Protocol.Line :=
  startLine z.start ch[0]? :: (List.range P2Session.SESSION.windows).flatMap (windowLines ch roots z)

/-- The log of the interaction, in the order the graph sends it. -/
def logOf (ch : List ByteArray) (roots : List (List ByteArray)) (coins opens : List ByteArray) (z : Measurement) :
    Array P2Protocol.Line :=
  (prefixLines ch roots z ++ (List.range P2Session.SESSION.windows).flatMap (auditLines coins opens z)).toArray

/-- The case the check reads: the log, under the attester's close of it. -/
def evidenceOf (p : P2Protocol.Params) (c : P2Protocol.Commitment) (ch : List ByteArray) (roots : List (List ByteArray))
    (coins opens : List ByteArray) (z : Measurement) : P2Protocol.Evidence :=
  let log := logOf ch roots coins opens z
  let chain := P2Close.chainOf (#[P2Protocol.headOf p c] ++ log.map (·.bytes))
  ⟨log, ⟨z.key, log.size, chain, z.sign (P2Close.closeRecord log.size chain)⟩⟩

/-- The attester's test on the four messages after the declaration: the deployed check accepts their log. -/
def Boundary.accepts (B : Boundary) (z : Measurement) (dc : P2Protocol.Params × P2Protocol.Commitment) :
    List Message → Bool
  | [seed, receipt, position, opening] =>
    (B.challenges seed).any fun ch => (B.roots receipt).any fun rs => (B.coins position).any fun cs =>
      (B.openings opening).any fun os => accepted (verify dc.1 dc.2 (evidenceOf dc.1 dc.2 ch rs cs os z))
  | _ => false

/-! ## The messages as bytes -/

variable {I : Inputs} {X : Type}

end Verity.Constructions.Poub.InGraph
