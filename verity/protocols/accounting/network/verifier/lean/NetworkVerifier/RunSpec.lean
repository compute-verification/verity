/-
Network attestation's run over one monitoring period as a spec: the network attester's start, each epoch's messages to
the prover and to the verifier, the prover's commitment and its part of the evidence, and the verifier's last round,
the check `verity/certifier/v0` on the case the verifier assembles.
-/
module

public import NetworkVerifier.Period
public import CoreProtocol.ProtocolSpec
meta import NetworkVerifier.Period
meta import CoreProtocol.ProtocolSpec

@[expose] public section

namespace NetworkVerifier.RunSpec

open Lean (Json toJson)
open Flock (V)
open Core (Party Held Message Order Spec Hosted)
open NetworkVerifier.Period (entryAt records paramsOf protocol exactly)

/-- The check's parameters, as `paramsOf` reads them. -/
abbrev Checked := NetworkVerifier.Period.Params

/-- The network attester, the auditor's device on the server's link. -/
def ATTESTER : Party := .attester "network"

/-! The device's functions the spec names, each handed the head Lean computes (canonical JSON) and what the attester
observes, framed (`Core.Protocol.frame`). The attester's: `START` gives the listed entries' sessions' signed starts,
a JSON array in the entries' order; `RECORDS` the epoch's record its head names, packed; `CELLS_SALTS` the epoch's
rows' salts and the wiring's; `OUT_OPENING` and `OUT_RECORD` the output value's witness and its signed record;
`CERTIFICATE` the certificate of the record its head names; `REGISTRATION` the epoch's ingress and egress rows'
registrations, a JSON array. The prover's: `COMMITMENT`, handed the attester's messages to it, framed, gives the
commitment; `EVIDENCE`, handed the commitment, gives `{"audits": [answer, …], "windows": [answer, …]}`. -/

def START : String := "start"
def RECORDS : String := "records"
def CELLS_SALTS : String := "cells-salts"
def OUT_OPENING : String := "out-opening"
def OUT_RECORD : String := "out-record"
def CERTIFICATE : String := "certificate"
def REGISTRATION : String := "registration"
def COMMITMENT : String := "commitment"
def EVIDENCE : String := "evidence"

/-- An epoch's three records, as a `records` head names each. -/
def RECORD_NAMES : Array String := #["requests", "responses", "fails"]

/-! Each message's size is the most it may be, the manifest's (`verifier/parties.py`). -/

/-- A record, a certificate, a registration or the starts: a head and its attestations. -/
def MAX_RECORD : Nat := 2 ^ 20

/-- A frame's largest body: an epoch's packed record. -/
def MAX_PACKED : Nat := 2 ^ 32 - 1

/-- The rows' salts and the wiring's, a whole number of the wiring's 64-byte salts. -/
def MAX_SALTS : Nat := MAX_PACKED / 64 * 64

/-- The output value's witness, a whole number of its rows' 192-byte salts. -/
def MAX_OPENING : Nat := MAX_PACKED / 192 * 192

/-- The verifier's parameters: the check's, as JSON, and as `paramsOf` reads them. -/
structure Params where
  json : Json
  checked : Checked

def decodeParams (j : Json) : V Params := do pure ⟨j, ← paramsOf j⟩

/-! The places of the order's rounds: the start, then ten for each epoch, then the prover's two. -/

def START_AT : Nat := 0

/-- The place of epoch `i`'s first message. -/
def epochAt (i : Nat) : Nat := 1 + 10 * i

/-- Within an epoch: the three records, the salts and the opening to the prover; the out record, the three
certificates and the registration to the verifier. -/
def SALTS_IN : Nat := 3
def OPENING_IN : Nat := 4
def OUT_RECORD_IN : Nat := 5
def CERTIFICATES_IN : Nat := 6
def REGISTRATION_IN : Nat := 9
def EPOCH : Nat := 10

def commitmentAt (pp : Params) : Nat := epochAt pp.checked.windows

def evidenceAt (pp : Params) : Nat := commitmentAt pp + 1

/-- Epoch `i`'s number in the session of the listed entry whose stretch holds it, as the attester signs it: the
monitoring period's `first + i` less that entry's start. -/
def number (p : Checked) (i : Nat) : Nat :=
  let w := p.first + i
  w - ((entryAt p w).map (·.start)).getD 0

def text (j : Json) : V ByteArray := do pure (← Flock.canon j).toUTF8

def head (p : Checked) (i : Nat) : Json := Json.mkObj [("link", .str p.link), ("window", toJson (number p i))]

/-- A message of the attester's: its device's `program` applied to `head` and what it observes. -/
def attested (receiver : Party) (size : Nat) (program : String) (head : Json) : Message Unit :=
  { sender := ATTESTER, receivers := [receiver], size, exact := false, program := some program,
    compute := fun view => do pure (Core.Protocol.frame #[← text head, view.given]) }

/-- A message of the prover's to the verifier: its device's `program` applied to what `input` gives of what it holds. -/
def proved (program : String) (input : Held → ByteArray) : Message Unit :=
  { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false, program := some program,
    compute := fun view => pure (input view.held) }

/-- What the prover holds of the attester's messages to it, framed in the order's order. -/
def handed (pp : Params) (held : Held) : ByteArray :=
  Core.Protocol.frame <| (Array.range pp.checked.windows).flatMap fun i =>
    (Array.range (OPENING_IN + 1)).map fun j => held.bytes (epochAt i + j)

/-! The case. What the attester signed the verifier holds from the attester's own messages; the prover gives the
commitment and the answers. -/

def UNREAD : String := "network: an attester's message to the verifier does not read"

def PART : String := "network: the prover's evidence is not {\"audits\": [answer, …], \"windows\": [answer, …]}"

def named {α : Type} (what : String) : V α → V α
  | .ok a => pure a
  | .error e => throw s!"{what}: {e}"

/-- The attester's message at `place`, as JSON. -/
def heldJson (held : Held) (place : Nat) : V Json :=
  named s!"{UNREAD}: message {place}" (Core.canonicalJson (held.bytes place))

def heldArr (held : Held) (place : Nat) : V (Array Json) := do
  named s!"{UNREAD}: message {place}" (Flock.J.asArr (← heldJson held place) "the message")

/-- The prover's part of the evidence: the compute audits' answers and each epoch's. -/
def part (bytes : ByteArray) : V (Array Json × Array Json) := named PART do
  let j ← Core.canonicalJson bytes
  exactly j ["audits", "windows"] "the object"
  pure (← Flock.J.arr j "audits" "the object", ← Flock.J.arr j "windows" "the object")

/-- The evidence the check reads (`evidenceOf`): the prover's answers, each epoch's beside the three certificates and
the registrations the attester sent the verifier for it, and the starts the attester sent, where it sent any. An answer
past the monitoring period's epochs has none of the attester's, so the check refuses the count. -/
def evidence (pp : Params) (held : Held) : V ByteArray := do
  let (audits, answers) ← part (held.bytes (evidenceAt pp))
  let windows ← answers.zipIdx.mapM fun (answer, i) => do
    let (certificates, registrations) ← if i < pp.checked.windows then do
        let at_ := epochAt i
        pure ((← (Array.range 3).mapM fun j => heldJson held (at_ + CERTIFICATES_IN + j)),
          ← heldArr held (at_ + REGISTRATION_IN))
      else pure (#[], #[])
    pure (Json.mkObj [("answer", answer), ("certificates", .arr certificates), ("registrations", .arr registrations)])
  let starts ← heldArr held START_AT
  text (Json.mkObj ([("audits", .arr audits), ("windows", .arr windows)] ++
    (if starts.isEmpty then [] else [("starts", .arr starts)])))

/-- The run's case as the check reads it, from what the verifier holds: its parameters, the prover's commitment and
the evidence (`evidence`). -/
def case (pp : Params) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  pure (← text pp.json, held.bytes (commitmentAt pp), ← evidence pp held)

/-- **The last round.** The check `verity/certifier/v0` accepts the run's `case` and publishes the statement `x`. An
undecided answer is a 0 bit. -/
def check (pp : Params) (x : Json) (held : Held) : V Unit := do
  let (params, commitment, evidence) ← case pp held
  Core.Protocol.accepted (protocol.answer params commitment evidence) x

/-- Epoch `i`: the attester hands the prover the three records, the rows' salts and the output value's witness, and
sends the verifier the output value's record, the three records' certificates and the rows' registrations. -/
def epoch (pp : Params) (i : Nat) (next : Order Unit) : Order Unit :=
  let p := pp.checked
  let h := head p i
  let toProver := RECORD_NAMES.toList.map (fun name =>
      attested .prover MAX_PACKED RECORDS (h.setObjVal! "record" (.str name))) ++
    [attested .prover MAX_SALTS CELLS_SALTS h, attested .prover MAX_OPENING OUT_OPENING h]
  let toVerifier := [attested .verifier MAX_RECORD OUT_RECORD h] ++
    (records p.link).toList.map (fun (link, d) => attested .verifier MAX_RECORD CERTIFICATE
      (Json.mkObj [("direction", .str d.value), ("link", .str link), ("window", toJson (number p i))])) ++
    [attested .verifier MAX_RECORD REGISTRATION h]
  (toProver ++ toVerifier).foldr (fun m rest => .round m fun _ => rest) next

/-- **The monitoring period's order.** The attester sends the verifier the listed entries' sessions' signed starts;
then, in each epoch, its messages to the prover and to the verifier (`epoch`); the prover sends the commitment and its
part of the evidence, and the verifier's bit is `check`. No message has a deadline: the attester releases the link's
traffic on its own clock, and that traffic is what it observes, not a message. -/
def order (pp : Params) (x : Json) : Order Unit :=
  .round (attested .verifier MAX_RECORD START (Json.mkObj [("link", .str pp.checked.link)])) fun _ =>
  (List.range pp.checked.windows).foldr (epoch pp) <|
  .round (proved COMMITMENT (handed pp)) fun _ =>
  .round (proved EVIDENCE fun held => held.bytes (commitmentAt pp)) fun _ =>
  .last fun view => check pp x view.held

/-- **Network attestation's run over one monitoring period as a spec**, under the check's id: the statement is what
the check publishes (`Core.Protocol.outputs`), the prover is given nothing, and the attester what it observes of the
link. -/
def spec : Spec where
  id := protocol.id
  Params := Params
  Statement := Json
  Input := Unit
  parties := [.prover, ATTESTER, .verifier]
  order := order

def hosted : Hosted where
  spec := spec
  params := decodeParams
  statement j := pure j
  input _ := pure ()

/-! Two epochs from `first` = 3, the one listed entry's stretch from 1: the heads name the session's numbers 2 and 3,
and the order's places. -/

private def TOY : Checked :=
  ⟨#[], #[], 3, 1, "eth0", Lms.deployed, #[⟨⟨Array.replicate 8 1⟩, ⟨Array.replicate 32 2⟩, 1⟩], "",
    .rows ⟨0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 2, none, none, none, false⟩ .empty ⟨0, 0, 0, 0, 0, 0⟩, 2, none⟩

private def TOY_PP : Params := ⟨Json.null, TOY⟩

#guard number TOY 0 == 2 && number TOY 1 == 3
#guard (head TOY 1).compress == "{\"link\":\"eth0\",\"window\":3}"
#guard commitmentAt TOY_PP == 21 && evidenceAt TOY_PP == 22 && epochAt 1 + EPOCH == commitmentAt TOY_PP

/-! The evidence the verifier assembles: the prover's answers beside the attester's certificates and registrations for
each epoch, and its starts; an answer past the epochs with none of the attester's, and no `"starts"` where the attester
sent none. A prover's evidence or an attester's message that does not read is refused by name. -/

private def at_ (bytes : String) : Option Core.Stamped := some ⟨bytes.toUTF8, 0⟩

private def toyHeld (starts part : String) : Held := Id.run do
  let mut held : Held := Array.replicate (evidenceAt TOY_PP + 1) none
  held := held.set! START_AT (at_ starts)
  for i in [0:2] do
    for j in [0:3] do
      held := held.set! (epochAt i + CERTIFICATES_IN + j) (at_ s!"\{\"c\":{10 * i + j}}")
    held := held.set! (epochAt i + REGISTRATION_IN) (at_ s!"[\{\"r\":{i}}]")
  held.set! (evidenceAt TOY_PP) (at_ part)

private def evidenceText (starts part : String) : Option String :=
  (evidence TOY_PP (toyHeld starts part)).toOption.bind fun b => String.fromUTF8? b

#guard evidenceText "[{\"s\":0}]" "{\"audits\":[7],\"windows\":[0,1]}" == some
  ("{\"audits\":[7],\"starts\":[{\"s\":0}],\"windows\":[" ++
    "{\"answer\":0,\"certificates\":[{\"c\":0},{\"c\":1},{\"c\":2}],\"registrations\":[{\"r\":0}]}," ++
    "{\"answer\":1,\"certificates\":[{\"c\":10},{\"c\":11},{\"c\":12}],\"registrations\":[{\"r\":1}]}]}")
#guard evidenceText "[]" "{\"audits\":[],\"windows\":[0,1,2]}" == some
  ("{\"audits\":[],\"windows\":[" ++
    "{\"answer\":0,\"certificates\":[{\"c\":0},{\"c\":1},{\"c\":2}],\"registrations\":[{\"r\":0}]}," ++
    "{\"answer\":1,\"certificates\":[{\"c\":10},{\"c\":11},{\"c\":12}],\"registrations\":[{\"r\":1}]}," ++
    "{\"answer\":2,\"certificates\":[],\"registrations\":[]}]}")

private def refusal (starts part : String) : String :=
  match evidence TOY_PP (toyHeld starts part) with
  | .error e => e
  | .ok _ => ""

#guard (refusal "[]" "{\"windows\":[]}").startsWith PART
#guard (refusal "[]" "{\"audits\":[],\"windows\":[],\"x\":0}").startsWith PART
#guard (refusal "[]" "not json").startsWith PART
#guard (refusal "{}" "{\"audits\":[],\"windows\":[]}").startsWith s!"{UNREAD}: message {START_AT}"
#guard (refusal "[ ]" "{\"audits\":[],\"windows\":[]}").startsWith s!"{UNREAD}: message {START_AT}"

end NetworkVerifier.RunSpec
