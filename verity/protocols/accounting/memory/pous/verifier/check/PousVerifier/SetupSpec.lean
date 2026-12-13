/-
PoUS's setup as a spec, run once before the period: the prover commits to `W`, the verifier flips the salt after the
commitment, the prover's device sends `C*` segment by segment, and the verifier publishes what the setup check
(`SetupProtocol.check`) publishes, which its device keeps. PoUS's run and PoUB's registration take it as `setup`.
-/
module

public import PousVerifier.SetupProtocol
public import CoreProtocol.ProtocolSpec
meta import PousVerifier.SetupProtocol
meta import CoreProtocol.ProtocolSpec

@[expose] public section

namespace PousVerifier.SetupSpec

open Lean (Json)
open Flock (V)
open Core (Held Order Spec Hosted)

/-- The prover's device's function the spec names: handed the salt and a segment's index (`INDEX` bytes, the most
significant first), it gives that segment of `C*` in the form `SetupProtocol.evidence` reads one. -/
def SEGMENT : String := "segment"

def INDEX : Nat := 4

/-! The places of the order's rounds. -/

def COMMITMENT_AT : Nat := 0

def SALT_AT : Nat := 1

/-- The place of segment 0; segment `s` is at `SEGMENT_AT + s`, and what the verifier publishes follows the last. -/
def SEGMENT_AT : Nat := 2

/-- The most bytes of a segment of `C*`: its block count, then each block after its length. -/
def segmentMost (q : P2.Params) : Nat := 4 + q.blocksPerSegment * (4 + q.blockBytes)

def segmentRefusal (s : Nat) (why : String) : String := s!"segment {s} of C*: not one segment: {why}"

/-- `C*` in the form `SetupProtocol.evidence` reads, from the segments' messages the verifier holds. A message that is
not one segment in that form is refused by name (`segmentRefusal`). -/
def cStar (q : P2.Params) (held : Held) : V ByteArray :=
  (List.range q.segments).foldlM (fun out s => do
    let m := held.bytes (SEGMENT_AT + s)
    match SetupProtocol.evidence (Prim.beOfNat 1 4 ++ m) with
    | .ok _ => pure (out ++ m)
    | .error why => throw (segmentRefusal s why)) (Prim.beOfNat q.segments 4)

/-- What the setup publishes, as canonical JSON (`SetupProtocol.Public.toJson`): the setup protocol's answer on the
manifest, the prover's commitment and the salt, and `C*`. Where it does not accept, its refusal
(`Core.Protocol.refusal`). -/
def published (q : P2.Params) (held : Held) : V ByteArray := do
  let a := SetupProtocol.protocol.answer (← Commit.manifest q) (held.bytes COMMITMENT_AT ++ held.bytes SALT_AT)
    (← cStar q held)
  match a.verdict, a.published with
  | .accept, some pub => pure (← Flock.canon pub).toUTF8
  | _, _ => throw (Core.Protocol.refusal a)

/-- Segment `s`: the prover's device answers the salt and the index with the segment (`SEGMENT`). -/
def segment (q : P2.Params) (s : Nat) (next : Order ByteArray) : Order ByteArray :=
  .round { sender := .prover, receivers := [.verifier], size := segmentMost q, exact := false, program := some SEGMENT,
           compute := fun view => pure (view.held.bytes SALT_AT ++ Prim.beOfNat s INDEX) } fun _ =>
  next

/-- **The setup's order.** The prover sends its commitment to `W`, which it is given. The verifier flips the salt
after it and sends it. The prover's device sends `C*`, one message a segment (`segment`). The verifier sends the
prover what the setup publishes (`published`), which its device keeps, and its last round accepts. -/
def order (q : P2.Params) (_ : Unit) : Order ByteArray :=
  .round { sender := .prover, receivers := [.verifier], size := SetupProtocol.W_COMMITMENT_BYTES,
           compute := fun view => pure view.given } fun _ =>
  .round (.random .verifier [.prover] Keys.SALT_BYTES) fun _ =>
  (List.range q.segments).foldr (segment q) <|
  .round { sender := .verifier, receivers := [.prover], size := Core.Protocol.MOST, exact := false, kept := true,
           compute := fun view => published q view.held } fun _ =>
  .last fun _ => pure ()

/-- **PoUS's setup as a spec**, under the setup protocol's id: its parameters are the codec's manifest, it has no
statement, since what it publishes depends on the salt, and the prover is given its commitment to `W`. -/
def spec : Spec where
  id := SetupProtocol.ID
  Params := P2.Params
  Statement := Unit
  Input := ByteArray
  parties := [.prover, .verifier]
  order := order

def hosted : Hosted where
  spec := spec
  params := SetupProtocol.params
  statement _ := pure ()
  input := pure

/-! At the setup `SetupProtocol` checks, the verifier publishes the root Python's setup gives; with one block changed,
it refuses with the setup protocol's own refusal; a segment's message with a byte after the segment is refused by
name. -/

private def TOY : P2.Params := ⟨64, 189, 2, 1⟩

private def bytesOf (hex : String) : ByteArray := (Flock.unhex hex).toOption.getD .empty

private def segmentOf (blocks : Array String) : ByteArray :=
  let e := SetupProtocol.encodeEvidence #[blocks.map bytesOf]
  e.extract 4 e.size

/-- What the verifier holds once the segment `seg` reached it. -/
private def verifierHeld (seg : ByteArray) : Held :=
  let c := bytesOf SetupProtocol.COMMITMENT
  #[some ⟨c.extract 0 SetupProtocol.W_COMMITMENT_BYTES, 0⟩,
    some ⟨c.extract SetupProtocol.W_COMMITMENT_BYTES c.size, 0⟩, some ⟨seg, 0⟩]

#guard match published TOY (verifierHeld (segmentOf SetupProtocol.HONEST)) with
  | .ok bytes => ((Core.canonicalJson bytes).toOption.map (·.getObjValD "root")) == some (.str SetupProtocol.ROOT)
  | .error _ => false

private def CHANGED : Array String := #["03c7dc4c7c6466f3", "16f7feeb615c1874"]

#guard match published TOY (verifierHeld (segmentOf CHANGED)), Commit.manifest TOY with
  | .error why, .ok manifest =>
    why == Core.Protocol.refusal (SetupProtocol.protocol.answer manifest (bytesOf SetupProtocol.COMMITMENT)
      (SetupProtocol.encodeEvidence #[CHANGED.map bytesOf]))
  | _, _ => false

#guard match published TOY (verifierHeld (segmentOf SetupProtocol.HONEST |>.push 0)) with
  | .error why => why == segmentRefusal 0 "1 bytes follow the last segment"
  | .ok _ => false

end PousVerifier.SetupSpec
