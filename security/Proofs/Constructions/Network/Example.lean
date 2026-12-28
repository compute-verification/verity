import Lms.Sign
import Proofs.Constructions.Network.Graph
import verity.protocols.Encoding

/-!
# Network accounting: two runs of the graph

The smallest unit the check admits: one egress link, one window of one bucket of one slot, one-byte frames, and a toy
signature of height 1. The declaration states one frame. The attester signs the frame it saw: the run where that is the
declared one is accepted, and the run where it is another is rejected.

The runs are checked by evaluation (`#guard`), not by the kernel. Every message crosses the deployed boundary as bytes.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network.Example

open Rounds Rounds.Execution
open NetworkVerifier (Direction recordHead certificateDigest certificateMessage)
open NetworkVerifier.Check (Params Certified)

/-- The attester's one input: the grid it saw leave in the window. -/
inductive Ask : Party → Type → Type
  | seen : Ask "attester" NetworkVerifier.Records.RawGrid

def bits (b : ByteArray) : Message := List.ofFn (Verity.bitsOfBytes b)

/-- The attester's key, of a constant seed. -/
def key : Except String Lms.PrivateKey := do
  Lms.keygen (← Lms.Params.make 8 8 1 true) ⟨Array.replicate 8 0⟩

def params : Params where
  egress := #["out"]
  ingress := #[]
  windows := 1
  grid := ⟨1, 1, 1, 1, 1⟩
  ingressGrid := ⟨1, 1, 1, 1, 1⟩
  syncSet := ⟨[0], [1], by decide, by decide, fun ρ h => by rw [List.mem_singleton.mp h]; decide, by simp, by simp⟩
  lms := ⟨8, 8, 1⟩
  key := (key.toOption.map (·.publicKey)).getD .empty
  session := ⟨Array.replicate 32 0⟩

/-- The record the attester signs of a grid. -/
def sign (grid : NetworkVerifier.Records.RawGrid) : Except String Certified := do
  let k ← key
  let eg ← NetworkVerifier.parametersDigest params.grid (some (NetworkVerifier.Check.manifestSet params.syncSet))
  let head ← recordHead "out" .egress 0 grid none params.grid eg true
  let salt : ByteArray := ⟨Array.replicate 64 0⟩
  let digest := certificateDigest salt (← head.digest)
  let m ← certificateMessage k.I params.session "out" .egress 0 digest
  pure ⟨head, salt, ⟨k.I, "out", .egress, 0, digest, (← Lms.signAt k 0 m).encode⟩⟩

/-- A signed record's bytes, as `NetworkVerifier.Records.commitmentOf` reads them. -/
def encode (r : Certified) : Except String ByteArray := do
  let k := r.certificate
  let body := (← r.head.encode) ++ r.salt ++ (← NetworkVerifier.uBE 2 k.keyId.size "len(I)") ++ k.keyId ++
    (← NetworkVerifier.text k.link "link") ++ (← NetworkVerifier.uBE 1 k.direction.code "direction") ++
    (← NetworkVerifier.uBE 8 k.window "window") ++ k.digest ++
    (← NetworkVerifier.uBE 4 k.signature.size "len(signature)") ++ k.signature
  pure ((← NetworkVerifier.uBE 1 2 "kind") ++ (← NetworkVerifier.uBE 8 body.size "len(body)") ++ body)

/-- The honest attester: the bytes of the record it signs of what it saw. -/
def observe (grid : NetworkVerifier.Records.RawGrid) : Message :=
  ((sign grid >>= encode).toOption.map bits).getD []

/-- One frame, the byte `x`. -/
def frame (x : UInt8) : NetworkVerifier.Records.RawGrid := #[#[some ⟨#[x]⟩]]

/-- The developer declares the one frame `0x61`, handed at bucket 0. -/
def declaration : Message := bits "{\"links\":[{\"frames\":[[\"61\",0,0]],\"syncs\":[[0,1,1]]}]}".toUTF8

def graph : Graph Ask 1 := attested .bytes params "attester" "verifier" .seen observe

/-- The parties' inputs where the frame `x` left. The prover answers no turn: its one message is the declaration. -/
def answers (x : UInt8) : Rounds.Execution.Answers Ask := ⟨"prover", fun _ => fun | .seen => some (frame x), fun _ => none⟩

/-- The verdict of the run where the frame `x` left. -/
def verdict (x : UInt8) : Option Message := ((play (answers x) graph fun _ => some declaration).run []).1 ()

-- The declared frame left: accepted.
#guard verdict 0x61 == some [true]
-- Another frame left: rejected.
#guard verdict 0x62 == some [false]

-- The attester's turn read no message, and the verifier's read the declaration and the report.
#guard ((play (answers 0x61) graph fun _ => some declaration).run []).2 ==
  deliveries "attester" "verifier" declaration (observe (frame 0x61)) 0 0

/-- **The accepted run is one `attested_accepted` speaks of**, given the verdict the guard evaluates. -/
theorem played_accepts (yes : verdict 0x61 = some [true]) :
    ∃ opening c report i j, Boundary.bytes.opening declaration = some opening ∧ Boundary.bytes.records report = some c ∧
      (∃ pub prof, NetworkVerifier.Records.protocol.check params c opening = .accept pub prof) ∧
      ((play (answers 0x61) graph fun _ => some declaration).run []).2 =
        deliveries "attester" "verifier" declaration report i j ∧
      Sent (answers 0x61) "attester" .seen observe i report :=
  attested_accepted (a := answers 0x61) (by simp [answers]) (played (answers 0x61) graph fun _ => some declaration) yes

end Verity.Constructions.Network.Example
