import Proofs.Constructions.Pouw.Prove.Record

/-!
# Two runs

`honest` is the least workload the served scheme credits at k = 1,024: one pass of one call of 16 rows on one fixed operand
of 64 rows, one tile. `wrong` commits one wrong word of C̃ in the second of two tiles.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Prove

open PouwCommit PouwVerifier.PearlPlus
open FlockSoundness.Randomness (stream)
open Lean (Json)

/-- `count` BF16 words: each the sum of four signed bytes of the stream `name`, a sequence near a normal one. -/
def values (name : String) (count : Nat) : Except String ByteArray := do
  let raw := stream "pearl values".toUTF8 [.str name] (4 * count)
  let mut out := ByteArray.emptyWithCapacity (2 * count)
  for i in [0:count] do
    let x := (List.range 4).foldl (fun (s : Int) j => s + raw[4 * i + j]!.toNat - 127) 0
    let w ← Words.toBf16 (Words.ofInt x)
    out := out.push w.toUInt8 |>.push (w >>> 8).toUInt8
  pure out

/-- One pass of one call: `m` rows of A on one fixed operand of `n` rows, `k` channels. -/
def workload (m k n : Nat) : Except String Workload := do
  pure { operands := [⟨0, n, k, ← values "B" (n * k)⟩], passes := [[⟨0, m, ← values "A" (m * k)⟩]] }

/-- The hiding salts under fixed secrets, one for the operands and one a pass. A real prover's secrets are fresh. -/
def tapes : Tapes where
  operands := tape "operands' secret".toUTF8
  passes s := tape ("pass secret ".toUTF8 ++ be8 s)

/-- The verifier's first message: any 224 bytes. -/
def challenge : ByteArray := stream "challenge".toUTF8 [] CHALLENGE_BYTES

/-- The sample's source numbered `i`: any 32 bytes, the width the deployed verifier draws. -/
def source (i : Nat) : ByteArray := stream "sample".toUTF8 [.int i] 32

/-- The deployed check on a run's bytes, as its verdict, tied to the window record `tie` where there is one. -/
def verdict (d : Declared) (challenge ticket sample evidence : ByteArray) (tie : Option Json := none)
    (ofRecord : Bool := false) : Except String RunAnswer := do
  let .arr manifests ← Core.canonicalJson ticket | throw "the ticket is a list"
  let input : Input :=
    { coins := (← epoch challenge).1, manifests := manifests.toList, draws := d.draws, source := some sample,
      testInstance := d.scheme != {}, tie, ofRecord }
  let blobs ← unframed evidence
  let e ← Protocol.evidenceOf blobs[0]!
  let c : Protocol.Commitment :=
    { manifests := manifests.toList, record := .empty, window := .null, windowDigest := .empty, rounds := none,
      dropped := [], bytes := .empty }
  match plan input with
  | .error _ => pure (check input fun _ _ => throw "no plan")
  | .ok pl => pure (check input (Protocol.opener c e (Core.Blobs.ofArray (blobs.extract 1 blobs.size)) pl))
where
  /-- The byte strings `framed` joined. -/
  unframed (b : ByteArray) : Except String (Array ByteArray) := do
    let mut out := #[]
    let mut at_ := 0
    for _ in [0:b.size] do
      if at_ < b.size then
        let n := (b.extract at_ (at_ + 8)).foldl (fun n x => n * 256 + x.toNat) 0
        out := out.push (b.extract (at_ + 8) (at_ + 8 + n))
        at_ := at_ + 8 + n
    pure out

/-- `verdict` on a ticket of `commitRecorded`, the record assembled from it and the declaration's part. -/
def recordedVerdict (d : Declared) (declaration : Json) (challenge ticket sample evidence : ByteArray)
    (ofRecord : Bool := false) : Except String RunAnswer := do
  let j ← Core.canonicalJson ticket
  let (some manifests, some (.arr entries)) := (get? j "manifests", get? j "registered")
    | throw "the ticket is manifests and entries"
  verdict d challenge (← Flock.canon manifests).toUTF8 sample evidence (some (← assemble declaration entries)) ofRecord

/-- The product with the lowest bit of C̃'s word at (0, 64) flipped, the first word of the second tile. -/
def flipped (c : Computed) : Computed :=
  let row := c.product.words.c[0]!
  { c with product := { c.product with words := { c.product.words with
      c := c.product.words.c.set! 0 (row.set! 64 (row[64]! ^^^ 1)) } } }

end Verity.Constructions.Pouw.Prove
