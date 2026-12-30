module

public import Proofs.Constructions.PearlPlus.Prove
public import Properties.Pouw.PearlPlus.Witnesses
meta import Proofs.Constructions.PearlPlus.Prove
meta import Properties.Pouw.PearlPlus.Witnesses

/-!
# The prover on the recorded test tile

`Properties.Pouw.PearlPlus.testManifest` holds the Python prover's digests of one 1 × 128 × 1 call under zero hiding salts.
On the same rows and coins the Lean prover gives a manifest the check loads as the same pass, by evaluation.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove.Recorded

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

def bytes (count value : Nat) : ByteArray := ⟨Array.replicate count value.toUInt8⟩

/-- The BF16 words of a row of FP32 words. -/
def narrow (row : ByteArray) : ByteArray :=
  ⟨(Array.range (row.size / 4)).flatMap fun i => #[row[4 * i + 2]!, row[4 * i + 3]!]⟩

def declared : Declared := { draws := 1, scheme := { kMin := 128, tileM := 1, tileN := 1 } }
def zeros : Tapes := ⟨fun _ => bytes 192 0, fun _ _ => bytes 192 0⟩
def challenge : ByteArray := bytes 32 0x11 ++ bytes 192 0 ++ bytes 32 0x22 ++ bytes 192 0
def one : Workload := { operands := [⟨0, 1, 128, narrow testRowB⟩], passes := [[⟨0, 1, narrow testRowA⟩]] }

/-- The digests of a loaded pass, with its salt. -/
def digests (p : Pass) : List ByteArray :=
  [p.salt, p.weightsRoot, p.transcriptRoot, p.recordsRoot] ++ p.weightRoots.map (·.2) ++ p.rootsA ++ p.yRoots.map (·.getD .empty)

#guard
  match coins challenge >>= fun c => do pure (c.1, ← retained id declared one zeros c) with
  | .error _ => false
  | .ok (c, passes) =>
    c.root == honestCoins.root && match passes with
      | [r] => ((load honestCoins r.manifest).toOption.map digests) == some (digests testPass)
      | _ => false

end Verity.Constructions.PearlPlus.Prove.Recorded
