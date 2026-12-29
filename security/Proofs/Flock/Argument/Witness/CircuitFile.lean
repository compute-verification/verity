import Proofs.Flock.SessionLoop.Concrete.Inputs
import Proofs.Flock.SessionLoop.Concrete.Sizes
import Proofs.Flock.Soundness.Refine.Walk

/-!
# A circuit file with a committed output, and what `HmOut.parseCommit` makes of it

The file of one unit, `copy16` (`FlockDeploy.Concrete.unitLaid`: 16 input bits copied to 16 output bits), whose input
row `x` and output row `out` are both `hm96-sha512/row/v1` rows hashed in the circuit: `FlockDeploy.Concrete`'s file with
a second row, a second `hm96` slot and the bindings the served statement `verity/flock-circuit` reads. The verifier's two
fixed nets are the parameters `ls` and `lh`, so that no term here asks the kernel to build them.

`parse_circ` walks `HmRow.parse` on the file's bytes (`bytesH`) to the circuit `circ`, and `commit_circ` is
`HmOut.parseCommit`'s. Their hypotheses are the facts `FixedNetsBuild` gives of the two nets, the file's two digests and
the canonical forms the parse compares.
-/

set_option autoImplicit false
set_option maxHeartbeats 0 -- the walks below step through the parse and leave closed checks to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock RecDeploy.VStarNets FlockVBridge.Names FlockDeploy.Concrete
open Lean (Json)

/-- The file's META line, past `META `. -/
def metaH : List Char :=
  ['{', '"', 'f', 'o', 'r', 'm', 'a', 't', '"', ':', '"', 'f', 'l', 'o', 'c', 'k', '-', 'c', 'i', 'r', 'c', 'u', 'i',
   't', '"', ',', '"', 's', 't', 'a', 't', 'e', 'm', 'e', 'n', 't', '"', ':', '"', 'v', 'e', 'r', 'i', 't', 'y', '/',
   'f', 'l', 'o', 'c', 'k', '-', 'c', 'i', 'r', 'c', 'u', 'i', 't', '"', ',', '"', 's', 'c', 'h', 'e', 'm', 'e', '"',
   ':', '"', 'f', 'r', 'a', 'm', 'e', '-', 'v', '3', '-', 's', 'h', 'a', '5', '1', '2', '/', 'h', 'm', '9', '6', '-',
   's', 'h', 'a', '5', '1', '2', '"', ',', '"', 'r', 'o', 'w', '_', 's', 'c', 'h', 'e', 'm', 'a', '"', ':', '"', 'h',
   'm', '9', '6', '-', 's', 'h', 'a', '5', '1', '2', '/', 'r', 'o', 'w', '/', 'v', '1', '"', ',', '"', 'p', 'r', 'o',
   'g', 'r', 'a', 'm', '_', 's', 'h', 'a', '5', '1', '2', '"', ':', '"', 'a', 'f', '7', '1', '0', '5', '3', '5', '4',
   'e', 'a', '9', '7', '1', '3', 'b', 'f', '1', '0', 'e', '7', '7', '1', '8', '5', '9', '5', '2', '6', 'a', '7', '3',
   'b', '9', 'b', '9', '1', 'e', '4', 'b', 'a', '7', '3', 'd', '8', 'd', 'f', '3', '5', '6', 'd', '8', '5', '7', 'f',
   'a', 'd', '3', '6', '4', '3', '2', '7', '6', '5', 'a', '9', 'a', '8', '3', '2', '6', 'b', '2', '8', '6', '9', '7',
   'd', '6', '1', 'e', '2', 'f', '0', 'a', '1', 'b', '1', 'c', '1', '0', 'c', '8', '4', '9', 'c', 'e', '5', '5', '2',
   '1', '5', 'f', 'f', 'b', '9', '8', 'a', 'd', '5', '7', '5', '1', 'd', 'f', 'e', '0', '8', '0', '8', 'f', 'f', '9',
   '9', '9', 'a', 'e', '"', ',', '"', 'p', 'a', 'r', 't', 'i', 't', 'i', 'o', 'n', '"', ':', '{', '"', 'r', 'u', 'l',
   'e', '"', ':', '"', 'f', 'l', 'o', 'c', 'k', '-', 'c', 'i', 'r', 'c', 'u', 'i', 't', '/', 'u', 'n', 'i', 't', '-',
   'c', 'o', 'v', 'e', 'r', '/', 'v', '0', '"', ',', '"', 'd', 'i', 'g', 'e', 's', 't', '"', ':', '"', 'a', 'f', '7',
   '1', '0', '5', '3', '5', '4', 'e', 'a', '9', '7', '1', '3', 'b', 'f', '1', '0', 'e', '7', '7', '1', '8', '5', '9',
   '5', '2', '6', 'a', '7', '3', 'b', '9', 'b', '9', '1', 'e', '4', 'b', 'a', '7', '3', 'd', '8', 'd', 'f', '3', '5',
   '6', 'd', '8', '5', '7', 'f', 'a', 'd', '3', '6', '4', '3', '2', '7', '6', '5', 'a', '9', 'a', '8', '3', '2', '6',
   'b', '2', '8', '6', '9', '7', 'd', '6', '1', 'e', '2', 'f', '0', 'a', '1', 'b', '1', 'c', '1', '0', 'c', '8', '4',
   '9', 'c', 'e', '5', '5', '2', '1', '5', 'f', 'f', 'b', '9', '8', 'a', 'd', '5', '7', '5', '1', 'd', 'f', 'e', '0',
   '8', '0', '8', 'f', 'f', '9', '9', '9', 'a', 'e', '"', '}', ',', '"', 'p', 'o', 'r', 't', 's', '"', ':', '[', '[',
   '"', 'x', '"', ',', '6', '4', ',', '1', ']', ',', '[', '"', 'o', 'u', 't', '"', ',', '6', '4', ',', '1', ']', ']',
   ',', '"', 'i', 'n', 'p', 'u', 't', '_', 'p', 'o', 'r', 't', 's', '"', ':', '1', ',', '"', 'r', 'o', 'w', 's', '"',
   ':', '[', '{', '"', 'p', 'r', 'e', 'f', 'i', 'x', '"', ':', '"', '7', '6', '6', '5', '7', '2', '6', '9', '7', '4',
   '7', '9', '2', 'f', '7', '3', '6', '8', '6', '1', '3', '5', '3', '1', '3', '2', '2', 'd', '7', '2', '6', 'f', '7',
   '7', '2', 'f', '7', '6', '3', '1', '0', '0', '0', '1', '1', '0', '0', '0', '0', '0', '0', '0', '4', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '"', ',', '"', 'm', 'i', 'd', 's',
   't', 'a', 't', 'e', '"', ':', '[', '"', '4', '1', '9', '9', 'd', 'c', '1', 'e', '3', 'a', '1', '0', '2', '5', 'e',
   'f', '"', ',', '"', 'a', '8', '0', 'd', 'a', '3', '3', '0', '0', '9', 'a', '5', '3', 'd', 'f', 'b', '"', ',', '"',
   'e', '2', '2', 'a', 'c', '9', '2', '0', 'c', 'b', '4', 'e', 'f', '1', 'e', '1', '"', ',', '"', '5', '4', 'a', '9',
   '1', '7', 'b', '5', 'e', '1', 'c', '9', 'e', '4', 'e', 'f', '"', ',', '"', '0', '8', '6', 'b', '1', '4', '2', '3',
   '7', '0', '3', '8', 'b', '3', '1', '4', '"', ',', '"', 'f', 'e', 'e', '5', '5', '4', 'c', 'e', 'e', 'f', '1', 'b',
   '8', 'e', '9', 'e', '"', ',', '"', 'a', '2', 'd', 'c', '2', 'a', 'e', '8', 'd', '9', '9', '7', '3', 'b', '0', 'f',
   '"', ',', '"', '1', '3', 'f', '4', '4', '4', 'b', '0', '5', '0', '1', 'f', '9', '7', 'c', 'a', '"', ']', ',', '"',
   'p', 'a', 'd', '"', ':', '"', '8', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '8', '0', '0', '"', '}', ',', '{', '"', 'p', 'r', 'e', 'f', 'i', 'x', '"', ':', '"',
   '7', '6', '6', '5', '7', '2', '6', '9', '7', '4', '7', '9', '2', 'f', '7', '3', '6', '8', '6', '1', '3', '5', '3',
   '1', '3', '2', '2', 'd', '7', '2', '6', 'f', '7', '7', '2', 'f', '7', '6', '3', '1', '0', '0', '0', '1', '1', '0',
   '0', '0', '0', '0', '0', '0', '4', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '"', ',', '"', 'm', 'i', 'd', 's', 't', 'a', 't', 'e', '"', ':', '[', '"', '4', '1', '9', '9', 'd',
   'c', '1', 'e', '3', 'a', '1', '0', '2', '5', 'e', 'f', '"', ',', '"', 'a', '8', '0', 'd', 'a', '3', '3', '0', '0',
   '9', 'a', '5', '3', 'd', 'f', 'b', '"', ',', '"', 'e', '2', '2', 'a', 'c', '9', '2', '0', 'c', 'b', '4', 'e', 'f',
   '1', 'e', '1', '"', ',', '"', '5', '4', 'a', '9', '1', '7', 'b', '5', 'e', '1', 'c', '9', 'e', '4', 'e', 'f', '"',
   ',', '"', '0', '8', '6', 'b', '1', '4', '2', '3', '7', '0', '3', '8', 'b', '3', '1', '4', '"', ',', '"', 'f', 'e',
   'e', '5', '5', '4', 'c', 'e', 'e', 'f', '1', 'b', '8', 'e', '9', 'e', '"', ',', '"', 'a', '2', 'd', 'c', '2', 'a',
   'e', '8', 'd', '9', '9', '7', '3', 'b', '0', 'f', '"', ',', '"', '1', '3', 'f', '4', '4', '4', 'b', '0', '5', '0',
   '1', 'f', '9', '7', 'c', 'a', '"', ']', ',', '"', 'p', 'a', 'd', '"', ':', '"', '8', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
   '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '8', '0', '0', '"', '}', ']', ',',
   '"', 'r', 'o', 'w', '_', 'k', 'e', 'y', '_', 's', 'h', 'a', '5', '1', '2', '"', ':', '"', 'a', 'f', 'c', '5', 'a',
   '6', '0', 'c', '8', '5', 'd', '8', 'a', 'a', '7', '5', 'c', 'b', '4', 'c', '7', 'f', '7', '2', '6', '5', '8', '8',
   'd', '2', '9', '9', 'a', '1', '7', '1', '2', 'e', '1', 'c', '6', 'a', '6', '2', '1', 'f', '0', '9', 'c', 'a', '6',
   '4', '8', '0', '9', 'a', '5', 'f', 'e', 'd', 'd', '7', '4', '4', 'a', '0', 'f', '6', 'b', '0', '2', '0', '1', 'd',
   '0', '5', 'e', '8', '2', 'b', '2', '9', 'c', 'd', '5', 'b', '2', '7', '4', 'e', '6', 'c', '2', '9', '6', '7', '0',
   'c', 'd', '4', 'e', '4', 'a', 'b', '1', '0', '8', '3', '1', '9', '1', '1', 'f', 'b', '1', 'f', '9', 'e', '0', 'c',
   '7', '0', '1', '9', 'd', 'f', '2', '2', '"', ',', '"', 'k', '_', 'l', 'o', 'g', '"', ':', '2', '2', ',', '"', 'v',
   'u', 's', '_', 'p', 'e', 'r', '_', 'b', 'l', 'o', 'c', 'k', '"', ':', '1', ',', '"', 'u', 'n', 'i', 't', 's', '_',
   'p', 'e', 'r', '_', 'v', 'u', '"', ':', '1', ',', '"', 'm', 'a', 's', 'k', '_', 'l', 'o', 'g', '"', ':', '1', '4',
   ',', '"', 'r', 'a', 'n', 'g', 'e', 's', '"', ':', '[', '{', '"', 't', 'y', 'p', 'e', '"', ':', '"', 'u', 'n', 'i',
   't', '"', ',', '"', 'n', 'e', 't', '"', ':', '"', 'h', 'm', '9', '6', '"', ',', '"', 's', 'l', 'o', 't', '_', 'l',
   'o', 'g', '"', ':', '1', '8', ',', '"', 'p', 'o', 's', '0', '"', ':', '0', ',', '"', 'c', 'o', 'u', 'n', 't', '"',
   ':', '2', '}', ',', '{', '"', 't', 'y', 'p', 'e', '"', ':', '"', 'u', 'n', 'i', 't', '"', ',', '"', 'n', 'e', 't',
   '"', ':', '"', 's', 'h', 'a', '5', '1', '2', 'x', '3', '"', ',', '"', 's', 'l', 'o', 't', '_', 'l', 'o', 'g', '"',
   ':', '1', '8', ',', '"', 'p', 'o', 's', '0', '"', ':', '2', ',', '"', 'c', 'o', 'u', 'n', 't', '"', ':', '1', '}',
   ',', '{', '"', 't', 'y', 'p', 'e', '"', ':', '"', 'u', 'n', 'i', 't', '"', ',', '"', 'n', 'e', 't', '"', ':', '"',
   'u', 'n', 'i', 't', '"', ',', '"', 's', 'l', 'o', 't', '_', 'l', 'o', 'g', '"', ':', '9', ',', '"', 'p', 'o', 's',
   '0', '"', ':', '1', '5', '3', '6', ',', '"', 'c', 'o', 'u', 'n', 't', '"', ':', '1', '}', ',', '{', '"', 't', 'y',
   'p', 'e', '"', ':', '"', 'm', 'a', 's', 'k', '"', ',', '"', 's', 'l', 'o', 't', '_', 'l', 'o', 'g', '"', ':', '1',
   '4', ',', '"', 'p', 'o', 's', '0', '"', ':', '4', '9', ',', '"', 'c', 'o', 'u', 'n', 't', '"', ':', '1', '}', ']',
   ',', '"', 'l', 'e', 'a', 'v', 'e', 's', '_', 'i', 'n', '"', ':', '[', '[', '0', ']', ']', ',', '"', 'l', 'e', 'a',
   'v', 'e', 's', '_', 'o', 'u', 't', '"', ':', '[', '[', '0', ']', ']', ',', '"', 'd', 'u', 'm', 'm', 'y', '"', ':',
   '{', '"', 'b', 'c', '"', ':', '[', '"', '0', 'e', '9', '0', '3', '9', '3', '8', '1', 'b', 'b', 'b', '6', 'a', '2',
   '2', 'd', '1', 'a', '1', '7', 'c', 'c', 'c', 'd', '3', '7', '8', '8', '8', '7', 'b', '1', '2', '4', '4', 'e', '9',
   'c', '6', '8', 'e', '6', '1', '7', '7', '8', '8', '8', '3', '0', '8', '2', '5', 'f', '6', '5', '8', 'b', '1', '6',
   '0', 'b', 'e', '1', '2', '4', 'f', '7', '1', '6', 'c', '4', '8', '3', '0', '5', 'a', '7', '4', '0', 'd', '6', '5',
   'f', 'f', 'c', '2', '5', '0', '4', 'd', '7', 'd', '7', '4', '0', '0', '0', '9', '9', 'e', '7', '8', '6', 'c', 'c',
   '8', '8', 'b', '9', '9', '5', '3', '0', '5', '3', '3', '4', 'a', '9', '0', '1', '1', '9', '0', 'd', 'f', '8', '7',
   'a', '4', 'f', 'a', 'b', '0', '6', '0', '4', '7', '4', 'd', 'e', 'c', '4', 'e', '8', '3', '0', '6', '2', '2', 'e',
   '6', '8', '7', '4', 'd', '3', '4', '7', '2', '3', '6', '2', '7', '4', '0', 'd', 'b', 'd', '9', '7', 'c', '1', '5',
   '5', '4', 'b', '9', '4', 'a', '9', 'f', '5', '7', '2', '6', 'd', 'f', '8', '8', '7', '5', '8', '4', '3', '4', '4',
   'b', '1', '7', '5', 'a', '3', '8', 'b', '4', 'a', 'e', 'a', '5', '7', 'b', '8', '7', '3', '6', 'b', 'b', '1', '1',
   'f', 'e', 'c', '4', 'd', '8', '7', '5', '5', 'c', '4', '2', '4', '2', 'c', '0', 'c', '7', 'b', '9', '9', 'b', '2',
   '3', '9', 'c', '7', 'c', '1', '6', 'd', '3', '3', 'c', '"', ',', '"', '0', 'e', '9', '0', '3', '9', '3', '8', '1',
   'b', 'b', 'b', '6', 'a', '2', '2', 'd', '1', 'a', '1', '7', 'c', 'c', 'c', 'd', '3', '7', '8', '8', '8', '7', 'b',
   '1', '2', '4', '4', 'e', '9', 'c', '6', '8', 'e', '6', '1', '7', '7', '8', '8', '8', '3', '0', '8', '2', '5', 'f',
   '6', '5', '8', 'b', '1', '6', '0', 'b', 'e', '1', '2', '4', 'f', '7', '1', '6', 'c', '4', '8', '3', '0', '5', 'a',
   '7', '4', '0', 'd', '6', '5', 'f', 'f', 'c', '2', '5', '0', '4', 'd', '7', 'd', '7', '4', '0', '0', '0', '9', '9',
   'e', '7', '8', '6', 'c', 'c', '8', '8', 'b', '9', '9', '5', '3', '0', '5', '3', '3', '4', 'a', '9', '0', '1', '1',
   '9', '0', 'd', 'f', '8', '7', 'a', '4', 'f', 'a', 'b', '0', '6', '0', '4', '7', '4', 'd', 'e', 'c', '4', 'e', '8',
   '3', '0', '6', '2', '2', 'e', '6', '8', '7', '4', 'd', '3', '4', '7', '2', '3', '6', '2', '7', '4', '0', 'd', 'b',
   'd', '9', '7', 'c', '1', '5', '5', '4', 'b', '9', '4', 'a', '9', 'f', '5', '7', '2', '6', 'd', 'f', '8', '8', '7',
   '5', '8', '4', '3', '4', '4', 'b', '1', '7', '5', 'a', '3', '8', 'b', '4', 'a', 'e', 'a', '5', '7', 'b', '8', '7',
   '3', '6', 'b', 'b', '1', '1', 'f', 'e', 'c', '4', 'd', '8', '7', '5', '5', 'c', '4', '2', '4', '2', 'c', '0', 'c',
   '7', 'b', '9', '9', 'b', '2', '3', '9', 'c', '7', 'c', '1', '6', 'd', '3', '3', 'c', '"', ']', ',', '"', 'o', 'u',
   't', 'p', 'u', 't', 's', '"', ':', '[', '0', ']', '}', ',', '"', 'o', 'u', 't', '_', 'p', 'o', 'r', 't', 's', '"',
   ':', '[', '[', '"', 'o', 'u', 't', '"', ',', '1', ']', ']', ',', '"', 'p', 'e', 'r', '_', 'v', 'u', '"', ':', '{',
   '"', 'h', 'm', '9', '6', '"', ':', '2', ',', '"', 's', 'h', 'a', '5', '1', '2', 'x', '3', '"', ':', '1', ',', '"',
   'u', 'n', 'i', 't', '"', ':', '1', '}', ',', '"', 'w', 'i', 'r', 'e', 's', '"', ':', '[', '[', '"', 'h', 'm', '9',
   '6', '"', ',', '0', ',', '0', ',', '"', 's', 'h', 'a', '5', '1', '2', 'x', '3', '"', ',', '0', ',', '0', ']', ',',
   '[', '"', 'h', 'm', '9', '6', '"', ',', '1', ',', '0', ',', '"', 's', 'h', 'a', '5', '1', '2', 'x', '3', '"', ',',
   '0', ',', '1', ']', ']', ',', '"', 'l', 'e', 'a', 'f', '_', 's', 'c', 'h', 'e', 'm', 'e', '"', ':', '{', '"', 'i',
   'd', '"', ':', '"', 'h', 'm', '9', '6', '-', 's', 'h', 'a', '5', '1', '2', '/', 'v', '1', '"', ',', '"', 'i', 'n',
   'n', 'e', 'r', '"', ':', '"', 's', 'h', 'a', '5', '1', '2', ' ', 'c', 'o', 'l', 'u', 'm', 'n', ' ', 'd', 'i', 'g',
   'e', 's', 't', '"', ',', '"', 'k', 'e', 'y', '"', ':', '"', 'd', 'e', 'f', 'a', 'u', 'l', 't', '_', 'k', 'e', 'y',
   ',', ' ', 'a', ' ', 's', 't', 'a', 't', 'e', 'm', 'e', 'n', 't', ' ', 'c', 'o', 'n', 's', 't', 'a', 'n', 't', ' ',
   'f', 'o', 'r', ' ', 'e', 'v', 'e', 'r', 'y', ' ', 't', 'r', 'e', 'e', '"', ',', '"', 'k', 'e', 'y', '_', 's', 'h',
   'a', '5', '1', '2', '"', ':', '"', 'a', 'f', 'c', '5', 'a', '6', '0', 'c', '8', '5', 'd', '8', 'a', 'a', '7', '5',
   'c', 'b', '4', 'c', '7', 'f', '7', '2', '6', '5', '8', '8', 'd', '2', '9', '9', 'a', '1', '7', '1', '2', 'e', '1',
   'c', '6', 'a', '6', '2', '1', 'f', '0', '9', 'c', 'a', '6', '4', '8', '0', '9', 'a', '5', 'f', 'e', 'd', 'd', '7',
   '4', '4', 'a', '0', 'f', '6', 'b', '0', '2', '0', '1', 'd', '0', '5', 'e', '8', '2', 'b', '2', '9', 'c', 'd', '5',
   'b', '2', '7', '4', 'e', '6', 'c', '2', '9', '6', '7', '0', 'c', 'd', '4', 'e', '4', 'a', 'b', '1', '0', '8', '3',
   '1', '9', '1', '1', 'f', 'b', '1', 'f', '9', 'e', '0', 'c', '7', '0', '1', '9', 'd', 'f', '2', '2', '"', ',', '"',
   's', 'a', 'l', 't', '_', 'b', 'y', 't', 'e', 's', '"', ':', '1', '9', '2', ',', '"', 's', 'a', 'l', 't', '_', 's',
   'o', 'u', 'r', 'c', 'e', '"', ':', '"', 'o', 's', ' ', 'b', 'y', 't', 'e', 's', ' ', '(', 'g', 'e', 't', 'r', 'a',
   'n', 'd', 'o', 'm', ')', ',', ' ', '1', '9', '2', ' ', 'p', 'e', 'r', ' ', 'l', 'e', 'a', 'f', ',', ' ', 'e', 'a',
   'c', 'h', ' ', 't', 'r', 'e', 'e', '\'', 's', ' ', 'r', 'e', 'a', 'd', ' ', 'o', 'n', 'c', 'e', ',', ' ', 'n', 'e',
   'v', 'e', 'r', ' ', 'r', 'e', 'u', 's', 'e', 'd', ' ', 'o', 'r', ' ', 's', 't', 'o', 'r', 'e', 'd', '"', '}', '}']

def metaS : String := String.ofList metaH

/-- META, as `JsonParse` reads it: each object's keys inserted in the order they arrive. -/
def mjH : Json :=
  .obj (((((((((((((((((((((((∅ : Std.TreeMap.Raw String Json compare).insert "format" (.str "flock-circuit")).insert "statement" (.str "verity/flock-circuit")).insert "scheme" (.str "frame-v3-sha512/hm96-sha512")).insert "row_schema" (.str "hm96-sha512/row/v1")).insert "program_sha512" (.str "af7105354ea9713bf10e771859526a73b9b91e4ba73d8df356d857fad36432765a9a8326b28697d61e2f0a1b1c10c849ce55215ffb98ad5751dfe0808ff999ae")).insert "partition" (.obj (((∅ : Std.TreeMap.Raw String Json compare).insert "rule" (.str "flock-circuit/unit-cover/v0")).insert "digest" (.str "af7105354ea9713bf10e771859526a73b9b91e4ba73d8df356d857fad36432765a9a8326b28697d61e2f0a1b1c10c849ce55215ffb98ad5751dfe0808ff999ae")))).insert "ports" (.arr #[.arr #[.str "x", .num ⟨64, 0⟩, .num ⟨1, 0⟩], .arr #[.str "out", .num ⟨64, 0⟩, .num ⟨1, 0⟩]])).insert "input_ports" (.num ⟨1, 0⟩)).insert "rows" (.arr #[.obj ((((∅ : Std.TreeMap.Raw String Json compare).insert "prefix" (.str "7665726974792f7368613531322d726f772f7631000110000000400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000")).insert "midstate" (.arr #[.str "4199dc1e3a1025ef", .str "a80da33009a53dfb", .str "e22ac920cb4ef1e1", .str "54a917b5e1c9e4ef", .str "086b14237038b314", .str "fee554ceef1b8e9e", .str "a2dc2ae8d9973b0f", .str "13f444b0501f97ca"])).insert "pad" (.str "8000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000800")), .obj ((((∅ : Std.TreeMap.Raw String Json compare).insert "prefix" (.str "7665726974792f7368613531322d726f772f7631000110000000400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000")).insert "midstate" (.arr #[.str "4199dc1e3a1025ef", .str "a80da33009a53dfb", .str "e22ac920cb4ef1e1", .str "54a917b5e1c9e4ef", .str "086b14237038b314", .str "fee554ceef1b8e9e", .str "a2dc2ae8d9973b0f", .str "13f444b0501f97ca"])).insert "pad" (.str "8000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000800"))])).insert "row_key_sha512" (.str "afc5a60c85d8aa75cb4c7f726588d299a1712e1c6a621f09ca64809a5fedd744a0f6b0201d05e82b29cd5b274e6c29670cd4e4ab10831911fb1f9e0c7019df22")).insert "k_log" (.num ⟨22, 0⟩)).insert "vus_per_block" (.num ⟨1, 0⟩)).insert "units_per_vu" (.num ⟨1, 0⟩)).insert "mask_log" (.num ⟨14, 0⟩)).insert "ranges" (.arr #[.obj ((((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "unit")).insert "net" (.str "hm96")).insert "slot_log" (.num ⟨18, 0⟩)).insert "pos0" (.num ⟨0, 0⟩)).insert "count" (.num ⟨2, 0⟩)), .obj ((((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "unit")).insert "net" (.str "sha512x3")).insert "slot_log" (.num ⟨18, 0⟩)).insert "pos0" (.num ⟨2, 0⟩)).insert "count" (.num ⟨1, 0⟩)), .obj ((((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "unit")).insert "net" (.str "unit")).insert "slot_log" (.num ⟨9, 0⟩)).insert "pos0" (.num ⟨1536, 0⟩)).insert "count" (.num ⟨1, 0⟩)), .obj (((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "mask")).insert "slot_log" (.num ⟨14, 0⟩)).insert "pos0" (.num ⟨49, 0⟩)).insert "count" (.num ⟨1, 0⟩))])).insert "leaves_in" (.arr #[.arr #[.num ⟨0, 0⟩]])).insert "leaves_out" (.arr #[.arr #[.num ⟨0, 0⟩]])).insert "dummy" (.obj (((∅ : Std.TreeMap.Raw String Json compare).insert "bc" (.arr #[.str "0e9039381bbb6a22d1a17cccd378887b1244e9c68e617788830825f658b160be124f716c48305a740d65ffc2504d7d7400099e786cc88b995305334a901190df87a4fab060474dec4e830622e6874d3472362740dbd97c1554b94a9f5726df887584344b175a38b4aea57b8736bb11fec4d8755c4242c0c7b99b239c7c16d33c", .str "0e9039381bbb6a22d1a17cccd378887b1244e9c68e617788830825f658b160be124f716c48305a740d65ffc2504d7d7400099e786cc88b995305334a901190df87a4fab060474dec4e830622e6874d3472362740dbd97c1554b94a9f5726df887584344b175a38b4aea57b8736bb11fec4d8755c4242c0c7b99b239c7c16d33c"])).insert "outputs" (.arr #[.num ⟨0, 0⟩])))).insert "out_ports" (.arr #[.arr #[.str "out", .num ⟨1, 0⟩]])).insert "per_vu" (.obj ((((∅ : Std.TreeMap.Raw String Json compare).insert "hm96" (.num ⟨2, 0⟩)).insert "sha512x3" (.num ⟨1, 0⟩)).insert "unit" (.num ⟨1, 0⟩)))).insert "wires" (.arr #[.arr #[.str "hm96", .num ⟨0, 0⟩, .num ⟨0, 0⟩, .str "sha512x3", .num ⟨0, 0⟩, .num ⟨0, 0⟩], .arr #[.str "hm96", .num ⟨1, 0⟩, .num ⟨0, 0⟩, .str "sha512x3", .num ⟨0, 0⟩, .num ⟨1, 0⟩]])).insert "leaf_scheme" (.obj (((((((∅ : Std.TreeMap.Raw String Json compare).insert "id" (.str "hm96-sha512/v1")).insert "inner" (.str "sha512 column digest")).insert "key" (.str "default_key, a statement constant for every tree")).insert "key_sha512" (.str "afc5a60c85d8aa75cb4c7f726588d299a1712e1c6a621f09ca64809a5fedd744a0f6b0201d05e82b29cd5b274e6c29670cd4e4ab10831911fb1f9e0c7019df22")).insert "salt_bytes" (.num ⟨192, 0⟩)).insert "salt_source" (.str "os bytes (getrandom), 192 per leaf, each tree's read once, never reused or stored"))))

theorem metaH_parse : JsonParse.parseList metaH = .ok mjH := by kernel_rfl'

/-- The served statement's tags. -/
def tS : Tags := Tags.circuit
def coinsH : Coins := .tree (Zk.coinSpec #[tS.table])
/-- The masked session's tags: `Masked.tags` of files whose META names a mask slot of `2^14` bits. -/
def tM : Tags := Zk.tags tS 14 1

def linesH (ls lh : HmNets.Laid) : List String := fileLs "copy16" metaS unitLaid ls lh
/-- The circuit file. -/
def bytesH (ls lh : HmNets.Laid) : ByteArray := (joinNl (linesH ls lh)).toUTF8

theorem linesH0 (ls lh : HmNets.Laid) : (linesH ls lh).getD 0 "" = "flock-circuit copy16" := rfl
theorem linesH1 (ls lh : HmNets.Laid) : (linesH ls lh).getD 1 "" = "META " ++ metaS := rfl
theorem startsH : ("META " ++ metaS).startsWith "META " = true := startsWith_append _ _
theorem dropH : (("META " ++ metaS).drop 5).toString = metaS := drop_append "META " metaS
theorem metaH_last : metaH.getLast? = some '}' := by decide +kernel

theorem trimH : ("META " ++ metaS).trimAsciiEnd.toString = "META " ++ metaS := by
  apply trim_of
  simp only [String.toList_append, metaS, String.toList_ofList, List.getLast?_append, metaH_last]
  rfl

theorem trim_head : "flock-circuit copy16".trimAsciiEnd.toString = "flock-circuit copy16" :=
  trim_of _ (by decide +kernel)

theorem parseH : JsonParse.parse metaS = .ok mjH := by
  rw [JsonParse.parse_eq, metaS, String.toList_ofList]; exact metaH_parse

theorem noNl_metaS : NoNl metaS := by
  unfold NoNl metaS; rw [String.toList_ofList]; decide +kernel

abbrev PH : List String := ["flock-circuit copy16", "META " ++ metaS]

section
variable (ls lh : HmNets.Laid) (hls : VStar.netLines ls = 256002) (hlh : VStar.netLines lh = 246786)
include hls hlh

theorem linesH_eq : linesH ls lh =
    PH ++ (cU :: netLs "copy16" unitLaid) ++ (cS :: netLs "sha512x3" ls) ++ (cH :: netLs "hm96" lh) := by
  simp only [linesH, fileLs, secLs, VStar.SHA_NET, VStar.HM_NET, unit_lines, hls, hlh]
  simp

theorem size_linesH : (linesH ls lh).toArray.size = 503051 := by
  rw [linesH_eq ls lh hls hlh]
  simp only [List.size_toArray, List.length_append, List.length_cons, netLs_length, unit_lines, hls, hlh]
  rfl

theorem lineH_unit (i : Nat) (hi : i = 2) :
    (linesH ls lh).getD i "" = "CIRCUIT" ++ " " ++ "unit" ++ " " ++ toString 258 := by
  have e : linesH ls lh = PH ++ (cU :: netLs "copy16" unitLaid) ++
      ((cS :: netLs "sha512x3" ls) ++ (cH :: netLs "hm96" lh)) := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]; exact (getD_mid _ _ _ _ _ i (by simp [hi])).trans circuit_unit

theorem lineH_sha (i : Nat) (hi : i = 261) :
    (linesH ls lh).getD i "" = "CIRCUIT" ++ " " ++ "sha512x3" ++ " " ++ toString 256002 := by
  rw [linesH_eq ls lh hls hlh]
  exact (getD_mid _ _ _ _ _ i (by simp [hi, netLs_length, unit_lines])).trans circuit_sha

theorem lineH_hm (i : Nat) (hi : i = 256264) :
    (linesH ls lh).getD i "" = "CIRCUIT" ++ " " ++ "hm96" ++ " " ++ toString 246786 := by
  have e : linesH ls lh = (PH ++ (cU :: netLs "copy16" unitLaid) ++ (cS :: netLs "sha512x3" ls)) ++
      (cH :: netLs "hm96" lh) ++ [] := by
    rw [linesH_eq ls lh hls hlh, List.append_nil]
  rw [e]; exact (getD_mid _ _ _ _ _ i (by simp [hi, netLs_length, unit_lines, hls])).trans circuit_hm

theorem extH_unit (a b : Nat) (ha : a = 3) (hb : b = 261) :
    (linesH ls lh).toArray.extract a b = (netLs "copy16" unitLaid).toArray := by
  have e : linesH ls lh = (PH ++ [cU]) ++ netLs "copy16" unitLaid ++
      ((cS :: netLs "sha512x3" ls) ++ (cH :: netLs "hm96" lh)) := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]; exact extract_mid _ _ _ a b (by simp [ha]) (by simp [hb, netLs_length, unit_lines])

theorem extH_sha (a b : Nat) (ha : a = 262) (hb : b = 256264) :
    (linesH ls lh).toArray.extract a b = (netLs "sha512x3" ls).toArray := by
  have e : linesH ls lh = (PH ++ (cU :: netLs "copy16" unitLaid) ++ [cS]) ++ netLs "sha512x3" ls ++
      (cH :: netLs "hm96" lh) := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]
  exact extract_mid _ _ _ a b (by simp [ha, netLs_length, unit_lines]) (by simp [hb, netLs_length, unit_lines, hls])

theorem extH_hm (a b : Nat) (ha : a = 256265) (hb : b = 503051) :
    (linesH ls lh).toArray.extract a b = (netLs "hm96" lh).toArray := by
  have e : linesH ls lh = (PH ++ (cU :: netLs "copy16" unitLaid) ++ (cS :: netLs "sha512x3" ls) ++ [cH]) ++
      netLs "hm96" lh ++ [] := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]
  exact extract_mid _ _ _ a b (by simp [ha, netLs_length, unit_lines, hls])
    (by simp [hb, netLs_length, unit_lines, hls, hlh])

end

theorem hutfH (ls lh : HmNets.Laid) : String.fromUTF8? (bytesH ls lh) = some (joinNl (linesH ls lh)) :=
  fromUTF8?_toUTF8 _
theorem hsplitH (ls lh : HmNets.Laid) : (joinNl (linesH ls lh)).splitOn "\n" = linesH ls lh ++ [""] :=
  splitOn_join _ (fileLs_noNl _ _ _ _ _ noNl_copy16 noNl_metaS)

/-- `isSha512Hex` over the string's characters, which the kernel reads. -/
theorem hex_eq (s : String) : HmRow.isSha512Hex s =
    (s.length == 128 && s.toList.all fun c => c.isDigit || ('a' ≤ c && c ≤ 'f')) := by
  simp only [HmRow.isSha512Hex, String.all_bool_eq]

def lsH : Json := match J.get mjH "leaf_scheme" "" with | .ok j => j | .error _ => .null
def pinH : Json := tM.pinnedLeafScheme.getD .null

fwd_def circ parse_circ (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String)
    (hH : Sha512.hash (bytesH ls lh) = H)
    (hK : HmRow.classOf (bytesH ls lh) "flock-circuit copy16" mjH = .ok K)
    (hls : VStar.netLines ls = 256002) (hlh : VStar.netLines lh = 246786)
    (hps : Net.parse (netLs "sha512x3" ls).toArray = .ok (shaB A B))
    (hph : Net.parse (netLs "hm96" lh).toArray = .ok (hmB A' B'))
    (hc1 : canon lsH = .ok s1) (hc2 : canon pinH = .ok s1)
    (hck : ∀ c : Circuit, (c.nets.getD c.shaNet default).2 = shaB A B → (c.nets.getD c.hmNet default).2 = hmB A' B' →
      HmNets.check c = .ok ()) :
    HmRow.parse tM (bytesH ls lh) [] by
  [hH, hK, hex_eq, hutfH ls lh, hsplitH ls lh, lines_if _, getD_toArray, getElem!_toArray, linesH0, linesH1, trimH, trim_head,
    startsH, dropH, parseH, trim_of, size_linesH ls lh hls hlh, lineH_unit ls lh hls hlh, lineH_sha ls lh hls hlh,
    lineH_hm ls lh hls hlh, tokens3, getD3, toNat?_toString, extH_unit ls lh hls hlh, extH_sha ls lh hls hlh,
    extH_hm ls lh hls hlh, FlockDeploy.Concrete.parse_unit, hps, hph, forIn_yield, forIn_done, hc1, hc2, bne_self, hck, unit_eq, open_none,
    res_none, sparse_none, opening_none]
  block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
    HmRow.classOf]
  shallow [metaS]

end FlockArgument.Witness.Copy16
