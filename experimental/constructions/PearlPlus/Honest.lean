module

public import constructions.PearlPlus.Protocol
public import constructions.Common.Chain
public import constructions.Common.Commit
meta import constructions.PearlPlus.Protocol
meta import constructions.Common.Chain
meta import constructions.Common.Commit

/-! The honest prover on Core's execution, and runs by evaluation at toy parameters. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution

/-- The verifier's two challenges. The honest work is absent: the prover is a `Strategy`. -/
def coins (c1 c2 : Message) (_ : Nat) : Provider Ask Id := fun
  | .salt _ => some c1
  | .sample _ => some c2
  | .work _ => none

/-- **The honest prover**: the ticket from the first challenge, the openings from both. -/
def honest (S : Scheme) (w : Witness) : Strategy
  | [[c1]] => w.form S c1
  | [_, [c1, c2]] => w.openings S c1 c2
  | _ => none

/-- The verdict of a prover's run on a declaration under the two challenges. -/
def verdict (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d c1 c2 : Message) : Option Message :=
  outcome σ "prover" (coins c1 c2) d (graph S "prover" "verifier" saltBits sampleBits)

namespace Toy

open Common.Toy (mix positional)

/-- The toy ring: the integers modulo 2^16. A row is its entries and then one blind word. -/
def entries (row : List Nat) : List Nat := row.dropLast

/-- The noise `tileWords` adds to entry l of a row of A, and of the row of B at position j. -/
def noiseA (salt rootB : Nat) (ra : List Nat) (l : Nat) : Nat := mix [salt, mix ra, rootB, l] % 4
def noiseB (salt rootB j l : Nat) : Nat := mix [salt, rootB, j, l] % 4

/-- A tile's words: for each row of A and each row of B, the inner product of the noised rows. The
    noise of a row of B is keyed by the salt, the operand's root and the row's position; that of a row of
    A by the salt, the row's own digest and the operand's root. -/
def tileWords (challenge : Nat) (x : Operands) : Option (List Nat) :=
  some <| x.a.flatMap fun a => (x.tile.cols.zip x.b).map fun (j, b) =>
    (((entries a).zip (entries b)).mapIdx fun l (u, v) =>
      (u + noiseA challenge x.rootB a l) * (v + noiseB challenge x.rootB j l)).sum % 65536

/-- A call of shape [m, n, k]: m rows of A, n rows of B, depth k. Tiles are 2 by 2, each of k tickets. -/
def layout : List Nat → List Tile
  | [m, n, _] => (List.range (m / 2)).flatMap fun i => (List.range (n / 2)).map fun j =>
      ⟨[2 * i, 2 * i + 1], [2 * j, 2 * j + 1]⟩
  | _ => []

/-- Toy parameters. The commitment is Common's toy one. The inert-work bound: at most one word in four is
    zero. Three tickets are drawn. -/
def scheme : Scheme where
  width := 32
  Product := List Nat
  salt coin roots := mix (coin :: roots)
  commit := (positional 0).commit
  path := (positional 0).path
  opens _ := (positional 0).opens
  digest := mix
  layout := layout
  tickets shape _ := shape[2]?.getD 0
  product := tileWords
  rule _ _ ws := ws.all (· < 65536)
  within _ _ ws := decide (ws.count 0 * 4 ≤ ws.length)
  sample source _ tickets := (List.range 3).map fun j => mix [source, j] % tickets

/-- Two different depths require two fixed operands. Each row ends in its blind. -/
def work : Witness where
  operands := [
    [[1, 2, 3, 91], [4, 5, 6, 92], [7, 8, 9, 93], [10, 11, 12, 94]],
    [[1, 2, 3, 4, 5, 95], [2, 3, 4, 5, 6, 96], [3, 4, 5, 6, 7, 97], [4, 5, 6, 7, 8, 98]]]
  calls := [(0, [4, 4, 3], [[3, 1, 4, 81], [1, 5, 9, 82], [2, 6, 5, 83], [3, 5, 8, 84]]),
    (1, [2, 4, 5], [[9, 7, 9, 3, 2, 85], [3, 8, 4, 6, 2, 86]])]
  blind u := [1000 + u]

-- List.zip truncates to the shorter input, so check both depths independently.
#guard (work.inputs scheme).all fun x =>
  (x.a ++ x.b).all fun row => x.shape[2]? == some (entries row).length

def d : Message := work.declaration scheme
def c1 : Message := word 32 2024
def c2 : Message := word 32 6

-- An honest run is accepted, at these challenges and at others.
#guard verdict scheme 32 32 (honest scheme work) d c1 c2 = some [true]
#guard verdict scheme 32 32 (honest scheme work) d (word 32 5) (word 32 123456) = some [true]

-- The ticket lays out six tiles of 3, 3, 3, 3, 5 and 5 tickets; the sample draws tiles 3, 3 and 4.
#guard weights scheme (work.ticket scheme 0) = [3, 3, 3, 3, 5, 5]
#guard picks scheme (work.ticket scheme 0) (unword c2) = [3, 3, 4]

/-- A prover whose ticket commits a leaf that is not the digest of tile 0's words, and is honest
    otherwise. -/
def forged : Strategy := fun dl =>
  let salt := scheme.salt (unword ((dl.head?.bind List.head?).getD [])) (work.operands.map scheme.commit)
  let leaves := (work.leaves scheme salt).set 0 [0, 1000]
  let T : Ticket := {work.ticket scheme salt with root := scheme.commit leaves}
  match dl with
  | [_] => some (enc 32 T.words)
  | [_, [_, c2]] => ((picks scheme T (unword c2)).mapM fun u => (work.opening scheme salt u).map fun o =>
      {o with path := scheme.path leaves u}.words).map fun os => enc 32 (unframes os)
  | _ => none

-- It is accepted when the sample misses tile 0, and rejected when the sample draws it.
#guard verdict scheme 32 32 forged d c1 c2 = some [true]
#guard picks scheme (work.ticket scheme 0) 1 = [0, 0, 1]
#guard verdict scheme 32 32 forged d c1 (word 32 1) = some [false]

-- A ticket on an operand the declaration does not register is rejected.
#guard verdict scheme 32 32 (honest scheme work) (enc 32 [5]) c1 c2 = some [false]

-- A challenge of the wrong width ends the run with no verdict.
#guard verdict scheme 32 32 (honest scheme work) d (word 31 2024) c2 = none

end Toy
end Constructions.PearlPlus
