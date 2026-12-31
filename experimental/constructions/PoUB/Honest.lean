module

public import constructions.PoUB.Protocol
public import constructions.Common.Commit
public import constructions.Common.Count
public import security.Proofs.Protocols.Strategy
meta import constructions.PoUB.Protocol
meta import constructions.Common.Commit
meta import constructions.Common.Count
meta import security.Proofs.Protocols.Strategy

/-! The honest prover on Core's execution, and accepted and rejected runs by evaluation at toy
    parameters. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds Rounds.Execution Common

/-- The attester's coins by their number. The honest program is absent: the prover is a `Strategy`. -/
def coins (ω : Nat → Nat) (_ : Nat) : Provider Ask Id := fun
  | .coin _ j w => some (word w (ω j))
  | .program _ => none

/-- The verdict of a prover's run under the given coins. -/
def verdict (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) : Option Message :=
  outcome σ "prover" (coins ω) [] (graph S D "prover" "attester" "verifier")

/-- What the honest prover holds: each unit's data and its path to the store's root, how it commits a
    pass's receipts and opens one, and the number of passes it makes in a window. -/
structure Witness where
  unit : Nat → Nat
  storePath : Nat → Nat
  passRoot : List Nat → Nat
  passPath : List Nat → Nat → Nat
  passes : Nat

/-- The receipts of pass i of window t under a seed. -/
def receipts (S : Scheme) (D : Params) (P : Witness) (t i seed : Nat) : List Nat :=
  (D.plan t i).map fun g => S.receipt seed g (S.sketch seed (P.unit g))

/-- The roots of k passes from pass i on, the root before them given. -/
def passRoots (S : Scheme) (D : Params) (P : Witness) (t c : Nat) : Nat → Nat → Nat → List Nat
  | 0, _, _ => []
  | k+1, i, prev =>
    let r := P.passRoot (receipts S D P t i (S.seed c i prev))
    r :: passRoots S D P t c k (i+1) r

/-- **The honest prover**: its next message's words from the words of the messages so far. At a
    window's roots it reads every unit of each pass's plan and commits the receipts; at its openings
    it opens the receipts the closing coin samples. -/
def honestReply (S : Scheme) (D : Params) (P : Witness) (ms : List (List Nat)) : Option (List Nat) :=
  let t := (ms.length - 1) / 4
  let w := window D ms t
  if ms.length = rootsIx t then some (passRoots S D P t w.challenge P.passes 0 w.previous)
  else if ms.length = openingsIx t then
    ((S.sample w.coin (size D t w.roots.length) D.samples).mapM fun u => do
      let r ← receiptAt S D t w u
      let (i,_) ← List.locate (lengths D t w.roots.length) u
      some [P.unit r.unit,P.storePath r.unit,P.passPath (receipts S D P t i r.seed) r.position]).map List.flatten
  else none

/-- The honest prover, answering from the messages of its latest turn. -/
def honest (S : Scheme) (D : Params) (P : Witness) : Strategy :=
  answering (widthAt S) (honestReply S D P)

namespace Toy

/-- The toy hash cut to 16 bits, a place of `pack`. -/
def mix16 (xs : List Nat) : Nat := Toy.mix xs % 65536

/-- A commitment that is the committed sequence itself, 16 bits a place: it opens to one value only. -/
def pack (xs : List Nat) : Nat := xs.foldr (fun x n => n * 65536 + x % 65536) 0
def at_ (root i : Nat) : Nat := (root / 65536 ^ i) % 65536

/-- Toy primitives: 64-bit words, a 16-bit closing coin, the attester's tag a sum of the log. -/
def scheme : Scheme where
  seed c i prev := mix16 [c,i,prev]
  sketch seed data := mix16 [seed,data]
  receipt seed g σ := mix16 [seed,g,σ]
  inStore root g data _ := at_ root g == data
  inPass _ root p y _ := at_ root p == y
  sample coin U s := if U ≤ s then List.range U else baseDigits U s coin
  close log := mix16 log.flatten
  closes log tag := mix16 log.flatten == tag
  width := 64
  coinWidth := 16

def units : List Nat := [1001,1002,1003,1004]

/-- Two windows, two samples each, at least two passes; every pass reads units 0, 1, 2 and then 3. -/
def session : Params := ⟨2,2,2,64,fun _ _ => [0,1,2,3],pack units,99⟩

def holder : Witness := ⟨fun g => units.getD g 0,fun _ => 0,pack,fun _ _ => 0,2⟩

-- An honest run is accepted: eight receipts a window, two opened.
#guard verdict scheme session (honest scheme session holder) Toy.coin = some [true]

-- A prover that holds other data for unit 2 is rejected at the coins that sample it.
#guard verdict scheme session (honest scheme session {holder with unit := fun g => if g = 2 then 5 else holder.unit g})
  Toy.coin = some [false]

-- A prover that sends one pass's root in a window is rejected: the window needs two.
#guard verdict scheme session (honest scheme session {holder with passes := 1}) Toy.coin = some [false]

-- A prover that sends nothing at its first turn aborts the run.
#guard verdict scheme session (fun _ => none) Toy.coin = none

end Toy
end Constructions.PoUB
