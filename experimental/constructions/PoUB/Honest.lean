import constructions.PoUB.Protocol
import security.Proofs.Protocols.Strategy

/-! The honest prover as a strategy (`Rounds.Execution.Strategy`) on Core's execution, and an accepted
    and a rejected run by evaluation at toy parameters. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds Rounds.Execution

/-- The attester's coins by its turn's number, and no program: the prover is the strategy. -/
def coins (ω : Nat → Nat) (i : Nat) : Provider Ask Id := fun
  | .coin _ w => some (word w (ω i))
  | .program _ => none

/-- The verdict of a strategy's run under the given coins. -/
def verdict (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) : Option Message :=
  ((σ.play "prover" (coins ω) (graph S D "prover" "attester" "verifier") (fun _ => some [])).run []).1 ()

/-- What the honest prover holds: each unit's data and its path to the store's root, how it commits a
    pass's receipts and opens one, and the number of passes it makes in a window. -/
structure Holder where
  unit : Nat → Nat
  storePath : Nat → Nat
  passRoot : List Nat → Nat
  passPath : List Nat → Nat → Nat
  passes : Nat

/-- The receipts of pass i of window t under a seed. -/
def receipts (S : Scheme) (D : Session) (P : Holder) (t i seed : Nat) : List Nat :=
  (D.plan t i).map fun g => S.receipt seed g (S.sketch seed (P.unit g))

/-- The roots of k passes from pass i on, the root before them given. -/
def passRoots (S : Scheme) (D : Session) (P : Holder) (t c : Nat) : Nat → Nat → Nat → List Nat
  | 0, _, _ => []
  | k+1, i, prev =>
    let r := P.passRoot (receipts S D P t i (S.seed c i prev))
    r :: passRoots S D P t c k (i+1) r

/-- **The honest prover**: its next message's words from the words of the messages so far. At a
    window's roots it reads every unit of each pass's plan and commits the receipts; at its openings
    it opens the receipts the closing coin samples. -/
def honest (S : Scheme) (D : Session) (P : Holder) (ms : List (List Nat)) : Option (List Nat) :=
  let t := (ms.length - 1) / 4
  let w := window D ms t
  if ms.length = rootsIx t then some (passRoots S D P t w.challenge P.passes 0 w.previous)
  else if ms.length = openingsIx D.windows t then
    ((S.sample w.coin (size D t w.roots.length) D.samples).mapM fun u => do
      let r ← receiptAt S D t w u
      let (i,_) ← place (lengths D t w.roots.length) u
      some [P.unit r.unit,P.storePath r.unit,P.passPath (receipts S D P t i r.seed) r.position]).map List.flatten
  else none

/-- The honest prover as a strategy: it answers from the messages of its latest turn. -/
def honestStrategy (S : Scheme) (D : Session) (P : Holder) : Strategy :=
  fun d => d.getLast?.bind fun xs => (honest S D P (decs S D xs.tail)).map (enc (widthAt S D xs.tail.length))

namespace Toy

def mix (a b : Nat) : Nat := (a * 2654435761 + b * 40503 + 12345) % 65521

/-- A commitment that is the committed sequence itself, 16 bits a place: it opens to one value only. -/
def pack (xs : List Nat) : Nat := xs.foldr (fun x n => n * 65536 + x % 65536) 0
def at_ (root i : Nat) : Nat := (root / 65536 ^ i) % 65536

/-- The positions a coin draws: every receipt when there are no more than the samples, else one base-U
    digit of the coin for each sample. -/
def digits (coin U s : Nat) : List Nat :=
  if U ≤ s then List.range U else (List.range s).map fun j => (coin / U ^ j) % U

/-- Toy primitives: 64-bit words, a 16-bit closing coin, the attester's tag a sum of the log. -/
def scheme : Scheme where
  seed c i prev := mix (mix c i) prev
  sketch seed data := mix seed data
  receipt seed g σ := mix (mix seed g) σ
  inStore root g data _ := at_ root g == data
  inPass root p y _ := at_ root p == y
  sample := digits
  close log := (log.flatten.foldl mix 7)
  closes log tag := (log.flatten.foldl mix 7) == tag
  width := 64
  coinWidth := 16

def units : List Nat := [1001,1002,1003,1004]

/-- Two windows, two samples each, at least two passes; every pass reads units 0, 1, 2 and then 3. -/
def session : Session := ⟨2,2,2,64,fun _ _ => [0,1,2,3],pack units,99⟩

def holder : Holder := ⟨fun g => units.getD g 0,fun _ => 0,pack,fun _ _ => 0,2⟩

def coin (i : Nat) : Nat := 7919 * (i + 1) + 13

-- An honest run is accepted: eight receipts a window, two opened.
#guard verdict scheme session (honestStrategy scheme session holder) coin = some [true]

-- A prover that holds other data for unit 2 is rejected at the coins that sample it.
#guard verdict scheme session (honestStrategy scheme session {holder with unit := fun g => if g = 2 then 5 else holder.unit g})
  coin = some [false]

-- A prover that sends one pass's root in a window is rejected: the window needs two.
#guard verdict scheme session (honestStrategy scheme session {holder with passes := 1}) coin = some [false]

-- A prover that sends nothing at its first turn aborts the run.
#guard verdict scheme session (fun _ => none) coin = none

end Toy
end Constructions.PoUB
