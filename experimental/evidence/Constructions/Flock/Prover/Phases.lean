import evidence.Constructions.Flock.Verifier.Sumchecks
import evidence.Constructions.Flows.Talk
import Flock.With.Transcript

/-! The honest prover's vocabulary, for every phase: its channel, its table,
    and how a number it sends is sent. The prover computes on true values;
    plain Flock sends them as they are and masked Flock sends each plus its
    pad, at the slot the verifier's `Held` reads it from. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verity.Flock.Argument.Verifier (Slot)
export Verity.Local (go after_ go_bind go_pure go_steps go_lift)

/-- A table's trace: the bits of its addresses and of the products `A·z`, `B·z`. -/
structure Table where
  z : Array Bool
  az : Array Bool
  bz : Array Bool
  deriving Inhabited

/-- Where the prover's sends go: each round's framed bytes are answered by
    that round's coins, and the channel keeps whatever state it needs. -/
structure Channel (C : Type) where
  round : ByteArray → StateT C V (Nat → F128)

/-- The prover's actions: its transcript over its channel's state. -/
abbrev PM (C : Type) := StateT Transcript (StateT C V)

/-- What the prover holds between its actions. -/
abbrev Talk (C : Type) := Transcript × C

/-- How the prover sends a number it computed. -/
structure Sends where
  one : Slot → F128 → F128
  /-- 64 numbers sent together -/
  row : (Nat → Slot) → Array F128 → Array F128
  /-- claim k's switched vector, which no pad covers: the mask slot's words hide it -/
  vector : Nat → Array F128 → Array F128 := fun _ v => v

@[reducible] def clear : Sends where
  one := fun _ x => x
  row := fun _ xs => xs

@[reducible] def behind (lay : _root_.Flock.Zk.PadLayout) (h : Array F128) : Sends where
  one := fun s x => x + h[s.pad lay]!
  row := fun s xs => (Array.range 64).map fun i => xs[i]! + h[(s i).pad lay]!

section Sums

/-- `Σ_{i < n} f(i)`. -/
def sumF (n : Nat) (f : Nat → F128) : F128 := (List.range n).foldl (fun acc i => acc + f i) 0

/-- A bit table's skip extension at weights `w` on block-row `x`. -/
def skipHat (bits : Array Bool) (w : Array F128) (x : Nat) : F128 :=
  sumF 64 fun s => if bits[s + 64 * x]! then w[s]! else 0

/-- One sumcheck fold of a table at `r`, the low variable. -/
def foldLow (r : F128) (a : Array F128) : Array F128 :=
  (Array.range (a.size / 2)).map fun k => a[2 * k]! + r * (a[2 * k + 1]! + a[2 * k]!)

end Sums

section Talking
variable {C : Type} (ch : Channel C)

/-- A squeeze from the prover's side: the framed bytes are sent as the
    round's message, its coins come back, and the round is recorded. -/
def squeeze (kind : UInt8) (n : Nat) : PM C (Array F128) := fun t =>
  let c := framed t kind n
  if n = 0 then pure (#[], { t with pending := c })
  else do
    let coin ← ch.round c
    let v := (Array.range n).map coin
    pure (v, { t with pending := ByteArray.empty, k := t.k + 1, rounds := t.rounds.push ⟨n, ByteArray.empty, v, some c⟩ })

def sample : PM C F128 := do
  let c ← squeeze ch 1 1
  return c.getD 0 0

def sampleVec (n : Nat) : PM C (Array F128) := squeeze ch 2 n

end Talking

end Verity.Flock.Argument.Prover
