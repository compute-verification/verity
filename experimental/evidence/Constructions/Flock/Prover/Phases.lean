import evidence.Constructions.Flock.Verifier.Sumchecks
import evidence.Constructions.Flows.Talk
import Proofs.Flock.Claims.Complete.Prover.Piop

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
-- the deployed prover's pure functions, which its phases use as they are
export FlockComplete (sumF skipHat foldLow)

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
