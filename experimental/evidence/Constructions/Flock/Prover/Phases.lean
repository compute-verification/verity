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
export FlockComplete (Trace sumF skipHat foldLow squeezeP sampleP sampleVecP fitBytes)

/-- Where the prover's sends go, each answered by its live coins: the link
    message and each round's framed bytes. The channel keeps whatever state
    it needs. -/
abbrev Channel (C : Type) := FlockComplete.Asks (StateT C V)

/-- The prover's actions: its transcript over its channel's state. -/
abbrev PM (C : Type) := StateT Transcript (StateT C V)

/-- What the prover holds between its actions. -/
abbrev Talk (C : Type) := Transcript × C

/-- Where a graph's results go: the result that lands on a wire, if one of them does. -/
def home {S I : Type} [DecidableEq I] (lands : S → I) : List S → I → Option S
  | [], _ => none
  | s :: rest, i => if i = lands s then some s else home lands rest i

/-- The same steps on both sides, then the same value on every wire. -/
macro "same_wires" : tactic => `(tactic|
  ((repeat refine bind_congr fun _ => ?_); refine congrArg Except.ok (funext fun w => ?_); cases w <;> rfl))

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

end Verity.Flock.Argument.Prover
