module

public import constructions.FlockTyped.Example.Toy
public import Proofs.Constructions.FlockTyped.Example.Draws
public import Proofs.Constructions.FlockTyped.Parameters
public import Proofs.Constructions.FlockTyped.RowHash
public import constructions.FlockTyped.Compile

/-! The seven-gate statement, under a toy commitment with no security, through the library's `session` and `flock` at the
deployed field, domain and hash. Its coins are a fixed stream, for a run only. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open Verity Verity.Security Deployed
open _root_.Flock (F128)

local instance : Zero F128 := ⟨F128.zero⟩

def timed {α : Type} (name : String) (f : Unit → α) : IO α := do
  let start ← IO.monoMsNow
  let result ← IO.lazyPure f
  IO.println s!"{name}: {(← IO.monoMsNow) - start} ms"
  (← IO.getStdout).flush
  return result

/-- A table whose blocks are all the given bits, kept from being inlined: a compiled `encode` computes its block again
    at every read. -/
@[noinline] def readBlock (S : Constraints) (bits : Array Bool) : Table S := tableOf S bits

/-- `run`'s session, on the block computed once, is the session on `encode`. -/
theorem session_block (least saltBits : Nat) (tape : List Bool) (c : SessionCoins F128 (constraints toy statement least)) :
    session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := omega) (node := hmNode)
        (leaf := hmLeaf) (saltBits := saltBits) (low := low) (D := circuit) (commit := toyCommitment)
        (constraints := (constraints toy · least)) (encode := fun _ _ => readBlock _ (block toy statement opening))
        statement opening tape c =
      session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := omega) (node := hmNode)
        (leaf := hmLeaf) (saltBits := saltBits) (low := low) (D := circuit) (commit := toyCommitment)
        (constraints := (constraints toy · least)) (encode := (encode toy · least)) statement opening tape c := by
  unfold session
  dsimp only
  rw [show readBlock _ (block toy statement opening) = encode toy statement least opening from rfl]

/-- One run at 2^`least` bits, 22 or more, and `saltBits` a leaf: what `flock` decides of the honest session. The deployed
    leaf takes 1536: `#eval run 22 1536`. -/
def run (least saltBits : Nat) : IO Bool := do
  let S := constraints toy statement least
  IO.println s!"m = {S.m}, kLog = {S.kLog}, regions = {S.regions.length}"
  let tape := tape (schedule S.m) saltBits
  let c := sessionCoins S
  let bits ← timed "block" fun _ => block toy statement opening
  let transcript ← timed "pure IOP" fun _ =>
    IOP.prove lagrange skip pinned packing omega low S (readBlock S bits) c
  let ideal ← timed "direct reads" fun _ =>
    IOP.accepts lagrange skip pinned packing omega low S transcript c
  let compiled ← timed "Merkle transform" fun _ =>
    IOP.compile hmNode hmLeaf saltBits low tape c transcript
  let replayed ← timed "compiled replay" fun _ =>
    Plain.replay lagrange skip pinned packing omega hmNode hmLeaf saltBits low S compiled c
  let response ← timed "fused session" fun _ => session (lagrange := lagrange) (skip := skip) (pinned := pinned)
    (packing := packing) (ω := omega) (node := hmNode) (leaf := hmLeaf) (saltBits := saltBits) (low := low)
    (D := circuit) (commit := toyCommitment) (constraints := (constraints toy · least))
    (encode := fun _ _ => readBlock _ bits) statement opening tape c
  let reference ← timed "flock" fun _ => flock (lagrange := lagrange) (skip := skip) (pinned := pinned)
    (packing := packing) (ω := omega) (node := hmNode) (leaf := hmLeaf) (saltBits := saltBits) (low := low)
    (D := circuit) (commit := toyCommitment) (constraints := (constraints toy · least)) statement response c
  unless compiled.root == response.root && replayed == some reference && ideal == reference do
    throw (.userError "direct reads, compiled replay and fused session disagree")
  return reference

end Constructions.FlockTyped.Example
