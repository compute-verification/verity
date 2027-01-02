module

public import constructions.Flock.Verifier.Sumchecks

/-! The deployed prover and verifier evaluate the same claim at seven challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local

def absorbSlices (s : Array F128) : TM Unit := do
  label "flock-ring-switch-v0"
  absorbSlice s

/-- Claim k's equation: its slices, weighted at its point, sum to its value. -/
def sliceEquation (k : Nat) (c : Claim) (s : Array F128) : V Unit :=
  let x0 := c.x[0]!
  let w := (Array.range 128).map fun v => c.skip[v % 64]! * (if v / 64 == 1 then x0 else 1 + x0)
  if dot w s == c.value then pure () else throw s!"opening: ring-switch claim {k} mismatch"

/-- The transposed slices at a claim's seven coins. -/
def transposed (coins s : Array F128) : F128 :=
  let t := (Array.range 128).map fun u =>
    (Array.range 128).foldl (fun acc v => if (s[v]!).bit u then acc + F128.monomial v else acc) (0 : F128)
  dot (eqTable coins) t

/-- One claim, on what the claims before it left. -/
def switchStep (claims : Array Claim) (rs : Array (Array F128)) (k : Nat)
    (now : Array F128 × Array (Array F128 × Array F128)) : TM (Array F128 × Array (Array F128 × Array F128)) := do
  absorbSlices rs[k]!
  liftM (sliceEquation k claims[k]! rs[k]!)
  let coins ← sampleVec 7
  return (now.1.push (transposed coins rs[k]!),now.2.push (coins,claims[k]!.x.extract 1 claims[k]!.x.size))

def switchedBy (n : Nat) (gamma betas : Array F128) (points : Array (Array F128 × Array F128)) : F128 × Array Switched :=
  (dot gamma betas,(Array.range n).map fun k => { gamma := gamma[k]!, rpp := (points[k]!).1, z := (points[k]!).2 })

theorem ringSwitch_eq (m : Nat) (claims : Array Claim) (rs : Array (Array F128)) :
    ringSwitch m claims rs = (do
      label "flock-pcs-open-batch-v0"
      let now ← steps (switchStep claims rs) claims.size (#[],#[])
      let gamma ← sampleVec claims.size
      return switchedBy claims.size gamma now.1 now.2) := by
  unfold ringSwitch
  refine bind_congr fun _ => ?_
  dsimp only
  rw [forIn_steps _ _ _ (switchStep claims rs) (fun k s => by
    simp only [switchStep,absorbSlices,sliceEquation,lift_refuse,bind_assoc,pure_bind,map_eq_pure_bind,transposed])]
  rfl

end Verity.Flock.Argument.Verifier
