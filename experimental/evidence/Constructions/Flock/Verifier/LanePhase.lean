import evidence.Constructions.Flock.Verifier.Carry
import Flock.Zk

/-! Level 0's lane phase, masked: its claim through the lane rounds as affine
    forms in the pads, then the two constraints that it ends at the pair's sums. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Zk (Lin Lin2 PadLayout L0Rec Level0Msgs l2masked l2konst l2add l2scale)
open Verity.Local

def maskedLaneShape (lay : PadLayout) (rec : L0Rec) (lg : LigeritoProof) : V Unit :=
  if rec.ood.size != lay.nOod0 || rec.challenges.size != lay.k0 || lg.messages.size < lay.k0 then
    throw "zk: level 0's record is not the layout's"
  else pure ()

/-- The claim before the rounds: the target and the masked samples. -/
def maskedLaneClaim (lay : PadLayout) (rec : L0Rec) (lg : LigeritoProof) : Lin2 :=
  ((List.range' 0 rec.ood.size).foldl (fun claim i =>
    claim.add ((Lin.masked lg.oodValues[i]! (lay.lgOod i) lay.len).scale rec.ood[i]!.1)) (.konst rec.target lay.len),
    .konst 0 lay.len)

/-- Lane round j moves the claim by its message u and its coin r. -/
def maskedLaneRound (lay : PadLayout) (j : Nat) (u : F256 × F256) (r : F256) (claim : Lin2) : Lin2 :=
  let u0 := l2masked u.1 (lay.lgMsg j 0) (lay.lgMsg j 1) lay.len
  let u2 := l2masked u.2 (lay.lgMsg j 2) (lay.lgMsg j 3) lay.len
  l2add (l2add u0 (l2scale (l2add claim u2) r)) (l2scale u2 (r * r))

/-- claim + ρ₀ e₀ + ρ₁ e₁ = T', a coordinate each. -/
def maskedLaneEnd (lay : PadLayout) (rec : L0Rec) (msgs : Level0Msgs) (claim : Lin2) : Array (String × Lin) :=
  let e0 := l2masked msgs.e0 (lay.lgE 0 0) (lay.lgE 0 1) lay.len
  let e1 := l2masked msgs.e1 (lay.lgE 1 0) (lay.lgE 1 1) lay.len
  let lhs := l2add (l2add claim (l2scale e0 rec.rho.1)) (l2add (l2scale e1 rec.rho.2) (l2konst msgs.tPrime lay.len))
  #[("ligerito lane phase (c0)",lhs.1),("ligerito lane phase (c1)",lhs.2)]

def lanePhase (lay : PadLayout) (rec : L0Rec) (lg : LigeritoProof) (msgs : Level0Msgs) : V (Array (String × Lin)) := do
  maskedLaneShape lay rec lg
  let claim ← steps (fun j claim => pure (maskedLaneRound lay j lg.messages[j]! rec.challenges[j]! claim)) lay.k0
    (maskedLaneClaim lay rec lg)
  pure (maskedLaneEnd lay rec msgs claim)

/-- The deployed text is its parts in sequence. -/
theorem ligeritoConstraints_eq (lay : PadLayout) (rec : L0Rec) (lg : LigeritoProof) (msgs : Level0Msgs) :
    _root_.Flock.Zk.ligeritoConstraints lay rec lg msgs = lanePhase lay rec lg msgs := by
  unfold _root_.Flock.Zk.ligeritoConstraints lanePhase maskedLaneShape
  dsimp only
  split
  · rfl
  · simp only [pure_bind]
    rw [forIn_steps (m := V) _ _ _ (fun i (claim : Lin) => pure (claim.add
      ((Lin.masked lg.oodValues[i]! (lay.lgOod i) lay.len).scale rec.ood[i]!.1))) fun _ _ => by simp only [map_pure],
      steps_pure,pure_bind,
      forIn_steps (m := V) _ _ _ (fun j claim => pure (maskedLaneRound lay j lg.messages[j]! rec.challenges[j]! claim))
        fun _ _ => by simp only [map_pure]; rfl]
    rfl

end Verity.Flock.Argument.Verifier
