module

public import constructions.Flock.Verifier.Sumchecks

/-! The end of a masked repetition in its parts. Level 0's lane phase gives
    the last constraints: its claim through the lane rounds as affine forms
    in the pads, which ends at the pair's sums. Then the inner proof: every
    constraint batched into one, the pads' codeword opened at Q columns,
    each a Merkle path. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Lin PadLayout InnerProof K_PAD Q INNER_LOG_INV_RATE TAU_SALT_BYTES LABEL_INNER tauCommitment codeAt
  Lin2 L0Rec Level0Msgs l2masked l2konst l2add l2scale)
open Verity.Local

def unlessRefused (b : Bool) (why : String) : V Unit := if b then pure () else throw why

/-- The codeword's length, and its tree's depth. -/
def innerSize (lay : PadLayout) : Nat := (lay.len + K_PAD).nextPowerOfTwo * 2 ^ INNER_LOG_INV_RATE
def innerDepth (lay : PadLayout) : Nat := Nat.log2 (innerSize lay)

def innerShape (lay : PadLayout) (pr : InnerProof) : V Unit :=
  unlessRefused (pr.y.size == lay.len + K_PAD && pr.opened.size == Q && pr.salts.size == Q && pr.paths.size == Q &&
    pr.root.size == 64 && pr.tauCommit.size == 64 && pr.tauSalt.size == TAU_SALT_BYTES) "zk inner: malformed proof"

/-- The sacrifice coin. -/
def sacrificeCoin (finalC : F128) : TM F128 := do
  label LABEL_INNER
  absorbF finalC
  sample

def batchCoins (pr : InnerProof) (cs : Array (String × Lin)) : TM (Array F128) := do
  absorbSlice #[pr.rho,pr.sigma]
  sampleVec cs.size

/-- Every constraint in one. -/
def batched (lay : PadLayout) (cs : Array (String × Lin)) (gammas : Array F128) : Lin :=
  .combo gammas (cs.map (·.2)) lay.len

def tauCoin (pr : InnerProof) : TM F128 := do
  absorbBytes pr.tauCommit
  sample

def tauCoinOk (beta : F128) : V Unit := unlessRefused (!beta.isZero) "zk inner: degenerate coin β = 0"

def columnCoins (pr : InnerProof) : TM (Array F128) := do
  absorbSlice pr.y
  sampleVec Q

def columns (lay : PadLayout) (ws : Array F128) : Array Nat := ws.map fun w => w.lo.toNat % innerSize lay

def tauOk (pr : InnerProof) : V Unit :=
  unlessRefused (tauCommitment pr.tau pr.tauSalt == pr.tauCommit) "zk inner: τ does not open its commitment"

def batchOk (pr : InnerProof) (l : Lin) (beta : F128) : V Unit :=
  unlessRefused (dot l.a pr.y == l.c + beta * pr.tau) "zk inner: the batched constraint fails (⟨c, Y⟩ ≠ t + β τ)"

/-- The column j opened to (a, b) lies on the codeword of Y. -/
def columnOk (pr : InnerProof) (beta : F128) (j : Nat) (ab : F128 × F128) : V Unit :=
  unlessRefused (codeAt pr.y j == ab.1 + beta * ab.2) s!"zk inner: column {j} is not consistent with Y"

def pathDepthOk (depth : Nat) (path : Array ByteArray) : V Unit :=
  unlessRefused (path.size == depth) "zk inner: a path of the wrong depth"

def columnLeaf (pr : InnerProof) (k : Nat) (ab : F128 × F128) : ByteArray :=
  Hm96.Default512.leaf (Sha512.hash (ab.1.toBytes ++ ab.2.toBytes)) pr.salts[k]!

def columnRootOk (pr : InnerProof) (j : Nat) (top : ByteArray) : V Unit :=
  unlessRefused (top == pr.root) s!"zk inner: column {j}'s path does not reach the pads' root"

/-- Opened column k. -/
def columnCheck (lay : PadLayout) (pr : InnerProof) (beta : F128) (qs : Array Nat) (k : Nat) : V Unit := do
  columnOk pr beta qs[k]! pr.opened[k]!
  pathDepthOk (innerDepth lay) pr.paths[k]!
  columnRootOk pr qs[k]! (climb .hm96Sha512 (columnLeaf pr k pr.opened[k]!) qs[k]! (pr.paths[k]!).toList)

def innerProof (lay : PadLayout) (pr : InnerProof) (finalC : F128) (cs : Array (String × Lin)) : TM Unit := do
  liftM (innerShape lay pr)
  let eps ← sacrificeCoin finalC
  let cs := cs ++ _root_.Flock.Zk.triple lay eps pr.rho pr.sigma
  let gammas ← batchCoins pr cs
  let beta ← tauCoin pr
  liftM (tauCoinOk beta)
  let ws ← columnCoins pr
  liftM (tauOk pr)
  liftM (batchOk pr (batched lay cs gammas) beta)
  steps (fun k _ => liftM (columnCheck lay pr beta (columns lay ws) k)) Q ()

theorem check_eq (b : Bool) (why : String) : check b why = (liftM (unlessRefused b why) : TM Unit) := by
  cases b <;> rfl

theorem lift_bind {α β : Type} (x : V α) (f : α → V β) :
    (liftM (x >>= f) : TM β) = liftM x >>= fun a => liftM (f a) := by
  cases x <;> rfl

/-- The deployed text is its parts in sequence. -/
theorem verifyInner_eq (lay : PadLayout) (pr : InnerProof) (finalC : F128) (cs : Array (String × Lin)) :
    _root_.Flock.Zk.verifyInner lay pr finalC cs = innerProof lay pr finalC cs := by
  unfold _root_.Flock.Zk.verifyInner innerProof sacrificeCoin batchCoins tauCoin columnCoins
  simp only [check_eq,bind_assoc]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun eps => bind_congr fun _ =>
    bind_congr fun gammas => bind_congr fun _ => bind_congr fun beta => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun ws => bind_congr fun _ => bind_congr fun _ => ?_
  rw [forIn_steps (m := TM) _ _ _ (fun k _ => liftM (columnCheck lay pr beta (columns lay ws) k)) fun k _ => by
    simp only [columnCheck,lift_bind,map_eq_pure_bind,bind_assoc]; rfl]
  exact bind_pure _

section LanePhase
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

end LanePhase

end Verity.Flock.Argument.Verifier
