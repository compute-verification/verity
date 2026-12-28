import evidence.Constructions.Flock.Verifier.Sumchecks

/-! Masked Flock's inner proof in its parts: every constraint batched into
    one, the pads' codeword opened at Q columns, each a Merkle path. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Lin PadLayout InnerProof K_PAD Q INNER_LOG_INV_RATE TAU_SALT_BYTES LABEL_INNER tauCommitment codeAt)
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

end Verity.Flock.Argument.Verifier
