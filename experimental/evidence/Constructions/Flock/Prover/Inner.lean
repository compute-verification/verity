import evidence.Constructions.Flock.Prover.OpenSteps

/-! Masked Flock's inner proof from the prover's side: the pads' commitment,
    then the proof that the pads satisfy the rep's constraints and the
    triple's, as pure steps of the live coins. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (PadLayout Lin LABEL_INNER INNER_LOG_INV_RATE Q codeAt tauCommitment triple)

/-- A rep's pads: the hidden values with their padding, the masks with theirs, and τ's salt. -/
structure Pads where
  h : Array F128
  mu : Array F128
  padH : Array F128
  padMu : Array F128
  tauSalt : ByteArray

/-- What the prover keeps of the pads' commitment. -/
structure Padded where
  ch : Array F128
  cm : Array F128
  salts : Array ByteArray
  layers : Array (Array ByteArray)
  root : ByteArray

/-- n bytes: b's first n, zero-padded. -/
def fitTo (n : Nat) (b : ByteArray) : ByteArray := b.extract 0 n ++ ByteArray.mk (Array.replicate (n - min n b.size) 0)

/-- The inner code's columns: the next power of two above the padded row, at the code's rate. -/
def columns (p : Pads) : Nat := (p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ INNER_LOG_INV_RATE

/-- Column j's leaf: the hm96-sha512 leaf of the two rows' codes there. -/
def padLeaf (ch cm : Array F128) (salts : Array ByteArray) (j : Nat) : ByteArray :=
  Hm96.Default512.leaf (Sha512.hash (ch[j]!.toBytes ++ cm[j]!.toBytes)) salts[j]!

/-- **The pads' commitment**: the two rows' codes, the leaves' salts, the tree up to its root. -/
def padsCommitted (p : Pads) (salt : Nat → ByteArray) : Padded :=
  let n := columns p
  let ch := (Array.range n).map (codeAt (p.h ++ p.padH))
  let cm := (Array.range n).map (codeAt (p.mu ++ p.padMu))
  let salts := (Array.range n).map fun j => fitTo 192 (salt j)
  let bottom := (Array.range n).map (padLeaf ch cm salts)
  ⟨ch,cm,salts,layersTo .hm96Sha512 (Nat.log2 n) bottom (Nat.log2 n),
    (layerAt .hm96Sha512 (Nat.log2 n) bottom (Nat.log2 n))[0]!⟩

section Inner
variable (lay : PadLayout) (p : Pads) (ic : Padded) (finalC : F128) (cons : Array (String × Lin)) (tape : Tape)

/-- The transcript after an action that only absorbs, and a live round after t. -/
def drawT (kind : UInt8) (n : Nat) (t : Transcript) : Array F128 × Transcript :=
  ((({ transcript := t } : Sent).draw tape kind n).1,(({ transcript := t } : Sent).draw tape kind n).2.transcript)

/-- The sacrifice coin, after the label and the masked final value. -/
def epsOf (t : Transcript) : Array F128 × Transcript :=
  drawT tape 1 1 (absorbed (absorbF finalC) (absorbed (label LABEL_INNER) t))

/-- The triple's openings. -/
def rhoOf (eps : F128) : F128 := eps * p.h[lay.fa]! + p.h[lay.tx]!
def sigmaOf : F128 := p.h[lay.fb]! + p.h[lay.ty]!

/-- Every constraint the pads satisfy: the rep's, then the triple's. -/
def allCons (t : Transcript) : Array (String × Lin) :=
  cons ++ triple lay ((epsOf finalC tape t).1.getD 0 0) (rhoOf lay p ((epsOf finalC tape t).1.getD 0 0)) (sigmaOf lay p)

/-- Their batching coins. -/
def gammasOf (t : Transcript) : Array F128 × Transcript :=
  drawT tape 2 (allCons lay p finalC cons tape t).size
    (absorbed (absorbSlice #[rhoOf lay p ((epsOf finalC tape t).1.getD 0 0),sigmaOf lay p]) (epsOf finalC tape t).2)

/-- The batched constraint. -/
def batchedOf (t : Transcript) : Lin :=
  Lin.combo (gammasOf lay p finalC cons tape t).1 ((allCons lay p finalC cons tape t).map (·.2)) lay.len

/-- τ, the batched constraint on the masks, and its commitment. -/
def tauOf (t : Transcript) : F128 := dot (batchedOf lay p finalC cons tape t).a p.mu
def tauCommitOf (t : Transcript) : ByteArray := tauCommitment (tauOf lay p finalC cons tape t) p.tauSalt

/-- The coin β after τ's commitment. -/
def betaOf (t : Transcript) : Array F128 × Transcript :=
  drawT tape 1 1 (absorbed (absorbBytes (tauCommitOf lay p finalC cons tape t)) (gammasOf lay p finalC cons tape t).2)

/-- Y = (h ‖ pad_h) + β (μ ‖ pad_μ). -/
def yOf (t : Transcript) : Array F128 :=
  (Array.range (p.h ++ p.padH).size).map fun i =>
    (p.h ++ p.padH)[i]! + (betaOf lay p finalC cons tape t).1.getD 0 0 * (p.mu ++ p.padMu)[i]!

/-- The opened columns' coins. -/
def columnsOf (t : Transcript) : Array F128 × Transcript :=
  drawT tape 2 Q (absorbed (absorbSlice (yOf lay p finalC cons tape t)) (betaOf lay p finalC cons tape t).2)

/-- **The inner proof** that the pads satisfy `cons` and the triple's constraints, `finalC` the masked `final_c`. -/
def innerOf (t : Transcript) : Zk.InnerProof × Transcript :=
  let qs := (columnsOf lay p finalC cons tape t).1.map fun w => w.lo.toNat % ic.ch.size
  ({ root := ic.root, rho := rhoOf lay p ((epsOf finalC tape t).1.getD 0 0), sigma := sigmaOf lay p,
     tauCommit := tauCommitOf lay p finalC cons tape t, tauSalt := p.tauSalt, tau := tauOf lay p finalC cons tape t,
     y := yOf lay p finalC cons tape t, opened := qs.map fun j => (ic.ch[j]!,ic.cm[j]!), salts := qs.map fun j => ic.salts[j]!,
     paths := qs.map fun j => (Array.range (Nat.log2 ic.ch.size)).map fun k => (ic.layers[k]!)[(j >>> k) ^^^ 1]! },
   (columnsOf lay p finalC cons tape t).2)

/-- The coins the prover stops at: the batched constraint fails on the pads, or β is zero. -/
def innerStopped (t : Transcript) : Bool :=
  !((batchedOf lay p finalC cons tape t).c + dot (batchedOf lay p finalC cons tape t).a p.h).isZero ||
    ((betaOf lay p finalC cons tape t).1.getD 0 0).isZero
end Inner

end Verity.Flock.Argument.Prover
