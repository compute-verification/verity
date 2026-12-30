module

import all Init.Data.Nat.Power2.Basic
public import constructions.Flock.Prover.CommitAccepts

/-! Masked Flock's inner proof from the prover's side: the pads' commitment,
    then the proof that the pads satisfy the repetition's constraints and
    the triple's. The prover stops at coins where the batched constraint
    fails on its pads, or where β is zero. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (PadLayout Lin InnerProof LABEL_INNER INNER_LOG_INV_RATE Q codeAt tauCommitment triple)
open Verity.Local

section Commit
/-- The inner code's columns: the next power of two above the padded row, at the code's rate. -/
def columns (p : PadsZk) : Nat := (p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ INNER_LOG_INV_RATE

/-- Column j's leaf: the hm96-sha512 leaf of the two rows' codes there. -/
def padLeaf (ch cm : Array F128) (salts : Array ByteArray) (j : Nat) : ByteArray :=
  Hm96.Default512.leaf (Sha512.hash (ch[j]!.toBytes ++ cm[j]!.toBytes)) salts[j]!

/-- **The pads' commitment**: the two rows' codes, the leaves' salts, the tree up to its root. -/
def padsCommitted (p : PadsZk) (salt : Nat → ByteArray) : InnerCommit :=
  let n := columns p
  let ch := (Array.range n).map (codeAt (p.h ++ p.padH))
  let cm := (Array.range n).map (codeAt (p.mu ++ p.padMu))
  let salts := (Array.range n).map fun j => fitBytes 192 (salt j)
  let bottom := (Array.range n).map (padLeaf ch cm salts)
  ⟨ch,cm,salts,layersTo .hm96Sha512 (Nat.log2 n) bottom (Nat.log2 n),
    (layerAt .hm96Sha512 (Nat.log2 n) bottom (Nat.log2 n))[0]!⟩

theorem columns_pow (p : PadsZk) : columns p = 2 ^ Nat.log2 (columns p) := by
  obtain ⟨k,hk⟩ := Nat.isPowerOfTwo_nextPowerOfTwo (p.h ++ p.padH).size
  have e : columns p = 2 ^ (k + INNER_LOG_INV_RATE) := by rw [columns,hk,Nat.pow_add]
  rw [e,Nat.log2_two_pow]

/-- Column j of the two rows' codes. -/
def padColumn (p : PadsZk) (j : Nat) : Array F128 := #[codeAt (p.h ++ p.padH) j,codeAt (p.mu ++ p.padMu) j]

/-- A tree whose rows are the columns of the pads' codes, as the pads' commitment. -/
def paddedOf (cm : Commit) : InnerCommit :=
  ⟨cm.rows.map (·[0]!),cm.rows.map (·[1]!),cm.salts,cm.layers,cm.cap[0]!⟩

/-- **The pads' commitment is a table's tree**: hm96-sha512's, over their codes' columns. -/
theorem padsCommitted_tree (p : PadsZk) (salt : Nat → ByteArray) :
    padsCommitted p salt = paddedOf (committed .hm96Sha512 0 (Nat.log2 (columns p))
      ((Array.range (columns p)).map (padColumn p)) ((Array.range (columns p)).map fun j => fitBytes 192 (salt j))) := by
  have bottom : (Array.range (columns p)).map (padLeaf ((Array.range (columns p)).map (codeAt (p.h ++ p.padH)))
        ((Array.range (columns p)).map (codeAt (p.mu ++ p.padMu))) ((Array.range (columns p)).map fun j => fitBytes 192 (salt j))) =
      leafLayer .hm96Sha512 (2 ^ Nat.log2 (columns p)) ((Array.range (columns p)).map (padColumn p))
        ((Array.range (columns p)).map fun j => fitBytes 192 (salt j)) := by
    rw [leafLayer,← columns_pow]
    refine Array.map_congr_left fun j hj => ?_
    have hj : j < columns p := by simpa using hj
    simp only [padLeaf,tabulated _ hj]
    change _ = Hm96.Default512.leaf (Sha512.hash ((ByteArray.empty ++ F128.toBytes _) ++ F128.toBytes _)) _
    rw [ByteArray.empty_append]
    rfl
  simp only [padsCommitted,paddedOf,committed,bottom,Array.map_map,Nat.sub_zero]
  rfl
end Commit

section Values
variable (lay : PadLayout)

/-- The triple's openings ρ and σ at the sacrifice coin. -/
def tripleOpened (p : PadsZk) (eps : F128) : F128 × F128 :=
  (eps * p.h[lay.fa]! + p.h[lay.tx]!,p.h[lay.fb]! + p.h[lay.ty]!)

/-- Every constraint the pads satisfy: the repetition's, then the triple's. -/
def withTriple (cons : Array (String × Lin)) (eps : F128) (r : F128 × F128) : Array (String × Lin) :=
  cons ++ triple lay eps r.1 r.2

/-- The batched constraint, refused when it fails on the pads. -/
def batchedForm (cons : Array (String × Lin)) (gammas : Array F128) (p : PadsZk) : V Lin :=
  let l := Lin.combo gammas (cons.map (·.2)) lay.len
  if !(l.c + dot l.a p.h).isZero then throw "PROVER-STOPPED: the batched constraint fails (⟨c, h⟩ ≠ t)" else pure l

/-- β, refused when it is zero. -/
def nonzero (beta : F128) : V F128 :=
  if beta.isZero then throw "PROVER-STOPPED: degenerate coin β = 0" else pure beta

/-- The rows' combination (h ‖ pad_h) + β (μ ‖ pad_μ). -/
def combined (p : PadsZk) (beta : F128) : Array F128 :=
  (Array.range (p.h ++ p.padH).size).map fun i => (p.h ++ p.padH)[i]! + beta * (p.mu ++ p.padMu)[i]!

/-- The proof but for its root and the columns it opens. -/
def innerSent (p : PadsZk) (r : F128 × F128) (tau : F128) (y : Array F128) : InnerProof :=
  { root := ByteArray.empty, rho := r.1, sigma := r.2, tauCommit := tauCommitment tau p.tauSalt, tauSalt := p.tauSalt, tau, y,
    opened := #[], salts := #[], paths := #[] }

/-- The columns the coins choose, opened to the pads' root. -/
def openColumns (ic : InnerCommit) (coins : Array F128) (pr : InnerProof) : InnerProof :=
  let qs := coins.map fun w => w.lo.toNat % ic.ch.size
  { pr with
    root := ic.root
    opened := qs.map fun j => (ic.ch[j]!,ic.cm[j]!)
    salts := qs.map fun j => ic.salts[j]!
    paths := qs.map fun j => (Array.range (Nat.log2 ic.ch.size)).map fun k => (ic.layers[k]!)[(j >>> k) ^^^ 1]! }
end Values

section Steps
variable {C : Type} (ch : Channel C)

/-- The sacrifice coin ε, after the label and the masked final value. -/
def epsilon (finalC : F128) : PM C F128 := do
  liftTM (label LABEL_INNER)
  liftTM (absorbF finalC)
  sampleP ch

/-- The n coins that batch the constraints, after the triple's openings. -/
def batching (r : F128 × F128) (n : Nat) : PM C (Array F128) := do
  liftTM (absorbSlice #[r.1,r.2])
  sampleVecP ch n

/-- β, after τ's commitment. -/
def betaAfter (commit : ByteArray) : PM C F128 := do
  liftTM (absorbBytes commit)
  sampleP ch

/-- The columns' coins, after the rows' combination. -/
def columnCoins (y : Array F128) : PM C (Array F128) := do
  liftTM (absorbSlice y)
  sampleVecP ch Q

/-- **The inner proof** that the pads satisfy `cons` and the triple's constraints, `finalC` the masked `final_c`. -/
def innerOf (lay : PadLayout) (p : PadsZk) (ic : InnerCommit) (finalC : F128) (cons : Array (String × Lin)) : PM C InnerProof := do
  let eps ← epsilon ch finalC
  let r := tripleOpened lay p eps
  let all := withTriple lay cons eps r
  let gammas ← batching ch r all.size
  let l ← liftM (batchedForm lay all gammas p)
  let tau := dot l.a p.mu
  let beta ← betaAfter ch (tauCommitment tau p.tauSalt)
  let beta ← liftM (nonzero beta)
  let y := combined p beta
  let coins ← columnCoins ch y
  return openColumns ic coins (innerSent p r tau y)
end Steps

end Verity.Flock.Argument.Prover
