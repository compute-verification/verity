module

public import Proofs.Flock.Claims.ZK.Split
import Mathlib.Algebra.Order.Floor.Extended
import Mathlib.Algebra.Order.Interval.Basic
import Mathlib.Analysis.Complex.UpperHalfPlane.Basic
import Mathlib.Analysis.SpecialFunctions.Bernstein
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Combinatorics.Enumerative.DyckWord
import Mathlib.Combinatorics.SimpleGraph.Triangle.Removal
import Mathlib.Data.NNRat.Floor
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Geometry.Euclidean.Altitude
import Mathlib.NumberTheory.Chebyshev
import Mathlib.NumberTheory.Height.NumberField
import Mathlib.NumberTheory.Height.Projectivization
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.NumberTheory.SelbergSieve
import Mathlib.RingTheory.Radical.NatInt
import Mathlib.Tactic.Echelon.Zsqrtd
import Mathlib.Tactic.NormNum.Irrational
import Mathlib.Tactic.NormNum.IsCoprime
import Mathlib.Tactic.NormNum.IsSquare
import Mathlib.Tactic.NormNum.LegendreSymbol
import Mathlib.Tactic.NormNum.ModEq
import Mathlib.Tactic.NormNum.NatFib
import Mathlib.Tactic.NormNum.NatLog
import Mathlib.Tactic.NormNum.NatSqrt
import Mathlib.Tactic.NormNum.Ordinal
import Mathlib.Tactic.NormNum.Parity
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.Topology.Sheaves.Init
import Proofs.Flock.Claims.Complete.Zk.InnerMerkle
import Proofs.Flock.Claims.Complete.Zk.PadAlgebra
import Proofs.Flock.Claims.Complete.ZkTables.Scope
import Proofs.Flock.Claims.ZK.Round1Root
import Proofs.Flock.Soundness.Discharge.Composed.Setup
import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictInner
import Proofs.Flock.Soundness.Refine.Arith

/-!
# The commitments from the cut's leaves (`Masked.SimCommit`)

At a live statement, table `j`'s level-0 commitment built from the cut's leaves by tree position (`commit0Cut` on the
deployed source `srcE`) is the masked prover's (`commitPZk`) but its rows and salts (`eraseC`), and each rep's pads
commitment from the cut's pads leaves (`padsTreeCut`) is the masked prover's (`innerCommitP`) but its columns and salts
(`eraseIC`), as the pure session `PS` runs them from any bodies.

* `FlockComplete.commit0Cut_eq`, `FlockComplete.padsTreeCut_eq`: a tree built from the leaves the prover hashes is the
  prover's, since under SHA-512 every leaf is a pure value of `PS` and the two build the same levels above them.
* Level 0's leaves: `leafAt_cutAt` and `exeOf_inl` (Round0) at the executable's layout (`agrees0_exe`).
* The pads' leaves: `padLeafCut_cutAt` and `exeOf_pads` (Round1Root).
-/

@[expose] public section

namespace FlockComplete

open Flock

/-- `hm96-sha512/v1`'s leaf through SHA-512 is a pure value of `PS`. -/
private theorem hm96Ops_leaf (row : Array F128) (salt : ByteArray) :
    (MerkleScheme.hm96Sha512.opsWith (Hashes.ofSha512 Sha512.hash : Hashes PS)).leaf row salt =
      pure (MerkleScheme.hm96Sha512.leaf row salt) := rfl

private theorem ofSha512_sha512 (b : ByteArray) :
    (Hashes.ofSha512 Sha512.hash : Hashes PS).sha512 b = pure (Sha512.hash b) := rfl

private theorem leafWith_ofSha512 (x salt : ByteArray) :
    Hm96.Default512.leafWith (Hashes.ofSha512 Sha512.hash : Hashes PS) x salt = pure (Hm96.Default512.leaf x salt) :=
  rfl

/-- **Level 0's tree from its leaves is the prover's** but its rows and salts: where the source's leaf at each tree
position is `hm96-sha512/v1`'s leaf of row `q` under salt `q`, and its rows and salts are empty. -/
private theorem commit0Cut_eq (lv : Level) (src : TabSrc) (rows : Array (Array F128)) (salt : ℕ → ByteArray)
    (hsz : rows.size = 2 ^ lv.d)
    (hleaf : ∀ q < 2 ^ lv.d, src.leaf0 q = MerkleScheme.hm96Sha512.leaf rows[q]! (fitBytes 192 (salt q)))
    (hrow : ∀ q, src.row0 q = #[]) (hsalt : ∀ q, src.salt0 q = ByteArray.empty) :
    commit0Cut (Hashes.ofSha512 Sha512.hash : Hashes PS) MerkleScheme.hm96Sha512 lv src =
      eraseC <$> commitRowsP (Hashes.ofSha512 Sha512.hash) MerkleScheme.hm96Sha512 lv rows salt := by
  have hL : (Array.range (2 ^ lv.d)).map src.leaf0 = (Array.range (2 ^ lv.d)).map fun q =>
      MerkleScheme.hm96Sha512.leaf rows[q]!
        ((Array.range (2 ^ lv.d)).map fun q => fitBytes MerkleScheme.hm96Sha512.saltBytes (salt q))[q]! :=
    Array.map_inj_left.2 fun q hq => by
      rw [hleaf q (Array.mem_range.1 hq), FlockSoundness.Refine.getElem!_range_map _ (Array.mem_range.1 hq)]
      rfl
  have hR : (Array.range (2 ^ lv.d)).map src.row0 = rows.map fun _ => #[] :=
    Array.ext (by simp [hsz]) fun i _ _ => by simp [hrow]
  have hS : (Array.range (2 ^ lv.d)).map src.salt0 =
      ((Array.range (2 ^ lv.d)).map fun q => fitBytes MerkleScheme.hm96Sha512.saltBytes (salt q)).map
        fun _ => ByteArray.empty :=
    Array.ext (by simp) fun i _ _ => by simp [hsalt]
  unfold commit0Cut commitRowsP
  simp only [hm96Ops_leaf, Array.mapM_pure, pure_bind, map_bind, map_pure, hL, hR, hS]
  rfl

/-- **A rep's pads tree from its leaves is the prover's** but its columns and salts: where the source's pads leaf at
each of the `n` tree positions is the leaf of the codes of `h ‖ pad_h` and `μ ‖ pad_μ` there under salt `j`, and its
columns and salts are zero and empty. -/
private theorem padsTreeCut_eq (src : RepSrc) (p : PadsZk) (salt : ℕ → ByteArray) {n : ℕ}
    (hn : n = (p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)
    (hleaf : ∀ j < n, src.padLeaf j = Hm96.Default512.leaf (Sha512.hash ((Zk.codeAt (p.h ++ p.padH) j).toBytes ++
      (Zk.codeAt (p.mu ++ p.padMu) j).toBytes)) (fitBytes 192 (salt j)))
    (hch : ∀ j, src.ch j = 0) (hcm : ∀ j, src.cm j = 0) (hps : ∀ j, src.padSalt j = ByteArray.empty) :
    padsTreeCut (Hashes.ofSha512 Sha512.hash : Hashes PS) n src =
      eraseIC <$> innerCommitP (Hashes.ofSha512 Sha512.hash) p salt := by
  subst hn
  have hL : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.padLeaf =
      (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map fun j =>
        Hm96.Default512.leaf (Sha512.hash
          (((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
              (Zk.codeAt (p.h ++ p.padH)))[j]!.toBytes ++
            ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
              (Zk.codeAt (p.mu ++ p.padMu)))[j]!.toBytes))
          ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
            fun j => fitBytes 192 (salt j))[j]! :=
    Array.map_inj_left.2 fun j hj => by
      have hj' := Array.mem_range.1 hj
      rw [hleaf j hj', FlockSoundness.Refine.getElem!_range_map _ hj', FlockSoundness.Refine.getElem!_range_map _ hj',
        FlockSoundness.Refine.getElem!_range_map _ hj']
  have hC : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.ch =
      ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
        (Zk.codeAt (p.h ++ p.padH))).map fun _ => 0 :=
    Array.ext (by simp) fun i _ _ => by simp [hch]
  have hM : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.cm =
      ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
        (Zk.codeAt (p.mu ++ p.padMu))).map fun _ => 0 :=
    Array.ext (by simp) fun i _ _ => by simp [hcm]
  have hP : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.padSalt =
      ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
        fun j => fitBytes 192 (salt j)).map fun _ => ByteArray.empty :=
    Array.ext (by simp) fun i _ _ => by simp [hps]
  unfold padsTreeCut innerCommitP
  simp only [ofSha512_sha512, leafWith_ofSha512, pure_bind, Array.mapM_pure, map_bind, map_pure, hL, hC, hM, hP]
  rfl

end FlockComplete

namespace Claims.ZKMal.Masked

open Claims FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge

section

attribute [local irreducible] Composed.treeEquiv

/-- **A cut's pads leaf at tree position `q` is the leaf at `q`** (`padLeafCut`), whatever the coins' tree. -/
private theorem padLeafCut_cutAt (P : Composed.LigProver) (x : Msg) (cz : ∀ j, Composed.CoinsZK (tabC P x j).Rest)
    (wt : ∀ j, Model.Witness (tabC P x j).S.m) (ω : ∀ j, ZkView.Base (tabC P x j).z (tabC P x j).Hi)
    (lv : ZkView.Leaves (fun j => (tabC P x j).z) → ByteArray) (j : Fin (jOf x)) (r : Fin 2) {q : ℕ}
    (hq : q < (tabC P x j).z.nQ + (tabC P x j).z.nPU) :
    padLeafCut P x cz (cutAt (tabC P x) cz wt ω lv) j r q = lv ⟨j, .inr (.inl (r, ⟨q, hq⟩))⟩ :=
  (congrFun (padLeafCut_eq P x cz _ j r) q).trans <|
    treeAt_eq (((tabC P x j).T (cz j)).sP r) (F := fun p => lv ⟨j, .inr (.inl (r, p))⟩) (fun _ => rfl) (fun _ => rfl) hq

end

/-- **`SimCommit`**: at a live statement, table `j`'s level-0 commitment from the cut's leaves is the masked prover's
but its rows and salts, and each rep's pads commitment from the cut's pads leaves is the masked prover's but its
columns and salts, as `PS` runs them from any bodies. -/
theorem simCommit : SimCommit := by
  intro x hx w _ τ c j l
  have hj := lt_of_jOf j
  obtain ⟨s, spec, hs⟩ := setupOf_of_pos (x := x) (by omega)
  obtain ⟨-, -, -, hall⟩ := FlockComplete.ZkTables.tables_of_setup hx.1 hs
  have hjt : j.val < (FlockDeploy.tabsOf (stsOf x)).size := by simpa [FlockDeploy.tabsOf] using hj
  have hget : (FlockDeploy.tabsOf (stsOf x))[j.val]! = _root_.Flock.Setup.ofCircuit (stAt x j) := by
    rw [getElem!_pos (FlockDeploy.tabsOf (stsOf x)) j.val hjt]
    simp only [FlockDeploy.tabsOf, Array.getElem_map]
    rfl
  have hms : (FlockDeploy.tabsOf (stsOf x))[j.val]!.merkle = _root_.Flock.MerkleScheme.hm96Sha512 := by
    rw [hget]
    exact (hall j.val hj).2.2
  have hleaf0 : ∀ q, (srcE x c w τ j.val).leaf0 q = leafAt PE x (czExe PE x c) (cutE x c w τ) j q := fun q => by
    unfold srcE tabSrcCut
    rw [dite_eq_left j.isLt]
  have hrow0 : ∀ q, (srcE x c w τ j.val).row0 q = #[] := fun q => by
    unfold srcE tabSrcCut
    rw [dite_eq_left j.isLt]
  have hsalt0 : ∀ q, (srcE x c w τ j.val).salt0 q = ByteArray.empty := fun q => by
    unfold srcE tabSrcCut
    rw [dite_eq_left j.isLt]
  refine ⟨?_, fun r => ?_⟩
  · congr 1
    rw [hms]
    unfold FlockComplete.commitPZk
    obtain ⟨-, -, -, -, hd, -⟩ := tabC_z PE x j
    refine FlockComplete.commit0Cut_eq _ _ _ _ (by simp [FlockComplete.encodeRowsZk]) (fun q hq => ?_) hrow0 hsalt0
    have hq' : q < (tabC PE x j).z.nS + (tabC PE x j).z.nU := by rw [hd]; exact hq
    rw [hleaf0]
    refine ((leafAt_cutAt PE x (czExe PE x c) (wtOf PE x w) (UE.tape x τ).1
        (exeOf (tabC PE x) (czExe PE x c) (wtOf PE x w) (UE.tape x τ).1 (UE.tape x τ).2.1) j hq').trans
      (exeOf_inl PE (TapeLayout.exe PE) exeTape (agrees0_exe PE) w τ (czExe PE x c) j ⟨q, hq'⟩)).trans ?_
    rw [FlockComplete.tablesP, FlockSoundness.Refine.getElem!_range_map _ hjt]
    rfl
  · congr 1
    have hrep : (srcE x c w τ j.val).rep r.val = repSrcCut PE x (czExe PE x c) (cutE x c w τ) j r := by
      unfold srcE tabSrcCut
      rw [dite_eq_left j.isLt]
      exact dite_eq_left r.isLt
    have hm : (FlockDeploy.tabsOf (stsOf x))[j.val]!.m = (stAt x j).m := by rw [hget]; rfl
    have hk : (FlockDeploy.tabsOf (stsOf x))[j.val]!.kLog = (stAt x j).c.kLog := by rw [hget]; rfl
    rw [hrep, hm, hk]
    have hpH : (FlockComplete.padsOf (UE.tapeZk τ) j.val r.val
        (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).padH.size =
          _root_.Flock.Zk.K_PAD := by
      simp [FlockComplete.padsOf]
    have hNq : (tabC PE x j).z.nQ + (tabC PE x j).z.nPU = Composed.padNOf (zkTab x j).table (stAt x j) := by
      have e1 : (tabC PE x j).z.nQ = _root_.Flock.Zk.Q := rfl
      have e2 : (tabC PE x j).z.nPU = Composed.padNOf (zkTab x j).table (stAt x j) - _root_.Flock.Zk.Q := rfl
      have := (padN_bounds x j).1
      omega
    refine FlockComplete.padsTreeCut_eq _ _ _ (by rw [Array.size_append, FlockComplete.padsOf_size, hpH])
      (fun q hq => ?_) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    have hq' : q < (tabC PE x j).z.nQ + (tabC PE x j).z.nPU := by rw [hNq]; exact hq
    have h1 := padLeafCut_cutAt PE x (czExe PE x c) (wtOf PE x w) (UE.tape x τ).1
      (exeOf (tabC PE x) (czExe PE x c) (wtOf PE x w) (UE.tape x τ).1 (UE.tape x τ).2.1) j r hq'
    have h2 := exeOf_pads PE w τ (czExe PE x c) j r ⟨q, hq'⟩
    simp only [repSrcCut]
    unfold cutE
    rw [h1]
    exact h2

end Claims.ZKMal.Masked
