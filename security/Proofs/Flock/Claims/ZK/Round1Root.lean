module

public import Proofs.Flock.Claims.ZK.Round1Pads
public import Proofs.Flock.Claims.ZK.ExeLayout
public import Proofs.Flock.Claims.ZK.HiSalts
public import Proofs.Flock.Claims.ZK.SimInner
public import Proofs.Flock.Claims.Complete.Zk.InnerMerkle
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
import Proofs.Flock.Claims.Complete.Zk.InnerGo
import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictInner
import Proofs.Flock.Soundness.Refine.Arith

/-!
# Round `1` of the masked session: the pads root at the executable's layout

The masked session's second body absorbs table `0`'s rep `0` pads root (`FlockComplete.sessionPZk_go_round1`),
`innerCommitP`'s root of the tape's pads. Here that root is the model's:

* `FlockComplete.innerCommitP_root_layerOf`: `innerCommitP`'s root is `layerOf`'s, of the leaves
  `H(H(c_h(p) ‖ c_μ(p)), salt p)`, where `c_h`, `c_μ` are the codes of `h ‖ pad_h` and `μ ‖ pad_μ` at `X = p + 1`
  (`Zk.codeAt`).
* `Composed.sum_padCode`: `padColAt`'s sums, each pad at its layout index (`padIdx`, a bijection onto the layout's
  `n_E + 4` positions: `Composed.padIdxEquiv`) and padding symbol `j` at `len + j`, are the code's sum over the array.
* `Masked.padsColumn_any`: any `--zk` table's pads column and salt read from a cell are the codes of the tape's pads and
  the tape's salt (`Masked.pads_base`). `Masked.exeOf_pads`: so at the executable's layout (`TapeLayout.exe`), the
  executable's pads leaf of the cut's view at tree position `p` is `innerCommitP`'s leaf `p` of the tape's pads, under
  the tape's pads salt `p`, at every coin vector.
* `Masked.innerRoot_exe`: the root of the tape's pads is `layerOf`'s of the cut's pads leaves by tree position
  (`Masked.leafAtP`).
-/

@[expose] public section

namespace FlockComplete

open Flock FlockDeploy

/-- Entry `|a| + k` of `a ++ b` is `b`'s entry `k`. -/
theorem get_append_right (a b : Array F128) {k : ℕ} (hk : k < b.size) : (a ++ b)[a.size + k]! = b[k]! := by
  rw [getElem!_pos (a ++ b) _ (by simp; omega), getElem!_pos b k hk, Array.getElem_append_right (by omega)]
  simp

/-- `layerOf`'s level `h ≤ d` has `2^(d-h)` nodes. -/
theorem layerOf_size (nd : ByteArray → ByteArray → ByteArray) (d : ℕ) (lf : ℕ → ByteArray) :
    ∀ h ≤ d, (layerOf nd d lf h).size = 2 ^ (d - h)
  | 0, _ => by simp [layerOf]
  | h + 1, hh => by
    have ih := layerOf_size nd d lf h (by omega)
    simp only [layerOf, Array.size_map, Array.size_range]
    rw [ih, show d - h = d - (h + 1) + 1 by omega, Nat.pow_succ, Nat.mul_div_cancel _ (by norm_num)]

/-- **A pads tree of `n = 2^k` leaves is `layerOf`'s** of its leaves, level by level. -/
theorem innerTree_layerOf {n : ℕ} {ic : InnerCommit} (hT : InnerTree (Hashes.ofSha512 Sha512.hash) n ic)
    (lf : ℕ → ByteArray) (hlf : ∀ j < n, (ic.layers[0]!)[j]! = lf j) (hn : n = 2 ^ Nat.log2 n) :
    ∀ h ≤ Nat.log2 n, ∀ i < 2 ^ (Nat.log2 n - h),
      (ic.layers[h]!)[i]! = (layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h)[i]!
  | 0, _, i, hi => by
    rw [hlf i (by rw [hn]; simpa using hi)]
    simp only [layerOf]
    rw [getElem!_pos _ i (by simpa using hi)]
    simp
  | h + 1, hh, i, hi => by
    have hi' : i < 2 ^ (Nat.log2 n - h - 1) := by
      rwa [show Nat.log2 n - h - 1 = Nat.log2 n - (h + 1) by omega]
    have hnode := hT.node h (by omega) i hi'
    have hs := layerOf_size (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h (by omega)
    have hd : 2 ^ (Nat.log2 n - h) = 2 * 2 ^ (Nat.log2 n - (h + 1)) := by
      rw [show Nat.log2 n - h = Nat.log2 n - (h + 1) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
    rw [innerTree_layerOf hT lf hlf hn h (by omega) (2 * i) (by omega),
      innerTree_layerOf hT lf hlf hn h (by omega) (2 * i + 1) (by omega)] at hnode
    have e2 : (MerkleOps.hm96With (Hashes.ofSha512 Sha512.hash : Hashes V)).node
        (layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h)[2 * i]!
        (layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h)[2 * i + 1]! =
      .ok (Sha512.hash ((layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h)[2 * i]! ++
        (layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h)[2 * i + 1]!)) := rfl
    rw [e2, Except.ok.injEq] at hnode
    rw [← hnode]
    have hk : i < (layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h).size / 2 := by
      rw [hs, hd, Nat.mul_div_cancel_left _ (by norm_num)]
      exact hi
    show _ = ((Array.range ((layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h).size / 2)).map fun i =>
      Sha512.hash ((layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h)[2 * i]! ++
        (layerOf (fun l r => Sha512.hash (l ++ r)) (Nat.log2 n) lf h)[2 * i + 1]!))[i]!
    rw [getElem!_pos _ i (by simpa using hk)]
    simp

/-- `innerCommitP`'s salts are the tape's, each fitted to 192 bytes. -/
theorem innerCommitP_salts {hs : Hashes V} {p : PadsZk} {salt : ℕ → ByteArray} {ic : InnerCommit}
    (h : innerCommitP hs p salt = .ok ic) :
    ic.salts = (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
      fun j => fitBytes 192 (salt j) := by
  unfold innerCommitP at h
  obtain ⟨leaves, -, h⟩ := FlockSoundness.Refine.ebind_ok h
  obtain ⟨r, -, h⟩ := FlockSoundness.Refine.ebind_ok h
  cases h
  rfl

/-- **`innerCommitP`'s root is `layerOf`'s**, of the leaves `H(H(c_h(j) ‖ c_μ(j)), salt j)`. -/
theorem innerCommitP_root_layerOf {p : PadsZk} {salt : ℕ → ByteArray} {ic : InnerCommit}
    (h : (innerCommitP (Hashes.ofSha512 Sha512.hash) p salt : V InnerCommit) = .ok ic) :
    ic.root = (layerOf (fun l r => Sha512.hash (l ++ r))
      (Nat.log2 ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE))
      (fun j => Hm96.Default512.leaf (Sha512.hash ((Zk.codeAt (p.h ++ p.padH) j).toBytes ++
        (Zk.codeAt (p.mu ++ p.padMu) j).toBytes)) (fitBytes 192 (salt j)))
      (Nat.log2 ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)))[0]! := by
  have hT := innerCommitP_tree h
  obtain ⟨hch, hcm⟩ := Replay.innerCommitP_rows h
  have hsl := innerCommitP_salts h
  set n := (p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE with hN
  have hpow : n = 2 ^ Nat.log2 n := innerCols_pow _
  rw [hT.root]
  refine innerTree_layerOf hT _ (fun j hj => ?_) hpow (Nat.log2 n) le_rfl 0 (by simp)
  have e := hT.leaf j hj
  change Except.ok (Hm96.Default512.leaf (Sha512.hash (ic.ch[j]!.toBytes ++ ic.cm[j]!.toBytes)) ic.salts[j]!) = _ at e
  rw [Except.ok.injEq] at e
  rw [← e, hch, hcm, hsl, Replay.map_get _ _ (by simpa using hj), Replay.map_get _ _ (by simpa using hj),
    Replay.map_get _ _ (by simpa using hj)]
  rw [getElem!_pos (Array.range n) j (by simpa using hj), Array.getElem_range]

end FlockComplete

namespace FlockSoundness.Discharge.Composed

open Flock FlockSoundness.Refine

local notation "𝔽" => FlockLevel3.GF128

/-- A pad's layout index is below `n_E + 4`. -/
theorem padIdx_lt {nE : ℕ} (p : ZK.PadIdx nE) : padIdx p < nE + 4 := by
  rcases p with k | j
  · show k.val < nE + 4
    omega
  · show nE + (![1, 2, 0, 3] : Fin 4 → ℕ) j < nE + 4
    fin_cases j <;> simp

theorem padIdx_injective {nE : ℕ} : Function.Injective (padIdx (nE := nE)) := by
  rintro (a | a) (b | b) h <;> simp only [padIdx] at h
  · exact congrArg Sum.inl (Fin.ext h)
  · have := a.isLt; fin_cases b <;> simp at h <;> omega
  · have := b.isLt; fin_cases a <;> simp at h <;> omega
  · fin_cases a <;> fin_cases b <;> simp at h ⊢

/-- **The pads layout's indices**: pad `i` at `padIdx i`, a bijection onto the layout's `n_E + 4` positions. -/
noncomputable def padIdxEquiv (nE : ℕ) : ZK.PadIdx nE ≃ Fin (nE + 4) :=
  Equiv.ofBijective (fun p => ⟨padIdx p, padIdx_lt p⟩)
    ((Fintype.bijective_iff_injective_and_card _).2
      ⟨fun a b h => padIdx_injective (congrArg Fin.val h), by simp [ZK.PadIdx]⟩)

/-- **`padColAt`'s sums are a code's sum over its array** `y` of `n_E + 4 + K` symbols, where pad `i` is `y`'s entry
`padIdx i` and padding symbol `j` is entry `n_E + 4 + j`. -/
theorem sum_padCode {nE K padLen : ℕ} (hpl : padLen = nE + 4) (y : Array F128) (ξ : 𝔽) (f : ZK.PadIdx nE → 𝔽)
    (g : Fin K → 𝔽) (hf : ∀ i, fOf y[padIdx i]! = f i) (hg : ∀ j : Fin K, fOf y[nE + 4 + j.val]! = g j) :
    ∑ i, ξ ^ padIdx i * f i + ∑ j : Fin K, ξ ^ (padLen + j.val) * g j =
      ∑ i : Fin (nE + 4 + K), fOf y[i.val]! * ξ ^ (i : ℕ) := by
  subst hpl
  rw [Fin.sum_univ_add]
  refine congrArg₂ (· + ·) ?_ (Finset.sum_congr rfl fun j _ => ?_)
  · exact Fintype.sum_equiv (padIdxEquiv nE) _ _ fun p => by
      show ξ ^ padIdx p * f p = fOf y[padIdx p]! * ξ ^ padIdx p
      rw [hf, mul_comm]
  · simp only [Fin.val_natAdd]
    rw [hg, mul_comm]

end FlockSoundness.Discharge.Composed

namespace Claims.ZKMal.Masked

open Claims FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge CoinLayer

attribute [local irreducible] Composed.treeEquiv

/-- **A `--zk` table's rep `r` pads column and salt at tree position `p`**, read from cell `j`: the codes of `h ‖ pad_h`
and `μ ‖ pad_μ` at `X = p + 1` and the tape's pads salt `p` fitted to 192 bytes (`exeOf_pads`' leaf's parts), at every
coin vector. -/
theorem padsColumn_any (P : Composed.LigProver) {st : _root_.Flock.Stmt} (z : ZkHidden.ZkTab st)
    (t : Fin Claims.Flock.zkTableCap → ExeCell) (μ : ℕ → ℕ → _root_.Flock.F128) (j : Fin Claims.Flock.zkTableCap)
    (c : Composed.CoinsZK (tabOf P z).Rest)
    (w : Model.Witness (tabOf P z).S.m) (r : Fin 2)
    (p : Fin ((tabOf P z).z.nQ + (tabOf P z).z.nPU)) :
    (((tabOf P z).T c).colPAt w (cellRead P z (t j)).1 r p).1 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).h ++
          (FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).padH) p.val) ∧
      (((tabOf P z).T c).colPAt w (cellRead P z (t j)).1 r p).2 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).mu ++
          (FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).padMu) p.val) ∧
      ZkView.saltBytes ((cellRead P z (t j)).2.1 (.inr (.inl (r, p)))) =
        FlockComplete.fitBytes 192 (({ exeTape t with mask := μ } : FlockComplete.TapeZk).innerSalt j.val r.val p.val) := by
  obtain ⟨hsz, hf, hfm, hg, hgm⟩ := pads_base z t j.isLt r c
  have hz := fits_zkTab P z
  have hpl : Composed.padLenOf z.table st = (tabOf P z).z.nE + 4 := by
    show _ = _ - 4 + 4
    simp only [Composed.padLenOf, _root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  set T : FlockComplete.TapeZk := { exeTape t with mask := μ } with hT
  set L := _root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0 with hLy
  set B : ZkView.Base (tabOf P z).z (tabOf P z).Hi := (cellRead P z (t j)).1 with hB
  set pd := FlockComplete.padsOf T j.val r.val L with hpd
  replace hsz : (pd.h ++ pd.padH).size = (tabOf P z).z.nE + 4 + (tabOf P z).z.nPad := hsz
  have hszm : (pd.mu ++ pd.padMu).size = (tabOf P z).z.nE + 4 + (tabOf P z).z.nPad := by
    rw [← hsz, Array.size_append, Array.size_append, hpd, FlockComplete.padsOf_size]
    simp [FlockComplete.padsOf]
  have h1 : (((tabOf P z).T c).colPAt w B r p).1 =
      fOf (_root_.Flock.Zk.codeAt (pd.h ++ pd.padH) p.val) := by
    rw [colPAt_any, ZkExec.fOf_codeAt _ p.val _ hsz]
    exact Composed.sum_padCode hpl (pd.h ++ pd.padH) (ZkLink.innerPt p.val) _ _ (fun i => (hf i).trans (by
      rcases i with k | i
      · rfl
      · fin_cases i <;> rfl)) hg
  have h2 : (((tabOf P z).T c).colPAt w B r p).2 =
      fOf (_root_.Flock.Zk.codeAt (pd.mu ++ pd.padMu) p.val) := by
    rw [colPAt_any, ZkExec.fOf_codeAt _ p.val _ hszm]
    exact Composed.sum_padCode hpl (pd.mu ++ pd.padMu) (ZkLink.innerPt p.val) _ _ hfm hgm
  have hp : p.val < _root_.Flock.Zk.Q + 2 ^ 64 := by
    have h1 := p.isLt
    have h2 : (tabOf P z).z.nQ ≤ _root_.Flock.Zk.Q := hz.nQ
    have h3 : (tabOf P z).z.nPU ≤ 2 ^ 64 := hz.nPU
    omega
  have hs : ZkView.saltBytes ((cellRead P z (t j)).2.1 (.inr (.inl (r, p)))) =
      FlockComplete.fitBytes 192 (T.innerSalt j.val r.val p.val) := by
    show ZkView.saltBytes ((t j).2.1.2.1 r (Fin.castLE (Nat.add_le_add hz.nQ hz.nPU) p)) =
      FlockComplete.fitBytes 192 (fAt ByteArray.empty (fun r => fAt ByteArray.empty
        (fun p => ZkView.saltBytes ((cellAt t j.val).2.1.2.1 r p)) p.val) r.val)
    rw [cellAt_lt t j.isLt, fAt_lt _ _ r.isLt, fitBytes_of_size (by rw [fAt_lt _ _ hp]; exact saltBytes_size _),
      fAt_lt _ _ hp]
    rfl
  exact ⟨h1, h2, hs⟩

/-- **Table `j`'s rep `r` pads leaf at tree position `p` is the masked prover's**: at the executable's layout, the
executable's leaf of the cut's view (`exeOf`) is `verifyInner`'s leaf of `innerCommitP`'s column `p`, the codes of
`h ‖ pad_h` and `μ ‖ pad_μ` at `X = p + 1`, under the tape's pads salt `p`, at every coin vector. -/
theorem exeOf_pads (P : Composed.LigProver) {x : Msg} (w : Claims.Flock.Wit)
    (t : Fin Claims.Flock.zkTableCap → ExeCell) (cz : ∀ j, Composed.CoinsZK (tabC P x j).Rest) (j : Fin (jOf x))
    (r : Fin 2) (p : Fin ((tabC P x j).z.nQ + (tabC P x j).z.nPU)) :
    exeOf (tabC P x) cz (wtOf P x w) ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).1
        ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).2.1 ⟨j, .inr (.inl (r, p))⟩ =
      _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash
        ((_root_.Flock.Zk.codeAt ((FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val
            r.val (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).h ++
          (FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val r.val
            (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).padH) p.val).toBytes ++
        (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val
            r.val (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).mu ++
          (FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val r.val
            (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).padMu) p.val).toBytes))
        (FlockComplete.fitBytes 192 (((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t).innerSalt j.val r.val
          p.val)) := by
  obtain ⟨h1, h2, hs⟩ :=
    padsColumn_any P (zkTab x j) t _ (Fin.castLE (jOf_le_cap x) j) (cz j) (wtOf P x w j) r p
  exact congrArg₂ _root_.Flock.Hm96.Default512.leaf
    (congrArg _root_.Flock.Sha512.hash (congrArg₂ (fun a b => _root_.Flock.F128.toBytes a ++ _root_.Flock.F128.toBytes b)
      h1 h2)) hs

/-- **Table `j`'s rep `r` pads root at the executable's layout is the model's**: where `innerCommitP` commits the tape's
pads, its root is `layerOf`'s of the cut's pads leaves by tree position (`leafAtP`), at every coin vector. -/
theorem innerRoot_exe (P : Composed.LigProver) {x : Msg} (w : Claims.Flock.Wit)
    (t : Fin Claims.Flock.zkTableCap → ExeCell) (cz : ∀ j, Composed.CoinsZK (tabC P x j).Rest) (j : Fin (jOf x))
    (r : Fin 2) {ic : FlockComplete.InnerCommit}
    (h : (FlockComplete.innerCommitP (_root_.Flock.Hashes.ofSha512 _root_.Flock.Sha512.hash)
        (FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val r.val
          (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0))
        (((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t).innerSalt j.val r.val) :
          _root_.Flock.V FlockComplete.InnerCommit) = .ok ic) :
    ic.root = (FlockComplete.layerOf (fun l r => _root_.Flock.Sha512.hash (l ++ r))
        (Nat.log2 (Composed.padNOf (zkTab x j).table (stAt x j)))
        (leafAtP P x cz (cutAt (tabC P x) cz (wtOf P x w) ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).1
          (exeOf (tabC P x) cz (wtOf P x w) ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).1
            ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).2.1)) j r)
        (Nat.log2 (Composed.padNOf (zkTab x j).table (stAt x j))))[0]! := by
  have hn : ((FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val r.val
        (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).h ++
      (FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val r.val
        (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).padH).size.nextPowerOfTwo *
        2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE = Composed.padNOf (zkTab x j).table (stAt x j) := by
    rw [Array.size_append, FlockComplete.padsOf_size]
    simp only [FlockComplete.padsOf, Array.size_map, Array.size_range]
    rfl
  rw [FlockComplete.innerCommitP_root_layerOf h, hn]
  have hN := padN_bounds x j
  have hpow := FlockComplete.innerCols_pow (Composed.padLenOf (zkTab x j).table (stAt x j) + _root_.Flock.Zk.K_PAD)
  have hNq : (tabC P x j).z.nQ + (tabC P x j).z.nPU = Composed.padNOf (zkTab x j).table (stAt x j) := by
    have e1 : (tabC P x j).z.nQ = _root_.Flock.Zk.Q := rfl
    have e2 : (tabC P x j).z.nPU = Composed.padNOf (zkTab x j).table (stAt x j) - _root_.Flock.Zk.Q := rfl
    omega
  rw [FlockComplete.layerOf_congr _ _ (fun q hq => ?_)]
  have hq' : q < (tabC P x j).z.nQ + (tabC P x j).z.nPU := by
    rw [hNq]
    exact lt_of_lt_of_eq hq hpow.symm
  rw [leafAtP_cutAt P x cz _ _ _ j r hq']
  exact (exeOf_pads P w t cz j r ⟨q, hq'⟩).symm

end Claims.ZKMal.Masked
