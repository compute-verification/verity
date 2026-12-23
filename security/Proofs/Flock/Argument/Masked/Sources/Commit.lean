import Proofs.Flock.Argument.Masked.Sources.Model

/-!
# The commitments from the source's leaves, at our table (`SrcCommitZ`)

The model's output keeps its pre-final leaves whole, admitted or not (`cutZk_leaves`), and they are the executable's
leaves of the model's columns under the cell's salts (`viewExe_leaves`), so level 0's leaf at each tree position is the
honest prover's (`leaf0Z`, from `Sources/Model.lean`'s reading), and so is each pads leaf (`padLeafC_cutZk`, `padExeZ`);
a tree is a function of its leaves, so the two commitments agree but what only the final message reads (`srcCommitZ`,
the deployed `simCommit` at our table).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The model's output keeps its leaves -/

/-- **The model's output as a cut**: the view with every guarded message sent at an admitted coin, the abort else. -/
noncomputable def cutZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    ((tabZk z.table t).T (czZk s t z.table c)).tab.Cut :=
  match oZk s t z c w cell with
  | .inl v => Claims.ZKMal.Masked.viewCut v
  | .inr cut => cut

/-- **The source's level-0 leaves are the model's cut's**, by tree position. -/
theorem srcZk_leaf0 (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    (srcZk s t z c w cell 0).leaf0 = leafAtC z.table t (czZk s t z.table c) (cutZk s t z c w cell) := by
  unfold srcZk cutZk
  generalize oZk s t z c w cell = o
  cases o <;> rfl

/-- **The source's pads leaves are the model's cut's**, by tree position. -/
theorem srcZk_padLeaf (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).padLeaf = padLeafC z.table t (czZk s t z.table c) (cutZk s t z c w cell) r := by
  unfold srcZk cutZk
  generalize oZk s t z c w cell = o
  cases o with
  | inl v =>
    show ((tabSrcViewC z.table t _ v 0).rep r.val).padLeaf = _
    unfold tabSrcViewC tabSrcCutC
    rw [ite_eq_left rfl]
    dsimp only
    rw [dite_eq_left r.isLt, ite_eq_left rfl]
    dsimp only
    rw [dite_eq_left r.isLt]
    simp only [repSrcC, Fin.eta]
  | inr cut =>
    show ((tabSrcCutC z.table t _ cut 0).rep r.val).padLeaf = _
    unfold tabSrcCutC
    rw [ite_eq_left rfl]
    dsimp only
    rw [dite_eq_left r.isLt]
    simp only [repSrcC, Fin.eta]

/-- **The model's cut keeps the real view's leaves**, admitted or not (`viewCut`, `Table.cut` keep `leaves0` and
`leavesP` whole). -/
theorem cutZk_leaves (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    (cutZk s t z c w cell).leaves0 =
        (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
          (cellRandZk z c cell).2).leaves0 ∧
      (cutZk s t z c w cell).leavesP =
        (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
          (cellRandZk z c cell).2).leavesP := by
  unfold cutZk oZk outExe
  by_cases hA : (tabZk z.table t).Admits (czZk s t z.table c)
  · rw [ite_eq_left hA]
    exact ⟨rfl, rfl⟩
  · rw [ite_eq_right hA]
    exact ⟨rfl, rfl⟩

/-- **The real view's leaves at the cell's reading** are the executable's leaves (`Masked.viewPre_viewExe`). -/
theorem viewExe_leaves (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
        (cellRandZk z c cell).2).leaves0 =
      (((tabZk z.table t).T (czZk s t z.table c)).preWith (witZk z.table t w) (readZ z cell).1
        fun p => ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 p
          ((readZ z cell).2.1 p)).leaves0 ∧
    (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
        (cellRandZk z c cell).2).leavesP =
      (((tabZk z.table t).T (czZk s t z.table c)).preWith (witZk z.table t w) (readZ z cell).1
        fun p => ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 p
          ((readZ z cell).2.1 p)).leavesP := by
  rw [cellRandZk_eq]
  have h := Claims.ZKMal.viewPre_viewExe ((tabZk z.table t).T (czZk s t z.table c)) (witZk z.table t w)
    (readZ z cell).1 (readZ z cell).2.1 (readZ z cell).2.2
  exact ⟨congrArg (·.leaves0) h, congrArg (·.leavesP) h⟩

/-- **The model's level-0 leaf at tree position `q`** is the executable's leaf of the model's column there, under the
cell's salt there (`Masked.viewPre_viewExe`). -/
theorem leafAtC_cutZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {q : ℕ} (hq : q < (tabZk z.table t).z.nS + (tabZk z.table t).z.nU) :
    leafAtC z.table t (czZk s t z.table c) (cutZk s t z c w cell) q =
      ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 (.inl ⟨q, hq⟩)
        ((readZ z cell).2.1 (.inl ⟨q, hq⟩)) := by
  set T := (tabZk z.table t).T (czZk s t z.table c)
  have hL : (cutZk s t z c w cell).leaves0 =
      (fun a => T.exeLeaf (witZk z.table t w) (readZ z cell).1 (.inl (T.s0 (.inl a)))
          ((readZ z cell).2.1 (.inl (T.s0 (.inl a)))),
        fun u => T.exeLeaf (witZk z.table t w) (readZ z cell).1 (.inl (T.s0 (.inr u)))
          ((readZ z cell).2.1 (.inl (T.s0 (.inr u))))) :=
    (cutZk_leaves z c w cell).1.trans (viewExe_leaves z c w cell).1
  unfold leafAtC
  rw [dite_eq_left_of_eq_true (eq_true hq), hL]
  rcases h : T.s0.symm ⟨q, hq⟩ with a | u
  · have e : T.s0 (.inl a) = ⟨q, hq⟩ := by rw [← h, Equiv.apply_symm_apply]
    simp only [e]
  · have e : T.s0 (.inr u) = ⟨q, hq⟩ := by rw [← h, Equiv.apply_symm_apply]
    simp only [e]

/-- **The model's level-0 column at tree position `q`, as a row, is the honest prover's** (the deployed `row0_exe`, at
one table): `encodeRowsZk`'s row `q` of the honest packed table with `maskTape cell`'s extra lanes and paddings. -/
theorem row0Z (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (q : Fin ((tabZk z.table t).z.nS + (tabZk z.table t).z.nU)) :
    ZkView.row0 (((tabZk z.table t).T (czZk s t z.table c)).col0At (witZk z.table t w) (readZ z cell).1 q) =
      (FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0))[q.val]! := by
  obtain ⟨hnL, hL, htp, ht, hd, -⟩ := tabZ_z z
  obtain ⟨hs1, hs2, hcols⟩ := tabSizesZ z
  have hq : q.val < 2 ^ (lv0Z z).d := by rw [← hd]; exact q.isLt
  obtain ⟨hpad, hext, hextPad⟩ := lanePads_readZ z cell
  rw [show ((tabZk z.table t).T (czZk s t z.table c)).col0At (witZk z.table t w) (readZ z cell).1 q =
      Composed.colAt ((tabZk z.table t).T (czZk s t z.table c)) z.table.sch.level₀.logCols (witZk z.table t w)
        (readZ z cell).1 q.val from Composed.coinedOf_col0At _ z.table t _ hs1 hs2 _ _ _, hcols]
  refine FlockComplete.row0_eq_encodeRowsZk (lv0Z z) _ _ _ _ hq hnL hL htp ht _ (fun l => ?_) (fun r i => ?_)
  · show ∑ col, ((tabZk z.table t).T (czZk s t z.table c)).lanes (witZk z.table t w) (readZ z cell).1.1 l col *
        Composed.eAt (lv0Z z).cols q.val col +
      ∑ k, (readZ z cell).1.2.1.1 l k * Composed.gAt (lv0Z z).cols q.val k = _
    simp only [lanes_readZ, hpad]
  · show ∑ col, (readZ z cell).1.2.1.2.1 r i col * Composed.eAt (lv0Z z).cols q.val col +
      ∑ k, (readZ z cell).1.2.1.2.2 r i k * Composed.gAt (lv0Z z).cols q.val k = _
    simp only [hext, hextPad]

/-- **The model's level-0 leaf at tree position `q` is the honest prover's** (the deployed `exeOf_inl`, at one table):
`hm96-sha512/v1`'s leaf of `encodeRowsZk`'s row `q` of the honest packed table under `maskTape cell`'s level-0 salt
`q`, at every coin (`row0Z`, `salt0_readZ`). -/
theorem leaf0Z (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {q : ℕ} (hq : q < 2 ^ (lv0Z z).d) :
    (srcZk s t z c w cell 0).leaf0 q =
      _root_.Flock.MerkleScheme.hm96Sha512.leaf
        (FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
          ((maskTape cell).extra 0) ((maskTape cell).lanePad 0))[q]!
        (FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q)) := by
  obtain ⟨-, -, -, -, hd, -⟩ := tabZ_z z
  have hq' : q < (tabZk z.table t).z.nS + (tabZk z.table t).z.nU := by rw [hd]; exact hq
  rw [srcZk_leaf0, leafAtC_cutZk z c w cell hq']
  show _root_.Flock.MerkleScheme.hm96Sha512.leaf
      (ZkView.row0 (((tabZk z.table t).T (czZk s t z.table c)).col0At (witZk z.table t w) (readZ z cell).1 ⟨q, hq'⟩))
      (ZkView.saltBytes ((readZ z cell).2.1 (.inl ⟨q, hq'⟩))) = _
  rw [row0Z, salt0_readZ]

/-- **The model's pads leaf at tree position `q`** is the executable's leaf of the model's pads column there, under the
cell's salt there (`Masked.viewPre_viewExe`). -/
theorem padLeafC_cutZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {q : ℕ}
    (hq : q < (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU) :
    padLeafC z.table t (czZk s t z.table c) (cutZk s t z c w cell) r q =
      ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 (.inr (.inl (r, ⟨q, hq⟩)))
        ((readZ z cell).2.1 (.inr (.inl (r, ⟨q, hq⟩)))) := by
  unfold padLeafC
  rw [dite_eq_left_of_eq_true (eq_true hq), (cutZk_leaves z c w cell).2, (viewExe_leaves z c w cell).2]
  rcases h : (((tabZk z.table t).T (czZk s t z.table c)).sP r).symm ⟨q, hq⟩ with a | u
  · have e : ((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a) = ⟨q, hq⟩ := by
      rw [← h, Equiv.apply_symm_apply]
    simp only [ZkView.Coined.preWith, e]
  · have e : ((tabZk z.table t).T (czZk s t z.table c)).sP r (.inr u) = ⟨q, hq⟩ := by
      rw [← h, Equiv.apply_symm_apply]
    simp only [ZkView.Coined.preWith, e]

/-! ## The trees from the leaves -/

section Trees

open _root_.Flock FlockComplete

/- Copies of private deployed lemmas; delete when the deployed ones are public: `hm96Ops_leafZ`, `ofSha512_sha512Z`,
`leafWith_ofSha512Z`, `commit0Cut_eqZ` and `padsTreeCut_eqZ` are `Claims/ZK/SimCommit.lean`'s private `hm96Ops_leaf`,
`ofSha512_sha512`, `leafWith_ofSha512`, `commit0Cut_eq` and `padsTreeCut_eq`. -/

/-- `hm96-sha512/v1`'s leaf through SHA-512 is a pure value of `PS`. -/
theorem hm96Ops_leafZ (row : Array F128) (salt : ByteArray) :
    (MerkleScheme.hm96Sha512.opsWith (Hashes.ofSha512 Sha512.hash : Hashes PS)).leaf row salt =
      pure (MerkleScheme.hm96Sha512.leaf row salt) := rfl

theorem ofSha512_sha512Z (b : ByteArray) :
    (Hashes.ofSha512 Sha512.hash : Hashes PS).sha512 b = pure (Sha512.hash b) := rfl

theorem leafWith_ofSha512Z (x salt : ByteArray) :
    Hm96.Default512.leafWith (Hashes.ofSha512 Sha512.hash : Hashes PS) x salt = pure (Hm96.Default512.leaf x salt) :=
  rfl

/-- **Level 0's tree from its leaves is the prover's** but its rows and salts: where the source's leaf at each tree
position is `hm96-sha512/v1`'s leaf of row `q` under salt `q`, and its rows and salts are empty. -/
theorem commit0Cut_eqZ (lv : Level) (src : TabSrc) (rows : Array (Array F128)) (salt : ℕ → ByteArray)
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
  simp only [hm96Ops_leafZ, Array.mapM_pure, pure_bind, _root_.map_bind, map_pure, hL, hR, hS]
  refine _root_.bind_congr fun _ => ?_
  rfl

/-- **A rep's pads tree from its leaves is the prover's** but its columns and salts: where the source's pads leaf at
each of the `n` tree positions is the leaf of the codes of `h ‖ pad_h` and `μ ‖ pad_μ` there under salt `j`, and its
columns and salts are zero and empty. -/
theorem padsTreeCut_eqZ (src : RepSrc) (p : PadsZk) (salt : ℕ → ByteArray) {n : ℕ}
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
  simp only [ofSha512_sha512Z, leafWith_ofSha512Z, pure_bind, Array.mapM_pure, _root_.map_bind, map_pure, hL, hC, hM, hP]
  refine _root_.bind_congr fun _ => ?_
  rfl

/-- **A commitment from a source, its rows and salts erased, is the commitment from the source with no rows and salts.** -/
theorem eraseC_commit0Cut (ms : MerkleScheme) (lv : Level) (src : TabSrc) :
    eraseC <$> commit0Cut (Hashes.ofSha512 Sha512.hash : Hashes PS) ms lv src =
      commit0Cut (Hashes.ofSha512 Sha512.hash : Hashes PS) ms lv
        { src with row0 := fun _ => #[], salt0 := fun _ => ByteArray.empty } := by
  unfold commit0Cut
  dsimp only
  rw [_root_.map_bind]
  refine _root_.bind_congr fun _ => ?_
  rw [map_pure]
  simp only [eraseC, Array.map_map]
  rfl

/-- **A pads commitment from a source, its columns and salts erased, is the commitment from the source with none.** -/
theorem eraseIC_padsTreeCut (n : ℕ) (src : RepSrc) :
    eraseIC <$> padsTreeCut (Hashes.ofSha512 Sha512.hash : Hashes PS) n src =
      padsTreeCut (Hashes.ofSha512 Sha512.hash : Hashes PS) n
        { src with ch := fun _ => 0, cm := fun _ => 0, padSalt := fun _ => ByteArray.empty } := by
  unfold padsTreeCut
  dsimp only
  rw [_root_.map_bind]
  refine _root_.bind_congr fun _ => ?_
  rw [map_pure]
  simp only [eraseIC, Array.map_map]
  rfl

end Trees

/-! ## `SrcCommitZ` -/

/-- **The headline's table commits with `hm96-sha512/v1`.** -/
theorem merkle_ctxZ (hc : CtxZ s t) : (stZ t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := by
  obtain ⟨p, sample, h, hT, hcnt, hs⟩ := hc
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcnt hs
  have hl : (Verity.Flock.Masked.tags s.profile.files).merkleLeaf = "hm96-sha512/v1" := hT.leaf
  rw [stZ_setup]
  exact FlockSoundness.Discharge.Hidden.setupHidden_hm96 hl hst

/-- **`SrcCommitZ`**: the source's leaves are the honest prover's (`leaf0Z`, `padExeZ`), and a tree is a function of
its leaves (`commit0Cut_eqZ`, `padsTreeCut_eqZ`). -/
theorem srcCommitZ (z : ZkHidden.ZkTab t) : SrcCommitZ s t z := by
  intro hc w _ c cell l
  have hms := merkle_ctxZ hc
  have hm : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  have hk : (stZ t).kLog = t.c.kLog := by rw [stZ_setup]; rfl
  refine ⟨?_, fun r => ?_⟩
  · congr 1
    rw [eraseC_commit0Cut, hms]
    unfold FlockComplete.commitPZk
    obtain ⟨-, -, -, -, hd, -⟩ := tabZ_z z
    refine commit0Cut_eqZ _ _ _ _ (by simp [FlockComplete.encodeRowsZk]) (fun q hq => ?_) (fun _ => rfl)
      (fun _ => rfl)
    exact leaf0Z z c w cell hq
  · congr 1
    rw [eraseIC_padsTreeCut]
    have hpH : (padsZ t z cell r.val).padH.size = _root_.Flock.Zk.K_PAD := by
      simp [padsZ, FlockComplete.padsOf]
    have hNq : (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU = Composed.padNOf z.table t := by
      have e1 : (tabZk z.table t).z.nQ = _root_.Flock.Zk.Q := rfl
      have e2 : (tabZk z.table t).z.nPU = Composed.padNOf z.table t - _root_.Flock.Zk.Q := rfl
      have := (padN_boundsZ z).1
      omega
    have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := by
      unfold layZ
      rw [hm, hk]
    refine padsTreeCut_eqZ _ _ _ (by rw [Array.size_append, FlockComplete.padsOf_size, hpH])
      (fun q hq => ?_) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    have hq' : q < (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU := by
      rw [hNq]
      rw [hlay] at hq
      exact hq
    show ((srcZk s t z c w cell 0).rep r.val).padLeaf q = _
    rw [srcZk_padLeaf, padLeafC_cutZk z c w cell r hq', padExeZ z c w cell r ⟨q, hq'⟩]
    simp only [padsZ, hlay]

end FlockArgument.Masked
