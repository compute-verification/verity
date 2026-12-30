module

public import Proofs.Constructions.Flock.Masked.Sources.Model
public import Proofs.Flock.Claims.ZK.SimCommit
import all Proofs.Flock.Claims.ZK.SimCommit

/-!
# The commitments from the source's leaves

`srcCommitZ`: the model's output keeps its leaves whole, at refused coins too, and they are the honest prover's, so the
commitments built from them agree with the honest ones but for what only the final message reads.
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open private commit0Cut_eq padsTreeCut_eq from Proofs.Flock.Claims.ZK.SimCommit

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}
variable (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell)

/-- The source's level-0 leaves are the model's cut's, by tree position. -/
theorem srcZk_leaf0 :
    (srcZk s t z c w cell 0).leaf0 = leafAtC z.table t (czZk s t z.table c) (cutZk s t z c w cell) := by
  unfold srcZk cutZk
  generalize oZk s t z c w cell = o
  cases o <;> rfl

/-- The model's leaf at a position of a tree, admitted or not, is the executable's leaf of the model's column there,
under the cell's salt there: of level 0's tree and of each repetition's pads tree. -/
theorem cutZk_leaf :
    (∀ {q : ℕ} (hq : q < (tabZk z.table t).z.nS + (tabZk z.table t).z.nU),
      leafAtC z.table t (czZk s t z.table c) (cutZk s t z c w cell) q = (tabCZ s t z c).exeLeaf (witZk z.table t w)
        (readZ z cell).1 (.inl ⟨q, hq⟩) ((readZ z cell).2.1 (.inl ⟨q, hq⟩))) ∧
    ∀ (r : Fin 2) {q : ℕ} (hq : q < (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU),
      padLeafC z.table t (czZk s t z.table c) (cutZk s t z c w cell) r q = (tabCZ s t z c).exeLeaf (witZk z.table t w)
        (readZ z cell).1 (.inr (.inl (r, ⟨q, hq⟩))) ((readZ z cell).2.1 (.inr (.inl (r, ⟨q, hq⟩)))) := by
  obtain ⟨_, _, _, _, hcut⟩ := cutZk_kept z c w cell
  have h := Claims.ZKMal.viewPre_viewExe (tabCZ s t z c) (witZk z.table t w) (readZ z cell).1 (readZ z cell).2.1
    (readZ z cell).2.2
  let leaf := fun p => (tabCZ s t z c).exeLeaf (witZk z.table t w) (readZ z cell).1 p ((readZ z cell).2.1 p)
  have h0 : (cutZk s t z c w cell).leaves0 =
      ((tabCZ s t z c).preWith (witZk z.table t w) (readZ z cell).1 leaf).leaves0 :=
    (congrArg (·.leaves0) hcut).trans (congrArg (·.leaves0) h)
  have hP : (cutZk s t z c w cell).leavesP =
      ((tabCZ s t z c).preWith (witZk z.table t w) (readZ z cell).1 leaf).leavesP :=
    (congrArg (·.leavesP) hcut).trans (congrArg (·.leavesP) h)
  simp only [ZkView.Coined.preWith] at h0 hP
  have e (cut : ((tabZk z.table t).T (czZk s t z.table c)).tab.Cut) (r : Fin 2) : padLeafC z.table t _ cut r =
      Claims.ZKMal.Masked.treeAt (((tabZk z.table t).T (czZk s t z.table c)).sP r) ByteArray.empty (cut.leavesP r).1
        (cut.leavesP r).2 := rfl
  refine ⟨fun hq => Claims.ZKMal.Masked.treeAt_eq (tabCZ s t z c).s0 (F := fun p => leaf (.inl p)) (fun _ => ?_)
      (fun _ => ?_) hq,
    fun r q hq => (congrFun (e _ r) q).trans <| Claims.ZKMal.Masked.treeAt_eq ((tabCZ s t z c).sP r)
      (F := fun p => leaf (.inr (.inl (r, p)))) (fun _ => ?_) (fun _ => ?_) hq⟩
  · rw [h0]
  · rw [h0]
  · rw [hP]
  · rw [hP]

/-- The model's level-0 column at tree position `q`, as a row, is the honest prover's row. -/
theorem row0Z (q : Fin ((tabZk z.table t).z.nS + (tabZk z.table t).z.nU)) :
    ZkView.row0 ((tabCZ s t z c).col0At (witZk z.table t w) (readZ z cell).1 q) =
      (FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
        ((maskTape cell).extra 0) ((maskTape cell).lanePad 0))[q.val]! :=
  Claims.ZKMal.Masked.row0_any _ z (czZk s t z.table c) (witZk z.table t w) (readZ z cell).1 (lanes_readZ z c w cell)
    (lanePads_readZ z cell).1 (lanePads_readZ z cell).2.1 (lanePads_readZ z cell).2.2 q

/-- The model's level-0 leaf at tree position `q` is the honest prover's, at every coin. -/
theorem leaf0Z {q : ℕ} (hq : q < 2 ^ (lv0Z z).d) : (srcZk s t z c w cell 0).leaf0 q =
      _root_.Flock.MerkleScheme.hm96Sha512.leaf
        (FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
          ((maskTape cell).extra 0) ((maskTape cell).lanePad 0))[q]!
        (FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q)) := by
  obtain ⟨-, -, -, -, hd, -⟩ := tabZ_z z
  have hq' : q < (tabZk z.table t).z.nS + (tabZk z.table t).z.nU := by rw [hd]; exact hq
  rw [srcZk_leaf0, (cutZk_leaf z c w cell).1 hq']
  show _root_.Flock.MerkleScheme.hm96Sha512.leaf
      (ZkView.row0 ((tabCZ s t z c).col0At (witZk z.table t w) (readZ z cell).1 ⟨q, hq'⟩))
      (ZkView.saltBytes ((readZ z cell).2.1 (.inl ⟨q, hq'⟩))) = _
  rw [row0Z, salt0_readZ]

section Trees

open _root_.Flock FlockComplete

/-- A commitment from a source, its rows and salts erased, is the commitment from the source with no rows and salts. -/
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

/-- A pads commitment from a source, its columns and salts erased, is the commitment from the source with none. -/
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

/-- The commitments built from the source's leaves agree with the honest prover's but for their rows, columns and salts,
which the bodies do not read. -/
theorem srcCommitZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    FlockComplete.eraseC <$> FlockComplete.commit0Cut Claims.ZKMal.Masked.hsE (stZ t).merkle
        (z.sch.levels.getD 0 default) (srcZk s t z c w cell 0) =
      FlockComplete.eraseC <$> commitHZ Claims.ZKMal.Masked.hsE z w cell ∧
    ∀ r : Fin 2,
      FlockComplete.eraseIC <$> FlockComplete.padsTreeCut Claims.ZKMal.Masked.hsE
          (((layZ t z).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE)
          ((srcZk s t z c w cell 0).rep r.val) =
        FlockComplete.eraseIC <$> commitPadsZ Claims.ZKMal.Masked.hsE z cell r.val := by
  have hms : (stZ t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := by rw [stZ_setup]; exact merkleZ hc
  refine ⟨?_, fun r => ?_⟩
  · rw [eraseC_commit0Cut]
    unfold commitHZ FlockComplete.commitPZk
    rw [hms]
    obtain ⟨-, -, -, -, hd, -⟩ := tabZ_z z
    refine commit0Cut_eq _ _ _ _ (by simp [FlockComplete.encodeRowsZk]) (fun q hq => ?_) (fun _ => rfl)
      (fun _ => rfl)
    exact leaf0Z z c w cell hq
  · rw [eraseIC_padsTreeCut]
    have hpH : (padsZ t z cell r.val).padH.size = _root_.Flock.Zk.K_PAD := by
      simp [padsZ, FlockComplete.padsOf]
    refine padsTreeCut_eq _ _ _ (by rw [Array.size_append, FlockComplete.padsOf_size, hpH])
      (fun q hq => ?_) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    have hq' : q < (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU := by
      rw [layZ_eq] at hq
      exact hq.trans_eq (Nat.add_sub_of_le (Claims.ZKMal.Masked.padN_bounds_any z).1).symm
    show ((srcZk s t z c w cell 0).rep r.val).padLeaf q = _
    rw [srcZk_padLeaf, (cutZk_leaf z c w cell).2 r hq', padExeZ z c w cell r ⟨q, hq'⟩]

end FlockArgument.Masked
