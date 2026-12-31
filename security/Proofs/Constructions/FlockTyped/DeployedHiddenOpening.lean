module

public import Proofs.Constructions.FlockTyped.DeployedHidden
public import Proofs.Constructions.FlockTyped.DeployedHiddenConverse

/-! **Masked Flock's opening against the deployed verifier, converse** (`hidden_runs`): at the deployed scheme and the
masked schedule, where the typed masked check holds and returns true, `Flock.Zk.ligerito` runs, and the deployed lane
phase's constraints are the check's hand-over rows. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof MerkleScheme)
open _root_.Flock.RecAlgebra (RunsT)
open Converse (roundsOf lanesAfter)

/-- **The converse at the deployed scheme** (`hm96-sha512/v1`): for 25 ≤ m ≤ 35 and the deployed masked schedule, on
coins of the deployed counts from round k (`HiddenAnswered`), a proof of the masked shape, level 0's padding at the
schedule's length and repetition one of two, a batched claim of total the clear T and a deployed basis that is its
typed basis at the original point (`hwidth`, `hbasis`): where the typed `checkHidden` holds its last equation and
returns true, the deployed masked opening runs from round k to `hiddenEnd` on every record whose rounds are the coins,
returning `hiddenRec`, and the deployed lane phase's constraints are the check's hand-over rows. -/
theorem hidden_runs (S : Constraints) (low : 25 ≤ S.m) (high : S.m ≤ 35) (sch : _root_.Flock.Schedule) (tPad : ℕ)
    (hsch : _root_.Flock.Zk.schedule false S.m = .ok (sch, tPad)) (cap : Array ByteArray) (p : LigeritoProof)
    (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ) (hr : r < 2) (basisAtD : Array F256 → ℕ → Array F256) (T : F128)
    (b : Batched F128 (Affine F128 (padCount S)) S) (hT : b.total = Affine.clear T) (C : Array (Array F128)) (k : ℕ)
    (hans : HiddenAnswered S.m C k) (hshape : HiddenShape S.m cap p z)
    (hwidth : (basisAtD (FlockSoundness.Refine.origE (wides (widesFrom (roundsOf C) (k + 2) (firstLanes S.m)))
      (levelArrays (lanesAfter S.m (roundsOf C) (k + 2)))) (lastCols S.m)).size = 2 ^ lastCols S.m)
    (hbasis : ∀ y < 2 ^ lastCols S.m, (basisAtD (FlockSoundness.Refine.origE
      (wides (widesFrom (roundsOf C) (k + 2) (firstLanes S.m))) (levelArrays (lanesAfter S.m (roundsOf C) (k + 2))))
      (lastCols S.m))[y]! = wide (Constructions.FlockTyped.basisAt (S.m - 7)
        (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
        (origT (widesFrom (roundsOf C) (k + 2) (firstLanes S.m)) (lanesAfter S.m (roundsOf C) (k + 2)) ++
          bitsT (lastCols S.m) y))) :
    let v := checkHidden omega packing.pack (fun c : F128 => c.lo.toNat) _root_.Flock.Zk.PAD_C hmNode hmLeaf 1536 S r
      cap.toList b ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear)
      (hiddenCoins S.m (roundsOf C) k) (hiddenOpenings S.m word p)
    Hold v.2.1 → v.2.2 = true →
      RunsT C (_root_.Flock.Zk.ligerito MerkleScheme.hm96Sha512 sch T cap p basisAtD ⟨tPad, r, z⟩) k
          (hiddenEnd S.m k) (hiddenRec S.m T p (roundsOf C) k) ∧
        ∃ lg, _root_.Flock.Zk.ligeritoConstraints (layoutOf S) (hiddenRec S.m T p (roundsOf C) k) p z = .ok lg ∧
          RowsAre lg v.1 := by
  intro v hhold hbit
  have hH := hiddenMatches_of S.m low high sch tPad hsch
  have h3 := hH.1.2.2.2.2.2.1
  refine ⟨Converse.hidden_runs_of hm96_hashes (by decide) S low high sch tPad hH cap p z r hr basisAtD T b k hans
    hshape hwidth hbasis hhold hbit, ?_⟩
  exact hidden_rows S b T hT p z (roundsOf C) k (by rw [hshape.2.1, msgAt, ite_eq_right (by omega)]; omega)
    (by omega)

end Constructions.FlockTyped.Deployed
