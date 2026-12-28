import Proofs.Flock.Argument.Prover.Session
import Proofs.Flock.Claims.ZK.FrameTape

/-!
# What the deployed prover samples, as the model's tape

`tapeOs`: the deployed server's samples for a session of one table, read as the masked tape `sessionFw` and the modelled
honest prover take: the level 0 its loop drew (`ZkServer.Level0`), each rep's frame bytes (`ZkServer.Frame.Draws`), each
rep's salts for levels from 1 (`ZkServer.Finish.hiSaltsOf`) and the mask slot's words. On it `sessionFw` commits the
loop's level 0 (`linkIn_tapeOs`), and each rep has its frame's pads (`padsFw_tapeOs`), its pads tree's salts
(`innerSalt_tapeOs`) and its own salts above (`salt_tapeOs`).

So every sample of the deployed prover is a tape of the model, and a statement at every tape is one about it. The converse
direction, that the model's uniform cell and uniform bytes give one law, is not here: the cell also has entries past the
statement's sizes, and that no message reads them is not stated.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock FlockComplete

/-- **The deployed server's samples as a tape**, at the pad layout `lay`: level 0 `l0`, rep `r`'s frame bytes `B r`, its
salts `hi r` for levels `1, 2, …`, and the mask words `mask`. No nonce is read, so each is `0`. -/
def tapeOs (lay : Zk.PadLayout) (l0 : ZkServer.Level0.Level0) (B : ℕ → ByteArray) (hi : ℕ → Array ByteArray)
    (mask : ℕ → F128) : TapeZk :=
  Claims.ZKServer.tapeOfSamples
    { salt := fun _ r l => if l = 0 then l0.salt else ZkServer.Finish.saltAt ((hi r).getD (l - 1) ByteArray.empty)
      nonce := fun _ _ _ _ => 0
      h := fun _ _ _ => 0
      mu := fun _ _ _ => 0
      padH := fun _ _ _ => 0
      padMu := fun _ _ _ => 0
      tauSalt := fun _ _ => ByteArray.empty
      innerSalt := fun _ _ _ => ByteArray.empty
      extra := fun _ => l0.toIn.extra
      lanePad := fun _ => l0.toIn.lanePad
      mask := fun _ => mask }
    (fun _ => lay) B (fun _ r => r)

variable {lay : Zk.PadLayout} {l0 : ZkServer.Level0.Level0} {B : ℕ → ByteArray} {hi : ℕ → Array ByteArray}
  {mask : ℕ → F128}

/-- **Level 0 is the loop's**: `sessionFw` commits the table `l0.toIn`, whose commitment the loop keeps. -/
theorem linkIn_tapeOs (st : Setup) (hw : l0.wideLeaf = st.wideLeaf) (hm : l0.m = st.m) :
    linkIn (tapeOs lay l0 B hi mask) st l0.g 0 = l0.toIn := by
  unfold linkIn ZkServer.Level0.Level0.toIn
  rw [← hw, ← hm]
  rfl

/-- **Each rep's pads are its frame's**, at a frame's `sampleBytes` bytes. -/
theorem padsFw_tapeOs (r : ℕ) (hB : (B r).size = ZkServer.Frame.sampleBytes lay) :
    padsFw (tapeOs lay l0 B hi mask) 0 r lay =
      ZkServer.Finish.padsOf (ZkServer.Frame.Draws.ofBytes lay (B r)) := by
  have hb : Claims.ZKServer.tauAt lay + Zk.TAU_SALT_BYTES ≤ (B r).size := by
    rw [hB]
    exact Claims.ZKServer.tau_le_sampleBytes lay
  unfold padsFw tapeOs
  rw [Claims.ZKServer.padsOf_tapeOfSamples _ (fun _ => lay) B (fun _ r => r) 0 r hb]
  unfold ZkServer.Finish.padsOf Claims.ZKServer.samplesPads
  have ht : ZkServer.Finish.fitBytes Zk.TAU_SALT_BYTES (ZkServer.Frame.Draws.ofBytes lay (B r)).tauSalt =
      (ZkServer.Frame.Draws.ofBytes lay (B r)).tauSalt :=
    Claims.ZKServer.fitBytes_of_size _ _ (Claims.ZKServer.tauSalt_size lay (B r) hb)
  rw [ht]

/-- **Each rep's pads tree's salts are its frame's.** -/
theorem innerSalt_tapeOs (r : ℕ) :
    (tapeOs lay l0 B hi mask).innerSalt 0 r =
      ZkServer.Finish.saltAt (ZkServer.Frame.Draws.ofBytes lay (B r)).salts := rfl

/-- **Each rep's salts above level 0 are the finish's.** -/
theorem salt_tapeOs (r l : ℕ) (hl : l ≠ 0) :
    (tapeOs lay l0 B hi mask).salt 0 r l = ZkServer.Finish.saltAt ((hi r).getD (l - 1) ByteArray.empty) :=
  ite_eq_right hl

end FlockArgument.Prover
