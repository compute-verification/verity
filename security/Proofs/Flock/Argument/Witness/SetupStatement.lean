import Proofs.Flock.Argument.Witness.SetupDelta
import Proofs.Flock.Argument.Witness.SetupPublic
import Proofs.Flock.Argument.Witness.SetupFiles
import evidence.Constructions.Flock.Zk

/-!
# The statement of the committed-output files

`stH` is the statement `Stmt.setupHiddenBy` returns on the files' circuit `circ` and public file `pubH` at the sample
`sampleH`, with Δ kept as `HmOut.delta`'s two arrays, and `delta_stH` reads Δ as the copies `copiesH`.
-/

set_option autoImplicit false
set_option maxHeartbeats 0 -- the walks below step through the setup and leave closed checks to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open Lean (Json)

/-- The verifier's program: a descriptor of one primitive Definition, `copy16`. -/
def programH : ByteArray :=
  "{\"callees\":[],\"definitions\":{\"copy16\":{\"form\":\"primitive\"}},\"root\":\"copy16\",\"schema\":\"verity-ir/descriptor/v2\"}".toUTF8

fwd_def stH setup_stH (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
    (hello : ByteArray → Nat → String)
    (hin : HmIn.loadPublic tM (circ ls lh H K A B A' B' s1) {} (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4))
    (hdr : HmIn.drawn (circ ls lh H K A B A' B' s1) {} (pop ls lh H K A B A' B' s1 s3 s4) (_root_.Flock.norm sampleH) =
      .ok (pubD ls lh H K A B A' B' s1 s3 s4 s5))
    (hcp : HmOut.checkPublic (circ ls lh H K A B A' B' s1) (pubD ls lh H K A B A' B' s1 s3 s4 s5) = .ok ())
    (hid : canonUtf8 tM.identity = .ok s6) (hhello : ∀ σ m, helloOf tM σ m coinsH = .ok (hello σ m)) :
    Stmt.setupHiddenBy TemplateQuery.Desc.parse Program.decode (.ok (circ ls lh H K A B A' B' s1)) tM
      (pubH (hexOf H) (hexOf K)) coinsH (some (_root_.Flock.norm sampleH)) none (some programH) none by
  [inputs_circ, partition_circ, hin, hdr, hcp, delta_in, bne_self, hid,
    hhello, unit_eq]
  block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
    HmRow.parse, HmRow.classOf, HmIn.loadPublic, HmIn.drawn, HmOut.checkPublic, HmIn.delta, dA, dB]
  shallow [metaS]

/-- The statement at `argsO`. -/
scoped notation "stO" => stH lsO lhO HO KO AO BO AO' BO' s1O s3O s4O s5O s6O helloO

theorem c_stH : (stO).c = cirO := by kernel_rfl'
theorem pub_stH : (stO).pub = pubDO := by
  kernel_rfl'
theorem pin_stH : (stO).pin = PINH := by kernel_rfl'
theorem m_stH : (stO).m = 25 := by kernel_rfl'

theorem delta_stH : (stO).da.toList = Rows.deltaOf copiesH ∧
    (stO).db.toList = Rows.deltaOf copiesH := by
  have ha : (stO).da =
      dA cirO (stO).pin := rfl
  have hb : (stO).db =
      dB cirO (stO).pin := rfl
  rw [ha, hb, pin_stH]
  exact delta_circ

/-- **The statement has the shape masking needs**: `m = 25`, a mask slot of `2^14` bits, and Δ and the regions apart
from it. -/
theorem shapeOk_stH : Zk.shapeOk (stO) = .ok () := by
  obtain ⟨ha, hb⟩ := delta_stH
  unfold Zk.shapeOk Zk.maskFree
  simp only [← Array.all_toList, ha, hb]
  kernel_rfl'

end FlockArgument.Witness.Copy16
