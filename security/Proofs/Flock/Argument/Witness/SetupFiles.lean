import Proofs.Flock.Argument.Witness.FilesFacts
import Proofs.Pouw.MonitoringPeriod.Sort

/-!
# The circuit and the public file, as a hidden-output statement reads them
-/

set_option autoImplicit false
set_option maxHeartbeats 0 -- the walks below step through the setup and leave closed checks to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open Lean (Json)

theorem names_qsort : (#["x", "out"] : Array String).qsort (fun a b => decide (a < b)) = #["out", "x"] := by
  apply Array.toList_inj.1
  rw [Properties.Pouw.MonitoringPeriod.SecurityProofs.Sort.qsort_eq_of_perm (bs := #["out", "x"])
    (List.Perm.swap "out" "x" []), Properties.Pouw.MonitoringPeriod.SecurityProofs.Sort.qsort_of_sorted]
  exact List.pairwise_pair.2 (of_decide_eq_true (by decide +kernel : decide ("out" < "x") = true))

section files

variable (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
  (hello : ByteArray → Nat → String)

theorem names_circ : (((circ ls lh H K A B A' B' s1).ports.extract 0 1).map (·.name) ++
    (circ ls lh H K A B A' B' s1).outPorts.map (·.1)).qsort (fun a b => decide (a < b)) = #["out", "x"] := by
  have e : ((circ ls lh H K A B A' B' s1).ports.extract 0 1).map (·.name) ++
      (circ ls lh H K A B A' B' s1).outPorts.map (·.1) = #["x", "out"] := by kernel_rfl'
  rw [e]; exact names_qsort

theorem input_ports_circ : J.nat (circ ls lh H K A B A' B' s1).metaJ "input_ports" "circuit META" = .ok 1 := by
  kernel_rfl'

theorem checkRows_circ : HmOut.checkRows (circ ls lh H K A B A' B' s1) = .ok () := by
  unfold HmOut.checkRows
  rw [input_ports_circ]
  simp only [bind, Except.bind]
  rw [names_circ]
  kernel_rfl'


theorem inputs_circ : HmIn.parse (circ ls lh H K A B A' B' s1) = .ok {} := by kernel_rfl'

/-- What the partition check reports: the provisional unit cover, its units taken as stated. -/
def partF : HmRow.PartitionFinding :=
  { rule := "flock-circuit/unit-cover/v0",
    digest := "af7105354ea9713bf10e771859526a73b9b91e4ba73d8df356d857fad36432765a9a8326b28697d61e2f0a1b1c10c849ce55215ffb98ad5751dfe0808ff999ae",
    derived := false, note := "units taken as stated, not derived: the provisional unit cover names no query" }

theorem partition_circ : HmRow.checkPartition (circ ls lh H K A B A' B' s1) none = .ok partF := by kernel_rfl'

variable {ls lh H K A B A' B' s1 s3 s4 s5 s6 hello}

theorem commit_circ (F : Files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) :
    HmOut.parseCommit tM (bytesH ls lh) [] = .ok (circ ls lh H K A B A' B' s1) := by
  have h := parse_circ ls lh H K A B A' B' s1 F.hH F.hK F.hls F.hlh F.hps F.hph F.hc1 F.hc2 F.hck
  have hc := checkRows_circ ls lh H K A B A' B' s1
  have hi : tM.isTmpl = false := by decide +kernel
  have ht : tM.typed = false := rfl
  unfold HmOut.parseCommit HmOut.parse
  rw [hi, ht]
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.not_false]
  rw [h]
  show (HmOut.checkRows (circ ls lh H K A B A' B' s1) >>= fun _ => _) = _
  rw [hc]
  rfl

end files

theorem loadIn (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 : String)
    (h : HmRow.loadPublic tM (circ0 ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4)) :
    HmIn.loadPublic tM (circ ls lh H K A B A' B' s1) {} (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4) := by
  unfold HmIn.loadPublic
  refine Eq.trans (congrArg (· >>= _) h) ?_
  kernel_rfl'

theorem loadOut (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 : String)
    (h : HmRow.loadPublic tM (circ0 ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4)) :
    HmOut.loadPublic tM (circ ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4) := by
  unfold HmOut.loadPublic
  refine Eq.trans (congrArg (· >>= _) h) ?_
  kernel_rfl'

end FlockArgument.Witness.Copy16
