import Proofs.Flock.Argument.Witness.SetupAccepts
import Flock.KsScope
import Flock.PortRoots

/-!
# The committed-output files are in the form the masked verifier serves

The refusals `verify` makes of the files after its setup, each at the parsed circuit `circ` and the public file `pubH`:
the statement's form (`scope_files`), the program's binding (`bound_files`), the published domains and roots
(`ports_files`) and the unit's form (`form_files`). Each is a check on the files, evaluated by the kernel.
-/

set_option autoImplicit false
set_option maxHeartbeats 0 -- each check is left whole to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC

variable (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 : String)

/-- What the public file loads to, as each check reads it. -/
abbrev Loads : Prop := HmOut.loadPublic tM (circ ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
  .ok (pop ls lh H K A B A' B' s1 s3 s4)

theorem rules_tM : ProvedScope.firstFailure (ProvedScope.statementRules tM true 1 false) = none := by kernel_rfl'
theorem hidden_tM : tM.hiddenOutputs = true := by decide +kernel
theorem version_tM : ProvedScope.versionWhy tM = none := by kernel_rfl'
theorem tags_tM : KsScope.tagsWhy tM = none := by kernel_rfl'

theorem circuitRules_circ : ProvedScope.circuitRules tM true 1 false (circ ls lh H K A B A' B' s1)
    (pop ls lh H K A B A' B' s1 s3 s4) = .ok () := by kernel_rfl'

variable {ls lh H K A B A' B' s1 s3 s4}

theorem scope_files (h : Loads ls lh H K A B A' B' s1 s3 s4) :
    ProvedScope.checkOf (.ok (circ ls lh H K A B A' B' s1)) tM true (pubH (hexOf H) (hexOf K)) 1 false false = .ok () := by
  unfold ProvedScope.checkOf
  rw [rules_tM]
  dsimp only
  rw [ProvedScope.publicOf, ite_eq_left hidden_tM, h]
  exact circuitRules_circ ls lh H K A B A' B' s1 s3 s4

theorem bound_files : ProvedScope.programBound (.ok (circ ls lh H K A B A' B' s1))
    (some (ProvedScope.programDigest programH)) = .ok () := by kernel_rfl'

theorem loaded_circ : PortRoots.loadedWhy Sha512.hash (circ ls lh H K A B A' B' s1) (pop ls lh H K A B A' B' s1 s3 s4) =
    none := by
  unfold PortRoots.loadedWhy PortRoots.collidesWith PortRoots.collidesPubWith PortRoots.rootWith PortRoots.pubRootWith
    PortRoots.leafOf
  rw [tl_eq]
  kernel_rfl'

theorem ports_files (h : Loads ls lh H K A B A' B' s1 s3 s4) :
    PortRoots.checkOf (.ok (circ ls lh H K A B A' B' s1)) tM (pubH (hexOf H) (hexOf K)) = .ok () := by
  have h1 : (!PortRoots.rowsOk (circ ls lh H K A B A' B' s1)) = false := by kernel_rfl'
  have h2 : (Registered.dupName (circ ls lh H K A B A' B' s1)).isSome = false := by kernel_rfl'
  unfold PortRoots.checkOf PortRoots.checkWith
  dsimp only
  rw [h1, h2, h]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [loaded_circ]

theorem form_files (h : Loads ls lh H K A B A' B' s1 s3 s4) (sample : Option Lean.Json) :
    KsScope.checkOf (.ok (circ ls lh H K A B A' B' s1)) tM (pubH (hexOf H) (hexOf K)) 1 sample = .ok () := by
  have h1 : KsScope.filesWhy tM 1 (circ ls lh H K A B A' B' s1) (pop ls lh H K A B A' B' s1 s3 s4)
      (pubH (hexOf H) (hexOf K)) = none := by
    have hu : KsScope.unitWhy tM 1 (circ ls lh H K A B A' B' s1) = none := by kernel_rfl'
    have ht : (pop ls lh H K A B A' B' s1 s3 s4).tables.isSome = false := by kernel_rfl'
    unfold KsScope.filesWhy
    rw [hu, ht]
    rfl
  unfold KsScope.checkOf
  rw [tags_tM]
  dsimp only
  rw [h]
  dsimp only
  rw [h1]
  rfl

end FlockArgument.Witness.Copy16
