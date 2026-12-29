import Proofs.Flock.Argument.Witness.SetupStatement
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

/-- What the public file loads to, as each check reads it. -/
abbrev Loads : Prop := HmOut.loadPublic tM cirO pubO =
  .ok popO

theorem rules_tM : ProvedScope.firstFailure (ProvedScope.statementRules tM true 1 false) = none := by kernel_rfl'
theorem hidden_tM : tM.hiddenOutputs = true := by decide +kernel
theorem version_tM : ProvedScope.versionWhy tM = none := by kernel_rfl'
theorem tags_tM : KsScope.tagsWhy tM = none := by kernel_rfl'

theorem unit_circ : (cirO).unit = UN := by kernel_rfl'
theorem portReads_UN : ProvedScope.portReadsB UN = true := by kernel_rfl'
theorem v1Ports_circ : ProvedScope.v1Ports cirO = true := by kernel_rfl'

theorem scopeOkI_circ : ProvedScope.scopeOkI cirO = true := by
  unfold ProvedScope.scopeOkI
  rw [unit_circ, portReads_UN, v1Ports_circ]
  rfl

theorem circuitRules_circ : ProvedScope.circuitRules tM true 1 false cirO popO = .ok () := by
  have h1 : (popO).tables = none := by kernel_rfl'
  have h2 : (cirO).tmpl = none := by kernel_rfl'
  have h3 : ProvedScope.wiresFeed cirO = false := by kernel_rfl'
  unfold ProvedScope.circuitRules
  rw [h1, h2, h3, scopeOkI_circ, hidden_tM]
  rfl

theorem scope_files (h : Loads) :
    ProvedScope.checkOf (.ok cirO) tM true pubO 1 false false = .ok () := by
  unfold ProvedScope.checkOf
  rw [rules_tM]
  dsimp only
  rw [ProvedScope.publicOf, ite_eq_left hidden_tM, h]
  exact circuitRules_circ

theorem bound_files : ProvedScope.programBound (.ok cirO)
    (some (ProvedScope.programDigest programH)) = .ok () := by kernel_rfl'

/-! ## The roots differ -/

/-- The registered roots of the two rows, whose domains are their names. -/
def RG0 : String :=
  "34d9d713527674846e983858058497dd125a2425e72fc6b4ccb8b4663619d8ac20e1fdb1da0a6b3d2916c247f9d7b71f98c5dc26cd11c2743e647fb3f28dc947"
def RG1 : String :=
  "d6efec96a3e73c24f242395c73fedda0d3149fee4787f01e6d87721df8a1ff41f13ce0d6f4b29aa7e5687dbda1d5f7ae991618f81288ee04d5277aaee18e81dc"

theorem reg0 : hexOf (rootAt "x".toUTF8) = RG0 := by unfold rootAt; rw [tl_eq]; decide +kernel
theorem reg1 : hexOf (rootAt "out".toUTF8) = RG1 := by unfold rootAt; rw [tl_eq]; decide +kernel

theorem collidesBy_two (dom : ℕ → ByteArray) {f : ℕ → ByteArray} (h : f 0 ≠ f 1) :
    PortRoots.collidesBy 2 dom ((Array.range 2).map f) = false := by
  have e : (Array.range 2).map f = #[f 0, f 1] := by
    rw [← Array.toList_inj]; simp [List.range_succ]
  rw [e]
  unfold PortRoots.collidesBy
  simp [List.range_succ, h]

theorem ports_circ : (cirO).ports.size = 2 := by kernel_rfl'
theorem idOf0 : PortRoots.idOf cirO popO 0 = IB0 := by kernel_rfl'
theorem idOf1 : PortRoots.idOf cirO popO 1 = IB1 := by kernel_rfl'

theorem collides_circ : PortRoots.collidesWith Sha512.hash cirO popO (popO).n = false := by
  have h0 : PortRoots.rootWith Sha512.hash cirO popO (popO).n 0 = rootAt "x".toUTF8 := by kernel_rfl'
  have h1 : PortRoots.rootWith Sha512.hash cirO popO (popO).n 1 = rootAt "out".toUTF8 := by kernel_rfl'
  unfold PortRoots.collidesWith PortRoots.collidesIn
  rw [ports_circ]
  refine collidesBy_two _ fun h => ?_
  rw [h0, h1] at h
  exact absurd (reg0.symm.trans ((congrArg hexOf h).trans reg1)) (by decide +kernel)

theorem collidesPub_circ : PortRoots.collidesPubWith Sha512.hash cirO popO = false := by
  have h0 : PortRoots.pubRootWith Sha512.hash cirO popO 0 = rootAt IB0 := by
    unfold PortRoots.pubRootWith; rw [idOf0]; kernel_rfl'
  have h1 : PortRoots.pubRootWith Sha512.hash cirO popO 1 = rootAt IB1 := by
    unfold PortRoots.pubRootWith; rw [idOf1]; kernel_rfl'
  unfold PortRoots.collidesPubWith
  rw [ports_circ]
  refine collidesBy_two _ fun h => ?_
  rw [h0, h1] at h
  exact absurd (pub0.symm.trans (h.trans pub1)) (by decide +kernel)

theorem loaded_circ : PortRoots.loadedWhy Sha512.hash cirO popO = none := by
  have h1 : PortRoots.wordsOk cirO = true := by kernel_rfl'
  have h2 : PortRoots.idsSized cirO popO = true := by
    unfold PortRoots.idsSized
    rw [ports_circ]
    simp only [List.range_succ, List.range_zero, List.nil_append, List.cons_append, List.all_cons, List.all_nil, idOf0,
      idOf1]
    decide +kernel
  have h3 : PortRoots.dupId cirO popO = false := by
    unfold PortRoots.dupId
    rw [ports_circ]
    simp only [List.range_succ, List.range_zero, List.nil_append, List.cons_append, List.any_cons, List.any_nil, idOf0,
      idOf1]
    decide +kernel
  unfold PortRoots.loadedWhy
  rw [collides_circ, collidesPub_circ, h1, h2, h3]
  rfl

/-- `PortRoots.checkOf` where each of its checks is known. -/
theorem checkOf_of {c : Circuit} {tags : Tags} {file : ByteArray} {pub : Public} (h1 : PortRoots.rowsOk c = true)
    (h2 : Registered.dupName c = none) (h3 : HmOut.loadPublic tags c file = .ok pub)
    (h4 : PortRoots.loadedWhy Sha512.hash c pub = none) : PortRoots.checkOf (.ok c) tags file = .ok () := by
  unfold PortRoots.checkOf PortRoots.checkWith
  simp [h1, h2, h3, h4]

theorem ports_files (h : Loads) : PortRoots.checkOf (.ok cirO) tM pubO = .ok () :=
  checkOf_of (by unfold PortRoots.rowsOk; rw [v1Ports_circ]; rfl) (by kernel_rfl') h loaded_circ

theorem form_files (h : Loads) (sample : Option Lean.Json) :
    KsScope.checkOf (.ok cirO) tM pubO 1 sample = .ok () := by
  have h1 : KsScope.filesWhy tM 1 cirO popO
      pubO = none := by
    have hu : KsScope.unitWhy tM 1 cirO = none := by kernel_rfl'
    have ht : (popO).tables.isSome = false := by kernel_rfl'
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
