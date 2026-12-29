import Proofs.Flock.Argument.Witness.FilesFacts
import Proofs.Flock.Argument.Witness.FilesServed
import Proofs.Flock.Argument.Witness.BlockRegions
import Proofs.Flock.Argument.Witness.Hypotheses
import Proofs.Properties.Flock.Nets

/-!
# Masked completeness at one concrete profile, sample and witness

`profileC` is one unit, `copy16`, with a committed input row and a committed output row, on the verifier's own two nets,
and `sampleH` the subset sample of its one unit. `Masked.setup` accepts them (`setup_profileC`) and returns `tC`, a
statement of `2^25` variables, which `witH` satisfies (`traced_tC`). `masked_complete_instance` is `masked_complete_at`
there, with no hypothesis.
-/

set_option autoImplicit false
set_option maxHeartbeats 0 -- the closed checks below are left to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock
open Verity.Flock.Argument (Setting Live playAtWith)
open FlockDeploy (sha512)
open FlockArgument.Masked FlockArgument.Witness
open Properties.Flock.Nets (sparseOf FixedNetsBuild fixedNetsBuild)
open Rounds (Message)
open Lean (Json)

/-- The profile of the files at the nets `ls` and `lh`, the circuit's digest `H` and its class `K`. -/
def prof (ls lh : HmNets.Laid) (H K : ByteArray) : Verity.Flock.Plain.Profile where
  files := { tags := tS, circuitFile := bytesH ls lh, publicFile := pubH (hexOf H) (hexOf K), count := 1, tables := [],
             partition := none, program := some programH }
  population := 1
  dimensions := (27, 25, 22, 6)

section generic

variable {ls lh : HmNets.Laid} {H K : ByteArray} {A B A' B' : Sparse} {s1 s3 s4 s5 s6 : String}
  {hello : ByteArray → Nat → String}

theorem tags_prof : Verity.Flock.Masked.tags (prof ls lh H K).files = tM := by
  show Zk.tags tS (Zk.maskLogOf (bytesH ls lh)) 1 = tM
  rw [maskLog_bytesH]
  rfl

theorem circuitOf_files (F : Files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) :
    ProvedScope.circuitOf tM (bytesH ls lh) [] = .ok (circ ls lh H K A B A' B' s1) := by
  rw [ProvedScope.circuitOf_hidden hidden_tM]
  exact commit_circ F

theorem loads_files (F : Files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) :
    HmRow.loadPublic tM (circ0 ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4) :=
  load_pop ls lh H K A B A' B' s1 s3 s4 F.hKe F.hu1 F.hu2 F.hd

theorem setup_files (F : Files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) :
    Refusals.setup TemplateQuery.Desc.parse Program.decode true false (.ok (circ ls lh H K A B A' B' s1)) tM
      (bytesH ls lh) (pubH (hexOf H) (hexOf K)) .empty coinsH [] 1 (some (_root_.Flock.norm sampleH)) none
      (some programH) none none none none none none #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ()) =
        .ok (tabH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) :=
  setup_refusals ls lh H K A B A' B' s1 s3 s4 s5 s6 hello
    (setup_tabH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello
      (setup_stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello
        (loadIn ls lh H K A B A' B' s1 s3 s4 (loads_files F)) (drawn_pop ls lh H K A B A' B' s1 s3 s4 s5 F.hdD) F.hid
        F.hhello))

theorem shape_files (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
    (hello : ByteArray → Nat → String) :
    ((Except.ok (tabH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) : V (SessionSpec × Array Stmt)) >>= fun r =>
      match r with
      | (spec, ⟨[t]⟩) => (do
          unless (spec.mPts, t.m, t.c.kLog, 2 + spec.points * t.regions.size) == ((27, 25, 22, 6) : Nat × Nat × Nat × Nat) do
            throw "different proof dimensions"
          return (spec, t) : V (SessionSpec × Stmt))
      | _ => throw "expected one table") =
      .ok ((stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).spec, stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) := by
  kernel_rfl'

/-- **Masked setup accepts the files** and returns `stH`. -/
theorem setup_prof (F : Files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) :
    Verity.Flock.Masked.setup (prof ls lh H K) sampleH =
      .ok ((stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).spec, stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) := by
  unfold Verity.Flock.Masked.setup Verity.Flock.Plain.setupWith
  dsimp only
  rw [tags_prof]
  have h := setup_files F
  rw [← circuitOf_files F] at h
  refine Eq.trans (congrArg (· >>= _) h) ?_
  exact shape_files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello

theorem frame_prof (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
    (hello : ByteArray → Nat → String) :
    Verity.Flock.Masked.frameBytes (prof ls lh H K) (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).spec
      (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) < 2 ^ 32 := by
  have h : Nat.blt (Verity.Flock.Masked.frameBytes (prof ls lh H K) (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).spec
      (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello)) (2 ^ 32) = true := by kernel_rfl'
  exact Nat.blt_eq.mp h

section shape

variable (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
  (hello : ByteArray → Nat → String)

/-- Each of the two rows, case by case. -/
theorem two_cases {P : ℕ → Prop} (h0 : P 0) (h1 : P 1) : ∀ p < 2, P p := fun p hp => by
  rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl
  exacts [h0, h1]

theorem shape_stH : ShapeH (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) := by
  have hc := c_stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello
  refine ⟨?_, pin_stH _ _ _ _ _ _ _ _ _ _ _ _ _ _ _, ?_, ?_, ?_, ⟨?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩,
    (delta_stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).1⟩ <;> rw [hc] <;> kernel_rfl'

theorem ports_stH : PortsH (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).c
    (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).pub := by
  rw [c_stH, pub_stH]
  refine ⟨?_, ?_, two_cases ?_ ?_, two_cases ?_ ?_, two_cases ?_ ?_, two_cases ?_ ?_, fun i hi => ?_, two_cases ?_ ?_,
    two_cases ?_ ?_, fun i hi => ?_, ?_, two_cases ?_ ?_, ⟨?_, ?_⟩, two_cases ?_ ?_, ?_, two_cases ?_ ?_⟩
  all_goals first
    | kernel_rfl'
    | (rcases (show i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 by omega) with rfl | rfl | rfl | rfl <;> kernel_rfl')
    | (rcases (show i = 0 ∨ i = 1 ∨ i = 2 by omega) with rfl | rfl | rfl <;> kernel_rfl')

end shape

/-- **The files are served**, at the fitted setting of any sample. -/
theorem served_prof (F : Files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) {s : Setting}
    (hp : s.profile = prof ls lh H K) (hs : s.sample = sampleH) : ServedZk s := by
  have hl := loadOut ls lh H K A B A' B' s1 s3 s4 (loads_files F)
  have hc : ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables = .ok (circ ls lh H K A B A' B' s1) := by
    rw [hp, tags_prof]; exact circuitOf_files F
  have ht : Verity.Flock.Masked.tags s.profile.files = tM := by rw [hp, tags_prof]
  refine ⟨⟨?_, ?_, ?_, ?_, ⟨?_, ?_, ?_⟩⟩, ?_, ?_⟩
  · rw [hc, ht, hp]; exact scope_files hl
  · rw [hp]; rfl
  · rw [hc, hp]; exact bound_files
  · rw [ht]; exact version_tM
  · rw [hp]; decide
  · rw [ht]; decide +kernel
  · rw [hs]; decide +kernel
  · rw [hc, ht, hp]; exact ports_files hl
  · rw [hc, ht, hp]; exact form_files hl _

end generic

/-! ## At the verifier's nets -/

abbrev Fs := Files (HmNets.shaLaid ()) (HmNets.hmLaid ()) digestC classC (sparseOf (HmNets.shaLaid ()).ra)
  (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra) (sparseOf (HmNets.hmLaid ()).rb) s1H
  (s3H classC) (s4H digestC classC) (s5H digestC classC) s6H helloH

/-- **The profile**: the committed-output files at the verifier's two nets. -/
def profileC : Verity.Flock.Plain.Profile := prof (HmNets.shaLaid ()) (HmNets.hmLaid ()) digestC classC

/-- **The statement** masked setup returns. -/
noncomputable def tC : Stmt :=
  stH (HmNets.shaLaid ()) (HmNets.hmLaid ()) digestC classC (sparseOf (HmNets.shaLaid ()).ra)
    (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra) (sparseOf (HmNets.hmLaid ()).rb) s1H
    (s3H classC) (s4H digestC classC) (s5H digestC classC) s6H helloH

/-- **The witness**: `wH` in each of `tC`'s `2^3` blocks. -/
def wC : Claims.Flock.Wit := witH 25

theorem filesC : Fs := files_of fixedNetsBuild

/-- **Masked setup accepts the profile and the sample** and returns `tC`. -/
theorem setup_profileC : Verity.Flock.Masked.setup profileC sampleH = .ok (tC.spec, tC) := setup_prof filesC

theorem frame_profileC : Verity.Flock.Masked.frameBytes profileC tC.spec tC < 2 ^ 32 := frame_prof _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

theorem tags_profileC : PlainTags profileC.files.tags := ⟨rfl, rfl, rfl, rfl, by decide +kernel, rfl⟩

/-- **The served conditions hold** at the setting `Masked.fitted` builds. -/
theorem served_fitted {s : Setting} (h : Verity.Flock.Masked.fitted profileC sampleH = .ok s) : ServedZk s := by
  obtain ⟨hp, hs, -⟩ := masked_setup_of_fitted h
  exact served_prof filesC hp hs

/-- **The relation holds** at `tC` and `wC`. -/
theorem traced_tC : Traced tC wC := by
  obtain ⟨hst, -, -⟩ := FlockArgument.Masked.masked_setupHidden tags_profileC rfl setup_profileC
  have hm : tC.m = 25 := m_stH _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
  have h := traced_of_shape rfl hst (by rw [c_stH]; exact pinned_circ _ _ _ _ _ _ _ _ _) (shape_stH _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (ports_stH _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) fixedNetsBuild
  rw [hm] at h
  exact h

/-- **Masked completeness at one concrete profile, sample and witness.** On the committed-output files `profileC` and the
sample `sampleH`, `Masked.fitted` builds a setting `s` whose session is the statement `tC`'s, and on every first message
and tape the honest masked prover on the witness `wC` is accepted at Core's run with probability at least
`1 - δZk tC` over the live coins. No hypothesis: the setup's accept, the frame bound, the served conditions and the
relation are each proved here, and the verifier's two nets are `Properties.Flock.Nets.fixedNetsBuild`'s. -/
theorem masked_complete_instance :
    ∃ s, Verity.Flock.Masked.fitted profileC sampleH = .ok s ∧ s.spec = tC.spec ∧
      ∀ first : Message, first.length = 8 * 320 - 1 → ∀ ρ : ByteArray × FlockComplete.TapeZk,
        1 - δZk tC ≤ Claims.Pr (fun ω : Live s =>
          (playAtWith Verity.Flock.Masked.ops s first
            (Rounds.Execution.Strategy.last (honestArgsZk sha512 s tC wC ρ)) ω).1 () = some [true]) := by
  masked_complete_at tags_profileC (by decide +kernel) setup_profileC frame_profileC (fun _ => served_fitted) traced_tC

end FlockArgument.Witness.Copy16
