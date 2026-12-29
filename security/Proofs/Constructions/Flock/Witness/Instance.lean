module

public import Proofs.Constructions.Flock.Witness.InstanceSetup
public import Proofs.Constructions.Flock.Witness.Complete
public import Proofs.Properties.Flock.Nets

/-!
# Masked completeness at one concrete profile, sample and witness

`profileC` is one unit, `copy16`, with a committed input row and a committed output row, on the verifier's own two nets,
and `sampleH` the subset sample of its one unit. `Masked.setup` accepts them (`setup_profileC`) and returns `tC`, a
statement of `2^25` variables, which `witH` satisfies (`traced_tC`). `masked_complete_instance` is `masked_complete_at`
there, with no hypothesis.
-/

@[expose] public section

set_option autoImplicit false
set_option maxHeartbeats 0 -- the closed checks below are left to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock
open Verity.Flock.Argument (Setting)
open FlockDeploy (sha512)
open FlockArgument.Masked FlockArgument.Witness
open Properties.Flock.Nets (sparseOf FixedNetsBuild fixedNetsBuild)
open Rounds (Message)
open Lean (Json)

/-- **The files are served**, at the fitted setting of any sample. -/
theorem served_prof (F : FilesAt argsO.1) {s : Setting}
    (hp : s.profile = prof lsO lhO HO KO) (hs : s.sample = sampleH) : ServedZk s := by
  have hl := (loads_both lsO lhO HO KO AO BO AO' BO' s1O s3O s4O (loads_files F)).2
  have hc : ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables = .ok cirO := by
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

/-! ## At the verifier's nets -/

/-- **The profile**: the committed-output files at the verifier's two nets. -/
def profileC : Verity.Flock.Plain.Profile := prof (HmNets.shaLaid ()) (HmNets.hmLaid ()) digestC classC

/-- The profile at the opaque data is the profile. -/
theorem prof_eq : prof lsO lhO HO KO = profileC := by
  unfold lsO lhO HO KO; rw [argsO.2]; rfl

/-- **The statement** masked setup returns. -/
noncomputable def tC : Stmt :=
  stH (HmNets.shaLaid ()) (HmNets.hmLaid ()) digestC classC (sparseOf (HmNets.shaLaid ()).ra)
    (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra) (sparseOf (HmNets.hmLaid ()).rb) s1H
    (s3H classC) (s4H digestC classC) (s5H digestC classC) s6H helloH

/-- The statement at the opaque data is the statement. -/
theorem tC_eq : stO = tC := by
  have h : ∀ a : Args, a = argsC →
      stH a.ls a.lh a.H a.K a.A a.B a.A' a.B' a.s1 a.s3 a.s4 a.s5 a.s6 a.hello = tC := by
    rintro _ rfl
    rfl
  exact h _ argsO.2

/-- **The witness**: `wH` in each of `tC`'s `2^3` blocks. -/
def wC : Claims.Flock.Wit := witH 25

theorem filesC : FilesAt argsO.1 := filesO fixedNetsBuild

/-- **Masked setup accepts the profile and the sample** and returns `tC`. -/
theorem setup_profileC : Verity.Flock.Masked.setup profileC sampleH = .ok (tC.spec, tC) := by
  rw [← prof_eq, ← tC_eq]; exact setup_prof filesC

theorem frame_profileC : Verity.Flock.Masked.frameBytes profileC tC.spec tC < 2 ^ 32 := by
  rw [← prof_eq, ← tC_eq]; exact frame_prof

theorem tags_profileC : FlockTags profileC.files.tags := ⟨rfl, rfl, rfl, rfl, by decide +kernel, rfl⟩

/-- **The served conditions hold** at the setting `Masked.fitted` builds. -/
theorem served_fitted {s : Setting} (h : Verity.Flock.Masked.fitted profileC sampleH = .ok s) : ServedZk s := by
  obtain ⟨hp, hs, -⟩ := masked_setup_of_fitted h
  exact served_prof filesC (hp.trans prof_eq.symm) hs

/-- **The relation holds** at `tC` and `wC`. -/
theorem traced_tC : Traced tC wC := by
  obtain ⟨hst, -, -⟩ := FlockArgument.Masked.masked_setupHidden tags_profileC (by decide +kernel) setup_profileC
  rw [← tC_eq] at hst ⊢
  have h := traced_of_shape rfl hst (by rw [c_stH]; exact pinned_circ) shape_stH ports_stH fixedNetsBuild
  rw [m_stH] at h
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
            (Rounds.Execution.Strategy.last (honestArgsZk sha512 s tC wC ρ)) ω).1 () = some [true]) :=
  masked_complete_at tags_profileC (by decide +kernel) setup_profileC frame_profileC (fun _ => served_fitted) traced_tC

end FlockArgument.Witness.Copy16
