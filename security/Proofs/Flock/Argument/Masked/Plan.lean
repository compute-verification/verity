import Proofs.Flock.Veil
import Proofs.Flock.Soundness.Discharge.ZkLink.M1
import Proofs.Flock.Soundness.Discharge.ZkExec.LiveStatements

/-!
# The masked argument at Core's run: the statements to be proved

Not imported by any umbrella. Each `def … : Prop` below is a statement the masked chain is to prove, in the form the
plain chain proves its own (`Statement/Premises.lean`, `Headline.lean`). The masked executable's session is not on this
branch yet, so its operations are the fields of `MaskedOps`; each statement is to be proved at the masked executable's record of the
executable's masked definitions (`setupWith`, `settingWith`, `protocolWith` at the masked operations), once they land.

* `MaskedTableOfSetup` (item 1): what masked setup returns gives the masked table of the deployed tree,
  `SampleSetupZK.table`, over the statement the plain chain reads (`stmtOf t wf (regionsOf t)`), with its mask slot
  (`MaskSlot`) and Flock ZK's parameters (`TabZK.M1`, so `Tz.bound ≤ 2^-203` by `TabZK.bound_le_m1`).
* `DecisionIsZkVerify` (item 2, pure): the masked decision on a run's messages accepts only where the deployed
  `--zk` event `AcceptsZK` holds of the record it writes; the deployed `runsZC_live` and `zk_rep_accepts` then read it
  as the masked table game's verdict on the decoded runs.
* `SimulatesZk` (item 2, at the run): Core's masked runs are plays of the masked table game `maskedTable execArith hs512
  Tz`, as far as its level-0 openings; the masked analogue of `Premises.simulates`.
* `SoundOfMaskedSetting`, `KnowledgeSoundOfMaskedSetting`: the headlines, the analogues of `sound_of_setting` and
  `knowledge_sound_of_setting`.

**The errors.** At a strategy `σ` of the masked table and `K ≥ 1` reruns,
`Masked.knowledgeError execArith hs512 Tz K σ = ε_c⁻ᶻ(σ) + K·adv₀ᶻ(σ) + 2^{logLen₀}/(e·K)`, where
`ε_c⁻ᶻ(σ) = epsSZ … σ = Tz.bound + Σ_{r<2} Σ_{ℓ=1}^{levels} √(2^{logLen_ℓ}·q_ℓ·advRSZ(r,ℓ)) + Σ_{r<2} √(N²·advPadsSZ(r))
+ Σ_{r<2} √(advTauSZ(r)) + Pr[SelfClashZ]`, and `Tz.bound = padLinkError + (padRepError + εInner)² ≤ 2^-203` (`εInner`
the inner argument's `(N + 3)/|F| + (1 − δ)^q`). Soundness is stated with the same error at every `K ≥ 1`: a statement
no witness satisfies leaves the extractor nothing to return, so the knowledge bound bounds acceptance itself.
-/

set_option autoImplicit false

namespace FlockArgument.Masked.Plan

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec
open FlockSoundness.Discharge.Composed Verity.Game
open _root_.Flock (SessionSpec Stmt V)
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

/-- **The masked executable's operations**, as the plain chain reads the plain ones: setup on a profile and a sample,
the setting built from them, Core's run of the setting's protocol at a prover and the live coins, the decision on a
run's messages, the record it writes, the model's inputs of the profile's files (`Recursion.Witness.toExec`), and the agreement of the masked game's coins with the setting's plan (decidable,
as `PlanAgrees`: `Flock.ZkServer.Session.repCoins` against `s.schedule.plan`). At the plain operations these are
`Plain.setup`, `setting`, `runAt`, `decision`; the masked ones are the executable's `…With` at its masked operations. -/
structure MaskedOps where
  setup : Verity.Flock.Plain.Profile → Lean.Json → V (SessionSpec × Stmt)
  setting : Verity.Flock.Plain.Profile → Lean.Json → ℕ → V Setting
  run : (s : Setting) → Message → Rounds.Reply Ask → Live s → Except String History
  decision : Setting → List Message → V Unit
  record : Setting → List Message → FlockSoundness.Discharge.Exec.Transcript
  inputs : Setting → FlockSoundness.Discharge.Exec.Inputs
  planAgrees : Setting → Prop

variable (M : MaskedOps)

/-- **Item 1: masked setup gives the masked table.** Where masked setup accepts a profile of the plain tag class and
one table, its statement `t` is well formed, has a mask slot that Δ and the regions avoid (`MaskSlot`: `MaskSetup` from
`maskSetup_of_setupH`, `avoidsMask` from `Zk.shapeOk` by `FailClosed.avoidsMask_of_shapeOk`), and the deployed masked
table of it (`SampleSetupZK.table`, the pads code `verify --zk` reads) is over the statement the plain chain reads and
at Flock ZK's parameters. `MaskRankOk` is not here: it is a property of the coins, which the honest prover refuses
where it fails (`Admits`), and soundness does not read it. -/
def MaskedTableOfSetup : Prop :=
  ∀ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt},
    PlainTags p.files.tags → p.files.count ≤ 1 → M.setup p sample = .ok (spec, t) →
    ∃ (hwf : StmtWF t) (Tz : TabZK 𝔽 spec.mPts), Tz.S = stmtOf t hwf (regionsOf t) ∧ MaskSlot t ∧ Tz.M1 ∧
      Tz.bound ≤ ENNReal.ofReal ((2 : ℝ) ^ (-(203 : ℝ)))

/-- **Item 2, pure: the masked decision is `verify --zk`.** At a setting the masked executable builds, every run's
messages the masked decision accepts give a record the deployed event `AcceptsZK` holds of, at the profile's files. -/
def DecisionIsZkVerify : Prop :=
  ∀ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    M.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    ∀ ms : List Message, M.decision s ms = .ok () → AcceptsZK (M.inputs s) (M.record s ms)

/-- **Item 2, at the run: Core's masked runs are plays of the masked table game**, as far as its level-0 openings
(`Simulates`, the plain chain's), at every first message, for the masked table of item 1. -/
def SimulatesZk : Prop :=
  ∀ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    M.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    Claims.Json.Good s.sample → M.planAgrees s →
    ∃ t, M.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ (hwf : StmtWF t) (Tz : TabZK 𝔽 s.spec.mPts), Tz.S = stmtOf t hwf (regionsOf t) ∧ MaskSlot t ∧ Tz.M1 ∧
        ∀ first : Message, Nonempty (Simulates (M.run s first) (Accepted s) (maskedTable execArith hs512 Tz)
          (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
          (fun σ outs => op₀Z hs512.H hs512.E hs512.Lf Tz (σ.1 0) (outs.getD 0 dfltOutZC)))

/-- **Soundness of the masked executable verifier at Core's run.** For a setting the masked executable builds, at the
plain tag class, one table and a printable sample: setup's statement `t`, its masked table `Tz` (item 1), and for every
table and ports the executable accepts of `t`, every prover and first message with no witness of `tb.statement l`,
Core's run is accepted with probability at most `Masked.knowledgeError execArith hs512 Tz K σ` at every `K ≥ 1`, at the
masked table's strategy `σ` the prover gives. -/
def SoundOfMaskedSetting : Prop :=
  ∀ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    M.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    Claims.Json.Good s.sample →
    ∃ t, M.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ (hwf : StmtWF t) (Tz : TabZK 𝔽 s.spec.mPts), Tz.S = stmtOf t hwf (regionsOf t) ∧ MaskSlot t ∧ Tz.M1 ∧
        ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 Tz),
        ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
          ∀ (prover : Rounds.Reply Ask) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            ∀ K : ℕ, 1 ≤ K →
              Claims.Pr (fun ω : Live s => Accepted s (M.run s first prover ω)) ≤
                Masked.knowledgeError execArith hs512 Tz K (strategy prover first)

open Classical in
/-- **Knowledge soundness of the masked executable verifier at Core's run**, as Core's `Security.KnowledgeSound` with
the verifier's first message as the statement, in the plain headline's form, with the masked table's knowledge error
at the strategy that follows the prover. It takes `M.planAgrees`, the masked `PlanAgrees`. -/
def KnowledgeSoundOfMaskedSetting : Prop :=
  ∀ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    M.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    Claims.Json.Good s.sample →
    ∃ t, M.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ (hwf : StmtWF t) (Tz : TabZK 𝔽 s.spec.mPts), Tz.S = stmtOf t hwf (regionsOf t) ∧ MaskSlot t ∧ Tz.M1 ∧
        ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
          M.planAgrees s →
          ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 Tz),
          ∀ reruns : ℕ, 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => M.run s first (Pv first) (c first))
              (fun _ run => Accepted s run)
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
              (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
                Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
                    ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                      @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                  Masked.knowledgeError execArith hs512 Tz reruns (strategy (Pv first) first))

end FlockArgument.Masked.Plan
