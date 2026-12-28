import Proofs.Flock.Argument.Masked.Table
import Proofs.Flock.Argument.Masked.Knowledge
import Proofs.Flock.Recursive.Witness
import evidence.Reference.Flock.Session

/-!
# The masked argument at Core's run: the statements to be proved

Each `def … : Prop` below is a statement the masked chain is to prove, in the form the
plain chain proves its own (`Statement/Premises.lean`, `Headline.lean`), at the masked profile of the executable:
`Masked.ops` (`experimental/evidence/Constructions/Flock/Zk.lean`), whose setup is `Masked.setup`, whose setting is
`Masked.setting = settingWith Masked.ops`, whose decision is `Masked.decision = decisionWith Masked.ops`, and whose
run at Core's rounds is `runAtWith Masked.ops` (`Run/Session.lean`). The coins (`Live s`), the replies (`live`) and
the verdict (`Accepted s`) are the plain chain's: the two profiles differ in `Ops` alone.

* `MaskedTableOfSetup` (item 1): what masked setup returns gives the deployed masked table
  (`SampleSetupZKH.table`, at the `--zk` inputs `Recursion.Witness.toExec` of the profile's files) over the statement
  the plain chain reads (`stmtOf t wf (regionsOf t)`), with its mask slot (`MaskSlot`) and Flock ZK's parameters
  (`TabZK.M1`, so `Tz.bound ≤ 2^-203` by `TabZK.bound_le_m1`).
* `DecisionIsZkVerify` (item 2, pure): the masked decision on a run's messages accepts only where `Zk.verify` accepts
  the record written from them, with the proof files their frames decode to, at masked setup's statement.
* `PlanAgreesZ`: every path of one masked repetition draws a prefix of the setting's plan, or leaves it after a refused
  opening (`Shape.skip`), at the record's wire. `Masked/TableCoins.lean` proves it at every setting `Masked.setting` builds
  (`planAgreesZ`), from the decidable `PlanAgreesZ'`, which holds wherever `Zk.schedule` accepts.
* Item 3, at the run, that Core's masked runs are plays of the masked table game as far as its level-0 openings, is
  proved in `Masked/Simulate.lean` (`simulatesZk`), the masked analogue of `Premises.simulates`.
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
open FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.Composed Verity.Game
open _root_.Flock (SessionSpec Stmt V Setup)
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

/-- The `--zk` inputs of a setting's profile, as the deployed chain reads them. -/
abbrev zkIn (s : Setting) : Exec.Inputs := Recursion.Witness.toExec s.profile.files

/-- **Item 1: masked setup gives the masked table.** Where `Masked.setup` accepts a profile of the plain tag class and
one table, its session is its statement's, its statement `t` passes `Zk.shapeOk`, and the deployed masked table of
`t`'s `--zk` sample setup (`SampleSetupZKH`, at the `--zk` inputs of the profile's files and the rebuilt sample) is over
the statement the plain chain reads, with a mask slot (`MaskSlot`) and at Flock ZK's parameters (`TabZK.M1`).
`MaskRankOk` is not here: it is a property of the coins, which the honest prover refuses where it fails (`Admits`),
and soundness does not read it. -/
def MaskedTableOfSetup : Prop :=
  ∀ {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt},
    PlainTags p.files.tags → p.files.count ≤ 1 → Verity.Flock.Masked.setup p sample = .ok (spec, t) →
    spec = t.spec ∧ _root_.Flock.Zk.shapeOk t = .ok () ∧
      ∃ y : SampleSetupZKH (Recursion.Witness.toExec p.files) spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm sample),
        y.x.st = t ∧ MaskSlot t ∧ y.table.M1 ∧ ∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)

/-- **Item 2, pure: the masked decision is `verify --zk`.** At a setting `Masked.setting` builds, every run's messages
the masked decision accepts are whole bytes, the record written from them with the proof files their two frames decode
to (`proofsOf`) is a text, and `Zk.verify` accepts that text and those files at masked setup's statement. -/
def DecisionIsZkVerify : Prop :=
  ∀ {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    Verity.Flock.Masked.setting p sample bound = .ok s →
    ∀ ms : List Message, (Verity.Flock.Masked.decision s ms).isOk = true →
      ∃ t m text, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧ bytes ms = some m ∧
        record s m.toArray (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty)
          (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) = .ok text ∧
        _root_.Flock.Zk.verify s.spec #[Setup.ofCircuit t] text (proofsOf s (m.toArray.getD (s.schedule.place 2 0) .empty)
          (m.toArray.getD (s.schedule.place 2 0 + 1) .empty)) = .ok ()

/-- **The masked plan agrees with the masked game**: every repetition of the masked table at every pair of link
points draws a prefix of the setting's plan, or leaves it after a refused opening, each coin read from its bits by the
record's wire (`recordWire`). Proved at every setting `Masked.setting` builds (`Masked.planAgreesZ`,
`Masked/TableCoins.lean`). -/
def PlanAgreesZ (s : Setting) (Tz : TabZK 𝔽 s.spec.mPts) : Prop :=
  ∀ (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2),
    Nonempty (Shape (Coding.Std (recordWire s.spec.mPts).coins) s.schedule.plan (repZCAt execArith hs512 Tz pts r))

/-- **Soundness of the masked executable verifier at Core's run.** For a setting `Masked.setting` builds, at the
plain tag class, one table and a printable sample: masked setup's statement `t`, its deployed masked table (item 1),
and a strategy of the masked table for each prover and first message such that,
for every table and ports the executable accepts of `t`, if no witness satisfies `tb.statement l`, Core's masked run
is accepted with probability at most `Masked.knowledgeError execArith hs512 y.table K σ` at every `K ≥ 1`. The masked
plan agrees with the masked game at every such setting (`Masked.planAgreesZ`), so nothing is assumed of it. -/
def SoundOfMaskedSetting : Prop :=
  ∀ {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    Verity.Flock.Masked.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    Claims.Json.Good s.sample →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : SampleSetupZKH (zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample), y.x.st = t ∧
        MaskSlot t ∧ y.table.M1 ∧
        ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 y.table),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ (prover : Rounds.Reply Ask) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ K : ℕ, 1 ≤ K →
                Claims.Pr (fun ω : Live s => Accepted s (runAtWith Verity.Flock.Masked.ops s first prover ω)) ≤
                  knowledgeError execArith hs512 y.table K (strategy prover first)

open Classical in
/-- **Knowledge soundness of the masked executable verifier at Core's run**, as Core's `Security.KnowledgeSound` with
the verifier's first message as the statement, in the plain headline's form, with the masked table's knowledge error
at the strategy that follows the prover. -/
def KnowledgeSoundOfMaskedSetting : Prop :=
  ∀ {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting},
    Verity.Flock.Masked.setting p sample bound = .ok s → PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 →
    Claims.Json.Good s.sample →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : SampleSetupZKH (zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample), y.x.st = t ∧
        MaskSlot t ∧ y.table.M1 ∧
        ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
          ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 y.table),
          ∀ reruns : ℕ, 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => runAtWith Verity.Flock.Masked.ops s first (Pv first) (c first))
              (fun _ run => Accepted s run)
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
              (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
                Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
                    ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                      @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                  knowledgeError execArith hs512 y.table reruns (strategy (Pv first) first))

end FlockArgument.Masked.Plan
