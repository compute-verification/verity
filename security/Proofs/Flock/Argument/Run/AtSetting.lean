import Proofs.Flock.Argument.Run.Simulate
import Proofs.Flock.Argument.Run.Record
import Proofs.Flock.Argument.Run.Decode
import Proofs.Flock.Argument.Run.Ops

/-!
# Flock at Core's run, at a setting in scope

`sound_at_setting` and `knowledge_sound_family_at_setting`: the two headlines at the deployed decoder and wire, for a
setting whose `Scope`, leaves and round retention are given. Both are probabilities over the live coins; neither assumes
anything of the hash.
-/

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
  {rest : List Accounting.Level} {ext : ℕ} (sc : Scope s t sch m k0 l₀ l₁ rest ext) (first : Message)

/-- The table game draws the setting's plan of coins wherever the two schedules agree (`PlanAgrees`, decidable). -/
theorem Scope.plan_eq (h : PlanAgrees sc.table.S.m sc.table.S.kLog (2 * sc.table.S.regions.length + 2))
    {rounds : Array _root_.Flock.RecVStar.SchedRound}
    (hr : _root_.Flock.RecVStar.repRounds sc.table.S.m sc.table.S.kLog (2 * sc.table.S.regions.length + 2) =
      some rounds)
    (hp : s.schedule.plan = ((rounds.map (·.1)).filter (· != 0)).toList) :
    repCoins sc.table.S.m sc.table.S.kLog sc.table.sch (2 * sc.table.S.regions.length + 2) = s.schedule.plan :=
  (h.plan sc.table.hsch hr).trans hp.symm

/-- `setting` accepts the setup on its own profile and sample, and its plan is the executable's rounds that draw a
coin. -/
theorem setting_plan {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    (h : setting p sample bound = .ok s) :
    ∃ t rounds, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      _root_.Flock.RecVStar.repRounds t.m t.c.kLog (2 + s.schedule.points * t.regions.size) = some rounds ∧
      s.schedule.plan = ((rounds.map (·.1)).filter (· != 0)).toList := by
  rw [setting_eq] at h
  obtain ⟨t, rounds, hs, -, -, hr, hp, hpts, -⟩ := settingWith_ok Verity.Flock.Plain.ops h
  exact ⟨t, rounds, hs, by rw [hpts]; exact hr, hp⟩

/-- The table game draws the plan of any setting `setting` builds, wherever the schedules agree. `PlanAgrees` fails for
a statement whose game draws a coin of no element. -/
theorem Scope.plan_of_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    (h : setting p sample bound = .ok s)
    (ha : PlanAgrees sc.table.S.m sc.table.S.kLog (2 * sc.table.S.regions.length + 2)) :
    repCoins sc.table.S.m sc.table.S.kLog sc.table.sch (2 * sc.table.S.regions.length + 2) = s.schedule.plan := by
  obtain ⟨t', rounds, hs, hr, hp⟩ := setting_plan h
  obtain rfl := (Prod.mk.inj (Except.ok.inj (sc.setup.symm.trans hs))).2
  refine sc.plan_eq ha (rounds := rounds) ?_ hp
  rw [← hr, sc.points]
  show _ = _root_.Flock.RecVStar.repRounds t.m t.c.kLog (2 + 2 * t.regions.size)
  congr 1
  simp [Scope.table, Scope.statement, stmtOf, regionsOf]
  omega

/-- For any prover and any first message, over the live coins, Core's run accepts a table statement no witness satisfies
with probability at most the soundness error at the table strategy the prover gives. -/
theorem sound_at_setting (hgood : Claims.Json.Good s.sample)
    (htab : s.spec.tables = #[s.profile.files.tags.table]) (hleaf : Hm96 t)
    (hretain : s.spec.retainRounds = true) (prover : Rounds.Reply Ask)
    (hno : ∀ z : Witness sc.table.S.m, ¬ sc.table.S.Satisfies z) :
    Claims.Pr (accepts s prover first) ≤
      sc.table.soundError H512 enc512 leaf512
        (sc.strategy s.spec.dg (recordWire s.spec.mPts) hleaf (tapesDecode sc hleaf hretain) prover first) :=
  session_sound s.spec.dg (recordWire s.spec.mPts) sc hleaf (tapesDecode sc hleaf hretain) prover first
    (recordReads hgood htab) hno

open Classical in
/-- Knowledge soundness at Core's run, one extractor for every first message: the first message is the statement, and
the bound holds at each one whatever the coins and seeds at the others. -/
theorem knowledge_sound_family_at_setting
    (hplan : repCoins sc.table.S.m sc.table.S.kLog sc.table.sch (2 * sc.table.S.regions.length + 2) = s.schedule.plan)
    (hgood : Claims.Json.Good s.sample) (htab : s.spec.tables = #[s.profile.files.tags.table]) (hleaf : Hm96 t)
    (hretain : s.spec.retainRounds = true) {W : Type} (R : W → Prop) (f : Witness sc.table.S.m → W)
    (hf : ∀ z, sc.table.S.Satisfies z → R (f z)) (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
      (Seed := Message → Fin reruns → Live s) (fun _ wit => R wit) id
      (fun P (c : Message → Live s) first => runAt s first (P first) (c first))
      (fun _ run => Accepted s run)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun P first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
        Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
            ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
              @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
          sc.table.knowledgeError H512 enc512 leaf512
            (tablePlay s.spec.dg (recordWire s.spec.mPts) sc sc.roundMsgs (P first) first hplan).strategy reruns) :=
  session_knowledge_sound_family sc R f hf
    (fun first => simulates s.spec.dg (recordWire s.spec.mPts) sc sc.roundMsgs first hplan (recordReads hgood htab) hleaf
      (tapesDecode sc hleaf hretain)) reruns hK

end FlockArgument
