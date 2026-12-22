import Proofs.Flock.Chain.RefineSimulate
import Proofs.Flock.Chain.RefineRecord
import Proofs.Flock.Chain.RefineDecode

/-!
# Flock at Core's run, its three premises discharged

`session_sound` and `knowledge_sound_run` at the record's own wire and digest and the deployed round decoder,
with `RecordReads` (`recordReads`), `TapesDecode` (`tapesDecode`) and `Simulates` (`simulates`) proved. What is
left of a setting beside its `Scope` is stated in each theorem: the plan's coins are the game's (`Scope.plan_eq`
gives it from the decidable `PlanAgrees`), the sample is a printable value, the spec's one table is the
profile's, the leaves are `hm96-sha512/v1`, and the spec retains every round's bytes.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

local instance : Inhabited Dig := ⟨H512 []⟩

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
  {rest : List Accounting.Level} {ext : ℕ} (sc : Scope s t sch m k0 l₀ l₁ rest ext) (first : Message)

/-- **The plan's coins are the game's** where the schedules agree (`PlanAgrees`, decidable) and the setting's plan
is the executable's drawing rounds for the table's size, as `setting` builds it. -/
theorem Scope.plan_eq (h : PlanAgrees sc.table.S.m sc.table.S.kLog (2 * sc.table.S.regions.length + 2))
    {rounds : Array _root_.Flock.RecVStar.SchedRound}
    (hr : _root_.Flock.RecVStar.repRounds sc.table.S.m sc.table.S.kLog (2 * sc.table.S.regions.length + 2) =
      some rounds)
    (hp : s.schedule.plan = ((rounds.map (·.1)).filter (· != 0)).toList) :
    repCoins sc.table.S.m sc.table.S.kLog sc.table.sch (2 * sc.table.S.regions.length + 2) = s.schedule.plan :=
  (h.plan sc.table.hsch hr).trans hp.symm

/-- **The plan a setting takes**: `Session.setting` accepts `Plain.setup` on its profile and sample, and its plan is
the executable's rounds for the statement that returned, those that draw no coin dropped. -/
theorem setting_plan {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    (h : setting p sample bound = .ok s) :
    ∃ t rounds, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      _root_.Flock.RecVStar.repRounds t.m t.c.kLog (2 + s.schedule.points * t.regions.size) = some rounds ∧
      s.schedule.plan = ((rounds.map (·.1)).filter (· != 0)).toList := by
  unfold setting at h
  obtain ⟨⟨spec, t⟩, hs, h⟩ := ebind_ok h
  obtain ⟨hello, -, h⟩ := ebind_ok h
  split at h
  · rename_i rounds hr
    obtain rfl := Except.ok.inj h
    exact ⟨t, rounds, hs, hr, rfl⟩
  · cases h

/-- **The plan's coins are the game's, for a setting `Session.setting` builds**, where the schedules agree.
`PlanAgrees` stays as the hypothesis: it is decidable, and it fails for a statement whose game draws a coin of no
element, which is then outside every theorem that takes this. -/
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

/-- **Soundness at Core's run.** For every prover and every first message of the verifier, over the uniform live
coins, Core's run of the rounds is accepted on a table statement no witness satisfies with probability at most
`ε_sound(σ)`, at the table strategy the prover gives. -/
theorem sound_at_setting (hgood : Claims.Json.Good s.sample)
    (htab : s.spec.tables = #[s.profile.files.tags.table]) (hleaf : Hm96 t)
    (hretain : s.spec.retainRounds = true) (prover : Rounds.Reply Ask)
    (hno : ∀ z : Witness sc.table.S.m, ¬ sc.table.S.Satisfies z) :
    Claims.Pr (accepts s prover first) ≤
      sc.table.soundError H512 enc512 leaf512
        (sc.strategy s.spec.dg (wire s.spec.mPts) hleaf (tapesDecode sc hleaf hretain) prover first) :=
  session_sound s.spec.dg (wire s.spec.mPts) sc hleaf (tapesDecode sc hleaf hretain) prover first
    (recordReads hgood htab) hno

open Classical in
/-- **Knowledge soundness at Core's run.** For every prover `reply` and every first message of the verifier: over
one uniform draw of the live coins and of the extractor's `reruns ≥ 1` coin vectors, the probability that Core's
`Protocol.interact (protocol s)` ends with the verdict one AND the extractor's answer is not a witness of the
executable's statement `tb.statement l` is at most `ε_know(σ, reruns)`, at the table strategy that follows the
prover. The extractor is fixed before the prover and reruns Core's run exactly `reruns` times. -/
theorem knowledge_sound_at_setting
    (hplan : repCoins sc.table.S.m sc.table.S.kLog sc.table.sch (2 * sc.table.S.regions.length + 2) = s.schedule.plan)
    (hgood : Claims.Json.Good s.sample) (htab : s.spec.tables = #[s.profile.files.tags.table]) (hleaf : Hm96 t)
    (hretain : s.spec.retainRounds = true) {tb : Table} (p : Placed tb sc.table.S)
    (l : Security.Ports tb.circuit.Gate 1024) (salt : Fin l.length → Fin 1536 → Fin (2 ^ sc.table.S.m))
    (hopen : RowsOpen p l salt) (reruns : ℕ) (hK : 1 ≤ reruns) :
    ∃ extract : (Fin reruns → Live s) → Security.Extractor (Live s) (Except String History) (tb.statement l).Witness,
      (∀ seed oracle, (extract seed).reruns oracle = reruns) ∧ ∀ prover : Rounds.Reply Ask,
        Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
            Accepted s (runAt s first prover r.1) ∧
              ¬∃ wit, (extract r.2).extract (fun ω => runAt s first prover ω) = some wit ∧
                (tb.statement l).Holds Op.eval wit) ≤
          sc.table.knowledgeError H512 enc512 leaf512
            (tablePlay s.spec.dg (wire s.spec.mPts) sc sc.roundMsgs prover first hplan).strategy reruns :=
  knowledge_sound_run s.spec.dg (wire s.spec.mPts) sc sc.roundMsgs first hplan (recordReads hgood htab) hleaf
    (tapesDecode sc hleaf hretain) p l salt hopen reruns hK

open Classical in
/-- **Knowledge soundness at Core's run, one extractor for every first message**, as Core's
`Security.KnowledgeSound`: the verifier's first message is the statement, the prover holds a `reply` for each,
and the bound holds at each first message over its live coins and seed, the others' fixed at any values. -/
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
            (tablePlay s.spec.dg (wire s.spec.mPts) sc sc.roundMsgs (P first) first hplan).strategy reruns) :=
  session_knowledge_sound_family sc R f hf
    (fun first => simulates s.spec.dg (wire s.spec.mPts) sc sc.roundMsgs first hplan (recordReads hgood htab) hleaf
      (tapesDecode sc hleaf hretain)) reruns hK

end FlockChain
