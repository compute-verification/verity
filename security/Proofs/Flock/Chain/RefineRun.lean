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

end FlockChain
