import Proofs.Flock.Argument.Headline
import Proofs.Flock.Argument.Run.Graph
import security.Proofs.Argument

/-!
# The headlines at graph execution

Each headline of `Headline.lean` with its run taken from the execution of the session's graph against any handler
(`graphRunAt`, `Run/Graph.lean`). A handler is any behaviour of the prover: it may refuse, throw or send anything at
each reached action. Each theorem here is its numbered counterpart at the numbered reply the handler is
(`Rounds.Handler.numbered`), through `graphRunAtWith_eq`; the error terms are unchanged and read the prover through
that reply.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open _root_.Flock (SessionSpec MerkleScheme PT_LOCAL Tags)
open Rounds (Message History Handler)

/-- **Soundness of the plain argument at graph execution.** `sound_of_setting` for any handler: the graph's run is
accepted on a statement with no witness with probability at most the table game's `soundError`, over the uniform live
coins. -/
theorem sound_of_setting_graph {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (prover : Handler Ask (Except String)) (first : Message),
            (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            Claims.Pr (acceptsG Verity.Flock.Plain.ops s prover first) ≤
              P.scope.table.soundError H512 enc512 leaf512 (P.strategy (Handler.numbered prover) first) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := sound_of_setting h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, sound⟩ := hP tb l htab hl
  refine ⟨P, fun prover first hno => ?_⟩
  rw [acceptsG_eq]
  exact sound (Handler.numbered prover) first hno

/-- **Knowledge soundness of the plain argument at graph execution.** `knowledge_sound_of_setting` with the prover
a handler, the run the graph's and acceptance the graph's result: the extractor reruns the graph and reads each run's
record. -/
theorem knowledge_sound_of_setting_graph {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (reruns : ℕ), 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Handler Ask (Except String))
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => graphRunAt s first (Pv first) (c first))
              (fun _ run => Rounds.Accepted run)
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
              (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
                Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
                    ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                      @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                  P.scope.table.knowledgeError H512 enc512 leaf512
                    (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs
                      (Handler.numbered (Pv first)) first (P.scope.plan_of_setting h ha)).strategy reruns) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := knowledge_sound_of_setting h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, ks⟩ := hP tb l htab hl
  refine ⟨P, fun ha reruns hK => ?_⟩
  exact Security.KnowledgeSound.execution
    (φ := fun (Pv : Message → Handler Ask (Except String)) first => Handler.numbered (Pv first))
    (f := fun run : Except String (Option Message × Rounds.Record) => run.map (·.2))
    (fun Pv c first => runAtWith_of_graph Verity.Flock.Plain.ops s first (Pv first) (c first))
    (fun Pv c first => accepted_graph Verity.Flock.Plain.ops s first (Pv first) (c first))
    (fun Ex hEx x seed oracle => by rw [Security.Extractor.reruns_comap]; exact hEx x seed _)
    (ks ha reruns hK)

end FlockArgument
