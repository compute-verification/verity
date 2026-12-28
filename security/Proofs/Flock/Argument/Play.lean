import Proofs.Flock.Argument.Graph
import evidence.Proofs.Reference.Handler

/-!
# Flock's soundness and knowledge soundness on Core's execution

`sound_of_setting` and `knowledge_sound_of_setting` with the run taken from Core's `Rounds.Execution.play` of the
session's graph. The prover is a
function of the messages delivered to its turn, which in the session's graph are all the earlier ones; the reply table
`play` reads is the one that function induces on the run's coins (`Rounds.Execution.Strategy.answers`). The error term
reads the prover as the numbered reply it is (`numbered`).
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open _root_.Flock (SessionSpec MerkleScheme PT_LOCAL Tags)
open Rounds (Message History Handler)
open Rounds.Execution (Strategy)

/-- The verifier's inputs of one run: its coins. -/
def coins (s : Setting) (first : Message) (ω : Live s) : Rounds.Provider Ask Id
  | _, _, .reply _ => none
  | _, _, .coins i => coinAt s first ω i

/-- Inputs that hold nothing. -/
def quiet : Rounds.Provider Ask (Except String) := fun _ => .ok none

/-- The handler of a prover that answers from the messages delivered to its turn. -/
def argued (f : List Message → Option Message) : Handler Ask (Except String) :=
  fun _ a xs => if a.party = "prover" then .ok (f xs) else a.respond quiet xs

/-- The numbered reply of that prover, which the error term reads. -/
def numbered (f : List Message → Option Message) : Rounds.Reply Ask :=
  fun _ r xs => if r.party = "prover" then .ok (f xs) else r.respond quiet xs

theorem numbered_argued (f : List Message → Option Message) : Handler.numbered (argued f) = numbered f := rfl

/-- One run's handler answers the prover's actions by `f` and every other action from the run's coins. -/
theorem liveG_argued (s : Setting) (f : List Message → Option Message) (first : Message) (ω : Live s) (i : ℕ)
    {k : ℕ} (a : Rounds.Action Ask k) (xs : List Message) :
    liveG s (argued f) first ω i a xs =
      .ok (if a.party = "prover" then f xs else a.respond (m := Id) (coins s first ω) xs) := by
  unfold liveG argued
  by_cases hv : a.party = "verifier"
  · simp only [hv, ↓reduceIte]
    refine Rounds.Execution.respond_ok a (fun r => ?_) xs
    obtain ⟨party, ask, function⟩ := a
    cases r <;> rfl
  · by_cases hp : a.party = "prover"
    · simp [hp]
    · simp only [hv, hp, ↓reduceIte]
      refine Rounds.Execution.respond_ok a (fun r => ?_) xs
      obtain ⟨party, ask, function⟩ := a
      cases r
      · rfl
      · exact absurd rfl hv

/-- **Soundness of the plain argument on Core's execution.** For every prover `f`, Core's run of the session's graph
against the table `f` induces returns the verdict one, on a statement with no witness, with probability at most the
table game's `soundError`, over the uniform live coins. -/
theorem sound_of_setting_play {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (f : List Message → Option Message) (first : Message),
            (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            Claims.Pr (fun ω : Live s =>
                ((Rounds.Execution.play
                  ((Strategy.last f).answers "prover" (fun _ => coins s first ω)
                    (graphWith Verity.Flock.Plain.ops s) (some ∘ Fin.elim0))
                  (graphWith Verity.Flock.Plain.ops s) (some ∘ Fin.elim0)).run []).1 () = some [true]) ≤
              P.scope.table.soundError H512 enc512 leaf512 (P.strategy (numbered f) first) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := sound_of_setting_graph h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, sound⟩ := hP tb l htab hl
  refine ⟨P, fun f first hno => ?_⟩
  have event : acceptsG Verity.Flock.Plain.ops s (argued f) first = fun ω : Live s =>
      ((Rounds.Execution.play
        ((Strategy.last f).answers "prover" (fun _ => coins s first ω)
          (graphWith Verity.Flock.Plain.ops s) (some ∘ Fin.elim0))
        (graphWith Verity.Flock.Plain.ops s) (some ∘ Fin.elim0)).run []).1 () = some [true] :=
    funext fun ω => propext
      (Rounds.Execution.accepted_iff_play (liveG_argued s f first ω) (graphWith Verity.Flock.Plain.ops s) Fin.elim0)
  rw [← event]
  exact sound (argued f) first hno

/-- One run on Core's execution: the result and the log of `play` of the table `f` induces on the run's coins. -/
def playAt (s : Setting) (first : Message) (f : List Message → Option Message) (ω : Live s) :
    (Unit → Option Message) × Rounds.Log :=
  (Rounds.Execution.play
    ((Strategy.last f).answers "prover" (fun _ => coins s first ω) (graphWith Verity.Flock.Plain.ops s)
      (some ∘ Fin.elim0))
    (graphWith Verity.Flock.Plain.ops s) (some ∘ Fin.elim0)).run []

/-- The record a handler's run keeps, read off Core's run: every turn's result in order. -/
def recorded (r : (Unit → Option Message) × Rounds.Log) : Except String (Option Message × Rounds.Record) :=
  .ok (r.1 (), Array.ofFn (some ∘ Fin.elim0) ++ (Rounds.Execution.results r.2).toArray)

theorem recorded_playAt (s : Setting) (first : Message) (f : List Message → Option Message) (ω : Live s) :
    recorded (playAt s first f ω) = graphRunAt s first (argued f) ω := by
  unfold recorded playAt graphRunAt graphRunAtWith
  rw [Rounds.Execution.interact_play (liveG_argued s f first ω), Strategy.play_answers]

/-- **Knowledge soundness of the plain argument on Core's execution.** `knowledge_sound_of_setting` with the prover a
function of the messages delivered to its turn, the run Core's `play` of the table it induces and acceptance that run's
result: the extractor reruns `play` and reads each run's log. -/
theorem knowledge_sound_of_setting_play {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (reruns : ℕ), 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → List Message → Option Message)
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => playAt s first (Pv first) (c first))
              (fun _ run => run.1 () = some [true])
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
              (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
                Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
                    ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                      @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                  P.scope.table.knowledgeError H512 enc512 leaf512
                    (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs
                      (numbered (Pv first)) first (P.scope.plan_of_setting h ha)).strategy reruns) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := knowledge_sound_of_setting_graph h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, ks⟩ := hP tb l htab hl
  refine ⟨P, fun ha reruns hK => ?_⟩
  have base := Security.KnowledgeSound.execution
    (φ := ((fun Pv first => argued (Pv first)) :
      (Message → List Message → Option Message) → Message → Handler Ask (Except String)))
    (f := recorded)
    (run' := fun (Pv : Message → List Message → Option Message) (c : Message → Live s) (first : Message) =>
      playAt s first (Pv first) (c first))
    (accepts' := fun _ run => run.1 () = some [true])
    (efficient' := fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
    (hrun := fun (Pv : Message → List Message → Option Message) (c : Message → Live s) (first : Message) =>
      recorded_playAt s first (Pv first) (c first))
    (hacc := fun (Pv : Message → List Message → Option Message) (c : Message → Live s) (first : Message) => by
      rw [← recorded_playAt]
      simp [Rounds.Accepted, recorded])
    (heff := fun Ex hEx x seed oracle => by rw [Security.Extractor.reruns_comap]; exact hEx x seed _)
    (ks ha reruns hK)
  simpa only [numbered_argued] using base

end FlockArgument
