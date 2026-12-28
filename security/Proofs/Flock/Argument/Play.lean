import Proofs.Flock.Argument.Headline
import Proofs.Flock.Argument.Run.Graph
import evidence.Proofs.Reference.Handler
import evidence.Reference.Flock.Play
import security.Proofs.Argument

/-!
# Flock's soundness and knowledge soundness on Core's execution

`sound_of_setting` and `knowledge_sound_of_setting` with the run taken from Core's `Rounds.Execution.play` of the
session's graph. The prover is a `Rounds.Execution.Strategy`: a function of everything delivered to its turns so far.
The reply table `play` reads is the one the strategy induces on the run's coins (`Strategy.answers`). In the session's
graph each of the prover's turns is delivered every earlier message, so the strategy is a function of its turn's
arguments (`remembered`, `Verity.Flock.Argument.graphOf_strategy`), and the error terms read it as the numbered reply
that function is (`numbered`).
-/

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

/-- One run of a profile's graph on Core's execution: the result and the log of `play` of the table `σ` induces on
the run's coins. -/
def playAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) :
    (Unit → Option Message) × Rounds.Log :=
  (Rounds.Execution.play
    (σ.answers "prover" (fun _ => coins s first ω) (graphWith o s) (some ∘ Fin.elim0))
    (graphWith o s) (some ∘ Fin.elim0)).run []

/-- The plain graph's run. -/
def playAt (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) :
    (Unit → Option Message) × Rounds.Log :=
  playAtWith Verity.Flock.Plain.ops s first σ ω

/-- The record a handler's run keeps, read off Core's run: every turn's result in order. -/
def recorded (r : (Unit → Option Message) × Rounds.Log) : Except String (Option Message × Rounds.Record) :=
  .ok (r.1 (), Array.ofFn (some ∘ Fin.elim0) ++ (Rounds.Execution.results r.2).toArray)

theorem recorded_playAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (f : List Message → Option Message) (ω : Live s) :
    recorded (playAtWith o s first (Strategy.last f) ω) = graphRunAtWith o s first (argued f) ω := by
  unfold recorded playAtWith graphRunAtWith
  rw [Rounds.Execution.interact_play (liveG_argued s f first ω), Strategy.play_answers]

/-- Core's run against a prover that answers from its arguments returns the verdict one exactly when the numbered run
against its numbered reply is accepted. -/
theorem playAtWith_accepted (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (f : List Message → Option Message) (ω : Live s) :
    (playAtWith o s first (Strategy.last f) ω).1 () = some [true] ↔ acceptsWith o s (numbered f) first ω := by
  have graph := accepted_graph o s first (argued f) ω
  rw [numbered_argued] at graph
  refine Iff.trans ?_ graph
  rw [← recorded_playAtWith]
  simp [Rounds.Accepted, recorded]

/-- In a profile's graph a strategy's run is the run of the prover that answers from its turn's arguments. -/
theorem playAtWith_remembered (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy)
    (ω : Live s) :
    playAtWith o s first σ ω = playAtWith o s first (Strategy.last (remembered s.schedule.turns σ)) ω := by
  unfold playAtWith
  rw [Strategy.play_answers, Strategy.play_answers]
  exact graphOf_strategy s.schedule.turns _ σ _ _

/-- Core's run against a strategy returns the verdict one exactly when the numbered run against its numbered reply is
accepted. -/
theorem playAtWith_accepts (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) :
    (playAtWith o s first σ ω).1 () = some [true] ↔
      acceptsWith o s (numbered (remembered s.schedule.turns σ)) first ω := by
  rw [playAtWith_remembered]
  exact playAtWith_accepted o s first _ ω

/-- **Knowledge soundness of the numbered run is knowledge soundness of Core's**, for any profile, relation and error: the
extractor reruns `play` and reads each run's log. -/
theorem knowledge_play (o : Verity.Flock.Argument.Ops) {s : Setting} {W : Type} {R : Message → W → Prop} {reruns : ℕ}
    {within : (Message → Rounds.Reply Ask) → Message →
      ((Message → Live s) × (Message → Fin reruns → Live s) → Prop) → Prop}
    (ks : Security.KnowledgeSound R id (fun Pv (c : Message → Live s) first => runAtWith o s first (Pv first) (c first))
      (fun _ run => Accepted s run) (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns) within) :
    Security.KnowledgeSound R id
      (fun (Pv : Message → Strategy) (c : Message → Live s) first => playAtWith o s first (Pv first) (c first))
      (fun _ run => run.1 () = some [true]) (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      fun Pv => within fun first => numbered (remembered s.schedule.turns (Pv first)) :=
  Security.KnowledgeSound.execution (f := fun r => (recorded r).map (·.2))
    (φ := fun (Pv : Message → Strategy) first => numbered (remembered s.schedule.turns (Pv first)))
    (run' := fun (Pv : Message → Strategy) (c : Message → Live s) first => playAtWith o s first (Pv first) (c first))
    (accepts' := fun _ run => run.1 () = some [true])
    (efficient' := fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
    (hrun := fun (Pv : Message → Strategy) c first => by
      rw [playAtWith_remembered, recorded_playAtWith, runAtWith_of_graph, numbered_argued])
    (hacc := fun (Pv : Message → Strategy) c first => playAtWith_accepts o s first (Pv first) (c first))
    (heff := fun Ex hEx x seed oracle => by rw [Security.Extractor.reruns_comap]; exact hEx x seed _) ks

/-- The numbered run against `f` read from its turn's arguments is the run against a reply that is `f` at every turn whose
position is the number of messages delivered to it. -/
theorem runAtWith_args (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (ω : Live s)
    {f : List Message → Option Message} {P : Rounds.Reply Ask} (hP : ∀ r xs, P xs.length r xs = .ok (f xs)) :
    runAtWith o s first (numbered f) ω = runAtWith o s first P ω := by
  unfold runAtWith
  refine Rounds.interact_congr fun i r xs at_ len => ?_
  unfold live
  by_cases hv : r.party = "verifier"
  · simp only [hv, ↓reduceIte]
  · rcases argument_round at_ with v | ⟨party, deps⟩
    · exact absurd v hv
    · obtain rfl : xs.length = i := len.trans deps
      simp only [hv, numbered, party, ↓reduceIte, hP]

/-- **Soundness of the plain argument on Core's execution.** For every prover `σ`, a function of everything delivered
to its turns so far, Core's run of the session's graph against the table `σ` induces returns the verdict one, on a
statement with no witness, with probability at most the table game's `soundError`, over the uniform live coins. -/
theorem sound_of_setting_play {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (σ : Strategy) (first : Message),
            (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            Claims.Pr (fun ω : Live s => (playAt s first σ ω).1 () = some [true]) ≤
              P.scope.table.soundError H512 enc512 leaf512
                (P.strategy (numbered (remembered s.schedule.turns σ)) first) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := sound_of_setting h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, sound⟩ := hP tb l htab hl
  refine ⟨P, fun σ first hno => ?_⟩
  simp only [playAt, playAtWith_accepts]
  exact sound _ first hno

/-- **Knowledge soundness of the plain argument on Core's execution.** `knowledge_sound_of_setting` with the prover a
function of everything delivered to its turns so far, the run Core's `play` of the table it induces and acceptance that
run's result: the extractor reruns `play` and reads each run's log. -/
theorem knowledge_sound_of_setting_play {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (reruns : ℕ), 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Strategy)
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
                      (numbered (remembered s.schedule.turns (Pv first))) first
                      (P.scope.plan_of_setting h ha)).strategy reruns) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := knowledge_sound_of_setting h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, ks⟩ := hP tb l htab hl
  refine ⟨P, fun ha reruns hK => ?_⟩
  have := knowledge_play Verity.Flock.Plain.ops (ks ha reruns hK)
  exact this

/-- **Core's run, read as the numbered run.** Against any strategy the numbered run of the profile's protocol
returns, its history is the results of Core's log in order, and Core's result is the entry after the turns. -/
theorem playAtWith_numbered (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy)
    (ω : Live s) :
    runAtWith o s first (numbered (remembered s.schedule.turns σ)) ω =
        .ok (Rounds.Execution.results (playAtWith o s first σ ω).2).toArray ∧
      (playAtWith o s first σ ω).1 () =
        (Rounds.Execution.results (playAtWith o s first σ ω).2).toArray[s.schedule.turns.length]?.join := by
  rw [playAtWith_remembered]
  have written := recorded_playAtWith o s first (remembered s.schedule.turns σ) ω
  rw [graphRunAtWith_eq, numbered_argued] at written
  cases run : runAtWith o s first (numbered (remembered s.schedule.turns σ)) ω with
  | error e => simp [run, recorded, Except.map] at written
  | ok h =>
    simp only [run, recorded, Except.map, Except.ok.injEq, Prod.mk.injEq] at written
    have same : (Rounds.Execution.results
        (playAtWith o s first (Strategy.last (remembered s.schedule.turns σ)) ω).2).toArray = h := by
      simpa using written.2
    rw [same]
    exact ⟨rfl, written.1⟩

end FlockArgument
