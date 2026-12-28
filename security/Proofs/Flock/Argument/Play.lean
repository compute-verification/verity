import Proofs.Flock.Argument.Graph
import evidence.Proofs.Reference.Handler
import evidence.Reference.Flock.Play

/-!
# Flock's soundness and knowledge soundness on Core's execution

`sound_of_setting` and `knowledge_sound_of_setting` with the run taken from Core's `Rounds.Execution.play` of the
session's graph. The prover is a `Rounds.Execution.Strategy`: a function of everything delivered to its turns so far.
The reply table `play` reads is the one the strategy induces on the run's coins (`Strategy.answers`). In the session's
graph each of the prover's turns is delivered every earlier message, so the strategy is a function of its turn's
arguments (`remembered`, `Verity.Flock.Argument.graphOf_strategy`), and the error terms read it as the numbered reply
that function is (`numbered`).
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

/-- Soundness for a prover that answers from its turn's arguments: Core's run of the session's graph
against the table `f` induces returns the verdict one, on a statement with no witness, with probability at most the
table game's `soundError`, over the uniform live coins. -/
private theorem sound_last {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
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

theorem recorded_playAt (s : Setting) (first : Message) (f : List Message → Option Message) (ω : Live s) :
    recorded (playAt s first (Strategy.last f) ω) = graphRunAt s first (argued f) ω :=
  recorded_playAtWith _ s first f ω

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

/-- Knowledge soundness for provers that answer from their turn's arguments: the prover a
function of the messages delivered to its turn, the run Core's `play` of the table it induces and acceptance that run's
result: the extractor reruns `play` and reads each run's log. -/
private theorem knowledge_last {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (reruns : ℕ), 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → List Message → Option Message)
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => playAt s first (Strategy.last (Pv first)) (c first))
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
      playAt s first (Strategy.last (Pv first)) (c first))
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

/-- In the session's graph a strategy's run is the run of the prover that answers from its turn's arguments. -/
theorem playAt_remembered (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) :
    playAt s first σ ω = playAt s first (Strategy.last (remembered s.schedule.turns σ)) ω :=
  playAtWith_remembered _ s first σ ω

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
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := sound_last h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, sound⟩ := hP tb l htab hl
  refine ⟨P, fun σ first hno => ?_⟩
  simp only [playAt_remembered s first σ]
  exact sound (remembered s.schedule.turns σ) first hno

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
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := knowledge_last h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, ks⟩ := hP tb l htab hl
  refine ⟨P, fun ha reruns hK => ?_⟩
  exact Security.KnowledgeSound.execution
    (φ := ((fun Pv first => remembered s.schedule.turns (Pv first)) :
      (Message → Strategy) → Message → List Message → Option Message))
    (f := id)
    (run := fun (Pv : Message → List Message → Option Message) (c : Message → Live s) (first : Message) =>
      playAt s first (Strategy.last (Pv first)) (c first))
    (run' := fun (Pv : Message → Strategy) (c : Message → Live s) (first : Message) =>
      playAt s first (Pv first) (c first))
    (accepts' := fun _ run => run.1 () = some [true])
    (efficient' := fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
    (hrun := fun (Pv : Message → Strategy) (c : Message → Live s) (first : Message) =>
      playAt_remembered s first (Pv first) (c first))
    (hacc := fun (Pv : Message → Strategy) (c : Message → Live s) (first : Message) => by
      rw [playAt_remembered])
    (heff := fun Ex hEx x seed oracle => by rw [Security.Extractor.reruns_comap]; exact hEx x seed _)
    (ks ha reruns hK)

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

/-- **What a verdict of one establishes**, for any strategy: every message of the session arrived, and Flock's
verifier accepted them. The messages are the results of Core's log at the session's positions. -/
theorem play_accepted {s : Setting} (first : Message) (σ : Strategy) (ω : Live s)
    (one : (playAt s first σ ω).1 () = some [true]) :
    ∃ messages, (List.range s.schedule.turns.length).mapM
        (fun i => (Rounds.Execution.results (playAt s first σ ω).2)[i]?.join) = some messages ∧
      Accepts s messages := by
  obtain ⟨ran, out⟩ := playAtWith_numbered Verity.Flock.Plain.ops s first σ ω
  have accepted := protocol_accepted (live_follows s _ first ω) ran (out ▸ one)
  simpa [playAt] using accepted

/-- One omitted reply or one missing coin leaves no verdict, for any strategy. -/
theorem play_absent {s : Setting} (first : Message) (σ : Strategy) (ω : Live s) {i : ℕ}
    (lt : i < s.schedule.turns.length)
    (omitted : (Rounds.Execution.results (playAt s first σ ω).2)[i]?.join = none) :
    (playAt s first σ ω).1 () = none := by
  obtain ⟨ran, out⟩ := playAtWith_numbered Verity.Flock.Plain.ops s first σ ω
  rw [show (playAt s first σ ω).1 () = _ from out]
  exact protocol_absent (live_follows s _ first ω) ran lt (by simpa [playAt] using omitted)

end FlockArgument
