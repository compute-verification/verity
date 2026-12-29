import Proofs.Flock.Argument.Headline
import evidence.Proofs.Reference.Handler
import evidence.Reference.Flock.Play
import security.Proofs.Argument

/-!
# Soundness and knowledge soundness of Flock on Core's execution

`sound_of_setting_play` and `knowledge_sound_of_setting_play`: probabilities over the live coins that Core's `play` of
the session's graph, against any prover, returns the verdict one. A prover is a function of everything delivered to its
turns so far; the error terms read it as a numbered reply (`numbered`).
-/

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open _root_.Flock (SessionSpec MerkleScheme PT_LOCAL Tags)
open Rounds (Message History Handler)
open Rounds.Execution (Strategy)

/-- The handler of one run: the verifier follows the graph on the coins `first` and `ω`, and every other action is the
prover's. -/
def liveG (s : Setting) (prover : Handler Ask (Except String)) (first : Message) (ω : Live s) :
    Handler Ask (Except String) :=
  fun i a xs => if a.party = "verifier" then a.respond (provide s first ω) xs else prover i a xs

theorem liveG_numbered (s : Setting) (prover : Handler Ask (Except String)) (first : Message) (ω : Live s) :
    Handler.numbered (liveG s prover first ω) = live s (Handler.numbered prover) first ω := rfl

/-- The run of a profile's graph at given coins: the verdict, and the record of every message. -/
def graphRunAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (prover : Handler Ask (Except String)) (ω : Live s) : Except String (Option Message × Rounds.Record) :=
  (graphWith o s).interact (liveG s prover first ω) Fin.elim0

/-- The graph's run is the numbered run against the numbered reply the handler is, with the verdict read off the
history. -/
theorem graphRunAtWith_eq (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (prover : Handler Ask (Except String)) (ω : Live s) :
    graphRunAtWith o s first prover ω =
      (runAtWith o s first (Handler.numbered prover) ω).map fun h => (h[s.schedule.turns.length]?.join, h) := by
  unfold graphRunAtWith runAtWith
  rw [graphWith_interact, liveG_numbered]
  rfl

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

/-- One run of a profile's graph on Core's execution: the result and the log of `play` against the prover `σ`, on the
run's coins. -/
def playAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) :
    (Unit → Option Message) × Rounds.Log :=
  (Rounds.Execution.play
    (σ.answers "prover" (fun _ => coins s first ω) (graphWith o s) (some ∘ Fin.elim0))
    (graphWith o s) (some ∘ Fin.elim0)).run []

/-- One run of Flock's graph on Core's execution. -/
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

/-- Against a prover that answers from its arguments, the numbered run returns the results of Core's log in order, and
Core's result is the entry after the turns. -/
theorem playAtWith_last (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (f : List Message → Option Message) (ω : Live s) :
    runAtWith o s first (numbered f) ω =
        .ok (Rounds.Execution.results (playAtWith o s first (Strategy.last f) ω).2).toArray ∧
      (playAtWith o s first (Strategy.last f) ω).1 () =
        (Rounds.Execution.results (playAtWith o s first (Strategy.last f) ω).2).toArray[s.schedule.turns.length]?.join := by
  have written := recorded_playAtWith o s first f ω
  rw [graphRunAtWith_eq, numbered_argued] at written
  cases run : runAtWith o s first (numbered f) ω with
  | error e => simp [run, recorded, Except.map] at written
  | ok h =>
    simp only [run, recorded, Except.map, Except.ok.injEq, Prod.mk.injEq] at written
    obtain rfl : _ = h := by simpa using written.2
    exact ⟨rfl, written.1⟩

/-- Core's run against a prover that answers from its arguments returns the verdict one exactly when the numbered run
against its numbered reply is accepted. -/
theorem playAtWith_accepted (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message)
    (f : List Message → Option Message) (ω : Live s) :
    (playAtWith o s first (Strategy.last f) ω).1 () = some [true] ↔ acceptsWith o s (numbered f) first ω := by
  obtain ⟨run, out⟩ := playAtWith_last o s first f ω
  simp [acceptsWith, Accepted, run, out]

/-- In a profile's graph any prover's run is the run of the prover that answers from its turn's arguments. -/
theorem playAtWith_remembered (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy)
    (ω : Live s) :
    playAtWith o s first σ ω = playAtWith o s first (Strategy.last (remembered s.schedule.turns σ)) ω := by
  unfold playAtWith
  rw [Strategy.play_answers, Strategy.play_answers]
  exact graphOf_strategy s.schedule.turns _ σ _ _

/-- Core's run against any prover returns the verdict one exactly when the numbered run against its numbered reply is
accepted. -/
theorem playAtWith_accepts (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) :
    (playAtWith o s first σ ω).1 () = some [true] ↔
      acceptsWith o s (numbered (remembered s.schedule.turns σ)) first ω := by
  rw [playAtWith_remembered]
  exact playAtWith_accepted o s first _ ω

/-- Knowledge soundness of the numbered run is knowledge soundness of Core's, for any profile, relation and error: the
extractor reruns `play` and reads each run's log. -/
theorem knowledge_play (o : Verity.Flock.Argument.Ops) {s : Setting} {W : Type} {R : W → Prop} {reruns : ℕ}
    {within : (Message → Rounds.Reply Ask) → Message → (ℝ → Prop) → Prop}
    (ks : RerunKnowledgeWithin (runAtWith o s) (Accepted s) R reruns within) :
    RerunKnowledgeWithin (playAtWith o s) (fun run => run.1 () = some [true]) R reruns
      fun Pv => within fun first => numbered (remembered s.schedule.turns (Pv first)) :=
  Security.KnowledgeSound.execution (f := fun r => .ok (Rounds.Execution.results r.2).toArray)
    (φ := fun (Pv : Message → Strategy) first => numbered (remembered s.schedule.turns (Pv first)))
    (run' := fun (Pv : Message → Strategy) (c : Message → Live s) first => playAtWith o s first (Pv first) (c first))
    (accepts' := fun _ run => run.1 () = some [true])
    (efficient' := fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
    (hrun := fun (Pv : Message → Strategy) c first => by
      rw [playAtWith_remembered, (playAtWith_last ..).1])
    (hacc := fun (Pv : Message → Strategy) c first => playAtWith_accepts o s first (Pv first) (c first))
    (heff := fun Ex hEx x seed oracle => by rw [Security.Extractor.reruns_comap]; exact hEx x seed _) ks

/-- The numbered run against `f` read from its turn's arguments is the run against a reply that is `f` at every turn
whose position is the number of messages delivered to it. -/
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
      simp only [numbered, party, ↓reduceIte, hP]

/-- Soundness of Flock on Core's execution: on a statement with no witness, the execution against any prover returns the
verdict one with probability at most the table game's soundness error, over the live coins. -/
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
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := sound_of_setting_numbered h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, sound⟩ := hP tb l htab hl
  refine ⟨P, fun σ first hno => ?_⟩
  simp only [playAt, playAtWith_accepts]
  exact sound _ first hno

/-- Knowledge soundness of Flock on Core's execution: for any prover, a probability over the live coins and the reruns'.
The extractor reruns `play` and reads each run's log. -/
theorem knowledge_sound_of_setting_play {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (reruns : ℕ), 1 ≤ reruns →
            RerunKnowledge (playAt s) (fun run => run.1 () = some [true]) ((tb.statement l).Holds Op.eval) reruns
              fun Pv first => P.scope.table.knowledgeError H512 enc512 leaf512
                (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs
                  (numbered (remembered s.schedule.turns (Pv first))) first
                  (P.scope.plan_of_setting h ha)).strategy reruns := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := knowledge_sound_of_setting_numbered h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, ks⟩ := hP tb l htab hl
  exact ⟨P, fun ha reruns hK => knowledge_play Verity.Flock.Plain.ops (ks ha reruns hK)⟩

/-- The numbered run returns the results of Core's log in order, and Core's result is the entry after the turns. -/
theorem playAtWith_numbered (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy)
    (ω : Live s) :
    runAtWith o s first (numbered (remembered s.schedule.turns σ)) ω =
        .ok (Rounds.Execution.results (playAtWith o s first σ ω).2).toArray ∧
      (playAtWith o s first σ ω).1 () =
        (Rounds.Execution.results (playAtWith o s first σ ω).2).toArray[s.schedule.turns.length]?.join := by
  rw [playAtWith_remembered]
  exact playAtWith_last o s first _ ω

end FlockArgument
