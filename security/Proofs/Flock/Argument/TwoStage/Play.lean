import Proofs.Flock.Argument.TwoStage.Run
import Proofs.Flock.Argument.Play
import evidence.Reference.Flock.Play

/-!
# Two-stage SPOT over Flock on Core's execution

The headlines of `Run.lean` with the run taken from Core's `Rounds.Execution.play` of the registered run's graph
(`Registered.graph`). The prover is a `Rounds.Execution.Strategy`: a function of everything delivered to its turns so
far, its two commitments included. In the two-stage session that is a function of its turn's arguments
(`rememberedTwo`, `Verity.Flock.Argument.twoStage_strategy`), and the bounds read it as the numbered reply that
function is (`numbered`).
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Refine
open Rounds (Message History Protocol Handler)
open Rounds.Execution (Strategy)

variable {r : Registered}

/-- The registered verifier's inputs of one run. -/
def inputsTwo (r : Registered) (c : r.Coins) : Rounds.Provider Ask Id := fun q => r.provide c q

/-- The handler of one run: the registered verifier follows on the coins `c` and every other action is answered from
the messages delivered to it. -/
def liveTwo (r : Registered) (f : List Message → Option Message) (c : r.Coins) : Handler Ask (Except String) :=
  fun i a xs => if a.party = "verifier" then a.respond (provider r c) xs else argued f i a xs

theorem liveTwo_numbered (f : List Message → Option Message) (c : r.Coins) :
    Handler.numbered (liveTwo r f c) = liveRun r (numbered f) c := rfl

theorem liveTwo_argued (f : List Message → Option Message) (c : r.Coins) (i : ℕ) {k : ℕ}
    (a : Rounds.Action Ask k) (xs : List Message) :
    liveTwo r f c i a xs = .ok (if a.party = "prover" then f xs else a.respond (m := Id) (inputsTwo r c) xs) := by
  unfold liveTwo argued
  by_cases hv : a.party = "verifier"
  · simp only [hv, ↓reduceIte]
    exact Rounds.Execution.respond_ok a (fun _ => rfl) xs
  · by_cases hp : a.party = "prover"
    · simp [hp]
    · simp only [hv, hp, ↓reduceIte]
      refine Rounds.Execution.respond_ok a (fun q => ?_) xs
      obtain ⟨party, ask, function⟩ := a
      cases q
      · rfl
      · exact absurd rfl hv

/-- One run on Core's execution: the result and the log of `play` of the table `σ` induces on the run's coins. -/
def playTwo (r : Registered) (σ : Strategy) (c : r.Coins) : (Unit → Option Message) × Rounds.Log :=
  (Rounds.Execution.play (σ.answers "prover" (fun _ => inputsTwo r c) r.graph (some ∘ Fin.elim0)) r.graph
    (some ∘ Fin.elim0)).run []

/-- The numbered run against a prover that answers from its arguments is accepted exactly when Core's run returns
the verdict one. -/
theorem runAccepted_last (f : List Message → Option Message) (c : r.Coins) :
    RunAccepted r (numbered f) c ↔ (playTwo r (Strategy.last f) c).1 () = some [true] := by
  unfold playTwo
  rw [← Rounds.Execution.accepted_iff_play (liveTwo_argued f c) r.graph Fin.elim0, r.graph_interact_protocol,
    liveTwo_numbered]
  unfold RunAccepted Rounds.Accepted
  cases Protocol.interact r.protocol (liveRun r (numbered f) c) with
  | error e => simp [bind, Except.bind]
  | ok h =>
    simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨_, rfl, one⟩
      exact ⟨_, one, rfl⟩
    · rintro ⟨_, one, rfl⟩
      exact ⟨_, rfl, one⟩

/-- In the two-stage session a strategy's run is the run of the prover that answers from its turn's arguments. -/
theorem playTwo_remembered (σ : Strategy) (c : r.Coins) :
    playTwo r σ c = playTwo r (Strategy.last (rememberedTwo r.schedule.turns σ)) c := by
  unfold playTwo
  rw [Strategy.play_answers, Strategy.play_answers]
  exact twoStage_strategy rfl rfl rfl rfl r.schedule.turns _ σ _ _

/-- Core's run of a strategy returns the verdict one exactly when the numbered run against its numbered reply is
accepted. -/
theorem playTwo_accepted (σ : Strategy) (c : r.Coins) :
    (playTwo r σ c).1 () = some [true] ↔ RunAccepted r (numbered (rememberedTwo r.schedule.turns σ)) c := by
  rw [playTwo_remembered, runAccepted_last]

/-- **Core's run, read as the numbered run.** Against any strategy the numbered run of the registered protocol
returns, its history is the results of Core's log in order, and Core's result is the entry at `last`. -/
theorem playTwo_numbered (σ : Strategy) (c : r.Coins) :
    Protocol.interact r.protocol (liveRun r (numbered (rememberedTwo r.schedule.turns σ)) c) =
        .ok (Rounds.Execution.results (playTwo r σ c).2).toArray ∧
      (playTwo r σ c).1 () = (Rounds.Execution.results (playTwo r σ c).2).toArray[r.last]?.join := by
  rw [playTwo_remembered]
  unfold playTwo
  rw [Strategy.play_answers]
  have ran := Rounds.Execution.interact_play (liveTwo_argued (rememberedTwo r.schedule.turns σ) c) r.graph Fin.elim0
  rw [r.graph_interact_protocol, liveTwo_numbered] at ran
  cases run : Protocol.interact r.protocol (liveRun r (numbered (rememberedTwo r.schedule.turns σ)) c) with
  | error e => simp [run, bind, Except.bind] at ran
  | ok h =>
    simp only [run, bind, Except.bind, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at ran
    have same : (Rounds.Execution.results (((Strategy.last (rememberedTwo r.schedule.turns σ)).play "prover"
        (fun _ => inputsTwo r c) r.graph (some ∘ Fin.elim0)).run []).2).toArray = h := by
      simpa using ran.2.symm
    rw [same]
    exact ⟨rfl, ran.1.symm⟩

/-- **What a verdict of one establishes**, for any strategy: the two commitments and the two challenges arrived, the
challenges select block `i` and child `k`, and Flock's verifier accepted Flock's messages for the statement set up for
that child alone. The messages are the results of Core's log at the run's positions. -/
theorem playTwo_inner (σ : Strategy) (c : r.Coins) (one : (playTwo r σ c).1 () = some [true]) :
    ∃ d ch m e rest stageOne first stageTwo i k s,
      r.reads.mapM (fun i => (Rounds.Execution.results (playTwo r σ c).2)[i]?.join) =
        some (d :: ch :: m :: e :: rest) ∧
      toBytes d = some stageOne ∧ toBytes ch = some first ∧ toBytes m = some stageTwo ∧
      r.sample first e = .ok (i, k) ∧ r.setting stageOne stageTwo i k = .ok s ∧ Accepts s rest := by
  obtain ⟨ran, out⟩ := playTwo_numbered σ c
  have inner := r.protocol_accepted (liveRun_follows r _ c) ran (out ▸ one)
  simpa using inner

/-- An omitted commitment, challenge or Flock message leaves no verdict, for any strategy. -/
theorem playTwo_absent (σ : Strategy) (c : r.Coins) {i : ℕ} (lt : i < r.last)
    (omitted : (Rounds.Execution.results (playTwo r σ c).2)[i]?.join = none) : (playTwo r σ c).1 () = none := by
  obtain ⟨ran, out⟩ := playTwo_numbered σ c
  rw [out]
  exact r.protocol_absent (liveRun_follows r _ c) ran lt (by simpa using omitted)

variable {R : Child} (H : Fits R r) {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
  (accepted : R.table.layout = .ok L) (ok : L.check = true) (reruns : ℕ) (positive : 1 ≤ reruns)

open Classical in
/-- **Two-stage SPOT over Flock on Core's execution.** `two_stage_run` for any prover `σ`, a function of everything
delivered to its turns so far: over the uniform coins of the run, Core's run of the registered graph against the table
`σ` induces returns the verdict one while the harm holds of what the extractor returns with probability at most
`31/32` plus the average of the fibres' slack. -/
theorem two_stage_run_play (σ : Strategy) :
    Claims.Pr (fun c : r.Coins => (playTwo r σ c).1 () = some [true] ∧
        BoundOn.harm (two_stage_fibre H (numbered (rememberedTwo r.schedule.turns σ))
          (residueOf H.sixteen H.size c) (firstOf c) accepted ok reruns positive)) ≤
      31 / 32 + (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.slack (two_stage_fibre H (numbered (rememberedTwo r.schedule.turns σ)) ρ φ accepted ok reruns
            positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  simp only [playTwo_accepted]
  exact two_stage_run H (numbered (rememberedTwo r.schedule.turns σ)) accepted ok reruns positive

open Classical in
/-- **Two-stage SPOT over Flock on Core's execution, at `m = 25`.** `two_stage_run_25` for any prover `σ`. -/
theorem two_stage_run_25_play (σ : Strategy) {b : ℕ} (hre : reruns = 2 ^ (13 + b))
    (h25 : ∀ ρ φ q, At25 ((fibreChild H (numbered (rememberedTwo r.schedule.turns σ)) ρ φ q).instance).stmt) {κ : ℝ}
    (hκ : ∀ ρ φ q prover, ((fibreChild H (numbered (rememberedTwo r.schedule.turns σ)) ρ φ q).instance).scope.table.FindersBelow
      H512 enc512 leaf512
      (((fibreChild H (numbered (rememberedTwo r.schedule.turns σ)) ρ φ q).instance).simulates.strategy prover) κ) :
    Claims.Pr (fun c : r.Coins => (playTwo r σ c).1 () = some [true] ∧
        BoundOn.harm (two_stage_fibre H (numbered (rememberedTwo r.schedule.turns σ))
          (residueOf H.sixteen H.size c) (firstOf c) accepted ok reruns positive)) ≤
      31 / 32 + ((2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) +
        (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.pairTerm (two_stage_fibre H (numbered (rememberedTwo r.schedule.turns σ)) ρ φ accepted ok reruns
            positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  simp only [playTwo_accepted]
  exact two_stage_run_25 H (numbered (rememberedTwo r.schedule.turns σ)) accepted ok reruns positive hre h25 hκ

open Classical in
/-- **Failed extraction on Core's execution.** `two_stage_run_unexplained` for any prover `σ`. -/
theorem two_stage_run_unexplained_play (σ : Strategy) :
    Claims.Pr (fun c : r.Coins => (playTwo r σ c).1 () = some [true] ∧
        BoundOn.unexplainedAt (two_stage_fibre H (numbered (rememberedTwo r.schedule.turns σ))
          (residueOf H.sixteen H.size c) (firstOf c) accepted ok reruns positive)
          (blockOf H.sixteen H.size c, childOf c)) ≤
      (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.slack (two_stage_fibre H (numbered (rememberedTwo r.schedule.turns σ)) ρ φ accepted ok reruns
            positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  simp only [playTwo_accepted]
  exact two_stage_run_unexplained H (numbered (rememberedTwo r.schedule.turns σ)) accepted ok reruns positive

end FlockArgument
