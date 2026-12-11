module

public import Properties.Spec.Game
public import Proofs.Model.Argument

/-!
# A spec's order as a game: the proofs

`go_succ` writes one step of `interaction.go` as `step`, and a step that goes on adds one message or one wait
(`step_inr`). So a run on devices `withCoins device rand` reads `rand` only from its own count of messages and waits on
(`go_withCoins`). Against the honest prover's turn, a step of the game is the loop's on devices that give each honest
party the coins the game flipped at it (`step_honest`), and a game whose result is the loop's at every coin has it with
probability 1 (`honest_gameOf`, by induction on the fuel), which is `honestPlays`. The honest strategy is the honest
prover's (`play_honest`), so it reads only what the prover has of the run. `secureAt` is
`Verity.SecurityProofs.Secure` at the spec's layer.
-/

@[expose] public section

namespace Core.Spec

open Verity (Game)
open scoped ENNReal

/-- **One step of the loop**, as `step`: the moves every party makes, and the bytes its device sends a message as. -/
theorem go_succ (parties : List Party) (algorithm : Party → Algorithm) (device : Party → Nat → Capabilities) (fuel : Nat)
    (run : Run) :
    interaction.go parties algorithm device (fuel + 1) run =
      match step (fun p spec program bytes => match program with
          | some name => (interaction.now device run p).program spec name bytes
          | none => pure bytes) false
        (parties.map fun p => (p, algorithm p (interaction.holds device run p) (interaction.now device run p))) run with
      | .inl r => r
      | .inr r => interaction.go parties algorithm device fuel r := by
  rw [interaction.go.eq_2]
  generalize hF : firstMove _ = f
  generalize hW : List.any _ _ = w
  have hF' : pickOf false (parties.map fun p => (p, algorithm p (interaction.holds device run p)
      (interaction.now device run p))) = f := hF
  have hW' : waiting (parties.map fun p => (p, algorithm p (interaction.holds device run p)
      (interaction.now device run p))) = w := hW
  rw [step, hF', hW']
  rcases f with _ | ⟨p, _ | _ | _ | _ | _ | _⟩
  · cases w <;> rfl
  · rename_i program _
    cases program
    · rfl
    · dsimp only
      generalize Capabilities.program _ _ _ _ = res
      cases res <;> rfl
  · cases p
    · rfl
    · dsimp only
      generalize List.isEmpty _ = b
      cases b <;> rfl
    · rfl
  all_goals cases w <;> rfl

/-- **A step that goes on adds one message or one wait.** -/
theorem step_inr (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (first : Bool)
    (moves : List (Party × Move)) (run run' : Run) (h : step send first moves run = .inr run') :
    run'.log.size + run'.waits = run.log.size + run.waits + 1 := by
  unfold step at h
  repeat' split at h
  all_goals first
    | (injection h with h; subst h; simp; omega)
    | (cases h)

/-- **The loop reads the honest parties' randomness only from its count on**: two randomnesses that agree after `run`'s
messages and waits give one run. -/
theorem go_withCoins (parties : List Party) (algorithm : Party → Algorithm) (device : Party → Nat → Capabilities)
    (rand₁ rand₂ : Party → Nat → Nat → Option ByteArray) :
    ∀ (fuel : Nat) (run : Run), (∀ p t, run.log.size + run.waits ≤ t → rand₁ p t = rand₂ p t) →
      interaction.go parties algorithm (withCoins device rand₁) fuel run =
        interaction.go parties algorithm (withCoins device rand₂) fuel run
  | 0, _, _ => rfl
  | fuel + 1, run, h => by
    have hnow : interaction.now (withCoins device rand₁) run = interaction.now (withCoins device rand₂) run := by
      funext p
      simp only [interaction.now, withCoins, h p _ le_rfl]
    have hholds : interaction.holds (withCoins device rand₁) run = interaction.holds (withCoins device rand₂) run := rfl
    rw [go_succ, go_succ, hnow, hholds]
    split
    · rfl
    · next r hs =>
      exact go_withCoins parties algorithm device rand₁ rand₂ fuel r fun p t ht =>
        h p t (by have := step_inr _ _ _ _ _ hs; omega)

section Loop

variable {W : Type} (parties : List Party) (alg : (p : Party) → p.Reads W → Algorithm)
  (device : Party → Nat → Capabilities)

/-- The randomness `rand` with the honest parties' at the step `i` replaced by `r`. -/
def coinsAt (i : Nat) (r : Party → Nat → Option ByteArray) (rand : Party → Nat → Nat → Option ByteArray) :
    Party → Nat → Nat → Option ByteArray :=
  fun q t => if t = i then r q else rand q t

theorem holdsAt_honest (st : State) (h : st.arrival = fun _ _ => 0) (rand : Party → Nat → Nat → Option ByteArray)
    (p : Party) : holdsAt device st p = interaction.holds (withCoins device rand) st.run p := by
  simp only [holdsAt, interaction.holds, withCoins, h, Nat.zero_max, ite_self]

/-- **Against the honest prover's turn, the game's step is the loop's**, on devices that give each honest party the
randomness `r` the game's coins gave it at the step. -/
theorem step_honest (given : (p : Party) → p.Reads W) (st : State) (h : st.arrival = fun _ _ => 0)
    (r : Party → Nat → Option ByteArray) (rand : Party → Nat → Nat → Option ByteArray) :
    let d := withCoins device (coinsAt (st.run.log.size + st.run.waits) r rand)
    step (sendAt device st (honestTurn alg device given st)) (honestTurn alg device given st).first
        (parties.map fun p => (p, moveAt alg device st (honestTurn alg device given st) (r p) p)) st.run =
      step (fun p spec program bytes => match program with
          | some name => (interaction.now d st.run p).program spec name bytes
          | none => pure bytes) false
        (parties.map fun p => (p, alg p (given p) (interaction.holds d st.run p) (interaction.now d st.run p))) st.run := by
  intro d
  have hsend : sendAt device st (honestTurn alg device given st) = fun p spec program bytes => match program with
      | some name => (interaction.now d st.run p).program spec name bytes
      | none => pure bytes := by
    funext p spec program bytes
    cases program with
    | none => rfl
    | some name => by_cases hp : p = .prover <;> simp [sendAt, hp, honestTurn, interaction.now, d, withCoins]
  have hmoves : (parties.map fun p => (p, moveAt alg device st (honestTurn alg device given st) (r p) p)) =
      parties.map fun p => (p, alg p (given p) (interaction.holds d st.run p) (interaction.now d st.run p)) := by
    refine List.map_congr_left fun p _ => ?_
    have hdev : p ≠ .prover → deviceAt device st p (r p) = interaction.now d st.run p := fun hp => by
      simp [deviceAt, interaction.now, d, withCoins, coinsAt, hp]
    cases p with
    | prover => simp [moveAt, honestTurn, interaction.now, d, withCoins]; rfl
    | verifier =>
      simp only [moveAt]
      rw [holdsAt_honest device st h (coinsAt (st.run.log.size + st.run.waits) r rand), hdev (by simp)]
      rfl
    | attester n =>
      simp only [moveAt]
      rw [holdsAt_honest device st h (coinsAt (st.run.log.size + st.run.waits) r rand), hdev (by simp)]
      rfl
  rw [hsend, hmoves]
  rfl

/-- A game that, at every randomness a step's coins give, has its result in `Ev` with probability 1 has it after the
coins too. -/
theorem prob_flips_bind (move : Party → (Nat → Option ByteArray) → Move)
    (f : (Party → Nat → Option ByteArray) → Game Run) (t : (r : _) → (f r).Strategy) (Ev : Run → Prop)
    (h : ∀ r, Game.prob Ev (f r) (t r) = 1) :
    ∀ (ps : List Party) (r₀ : Party → Nat → Option ByteArray),
      Game.prob Ev ((flips move ps r₀).bind f) (Game.Strategy.bind _ f (flipsStrategy move ps r₀) t) = 1
  | [], r₀ => h r₀
  | p :: ps, r₀ => by
    show Game.prob Ev ((flipThen r₀ p (flips move ps) (move p fun _ => none)).bind f)
      (Game.Strategy.bind _ f (flipThenStrategy r₀ p (flips move ps) (flipsStrategy move ps) (move p fun _ => none)) t)
      = 1
    generalize move p (fun _ => none) = m
    cases m with
    | flip n =>
      have hc : ∀ c : Flip n, Game.prob Ev ((flips move ps (Function.update r₀ p c.randomness)).bind f)
          (Game.Strategy.bind _ f (flipsStrategy move ps (Function.update r₀ p c.randomness)) t) = 1 :=
        fun c => prob_flips_bind move f t Ev h ps _
      show Game.avg (fun c : Flip n => Game.prob Ev ((flips move ps (Function.update r₀ p c.randomness)).bind f)
          (Game.Strategy.bind _ f (flipsStrategy move ps (Function.update r₀ p c.randomness)) t)) = 1
      simp only [hc]
      exact Game.avg_const 1
    | send => exact prob_flips_bind move f t Ev h ps r₀
    | output => exact prob_flips_bind move f t Ev h ps r₀
    | abort => exact prob_flips_bind move f t Ev h ps r₀
    | wait => exact prob_flips_bind move f t Ev h ps r₀
    | done => exact prob_flips_bind move f t Ev h ps r₀

theorem prob_after (g : Run → Game Run) (s : (run : Run) → (g run).Strategy) (Ev : Run → Prop) (o : Run ⊕ Run)
    (h₁ : ∀ r, o = .inl r → Ev r) (h₂ : ∀ r, o = .inr r → Game.prob Ev (g r) (s r) = 1) :
    Game.prob Ev (after g o) (afterStrategy g s o) = 1 := by
  cases o with
  | inl r => simp [after, afterStrategy, Game.prob, h₁ r rfl]
  | inr r => exact h₂ r rfl

/-- **Against the honest prover, the game from `st` is the loop from `st.run`**: where every run of the loop on the
devices `device` with every randomness of the honest parties is in `Ev`, the game's is with probability 1. -/
theorem honest_gameOf (given : (p : Party) → p.Reads W) :
    ∀ (fuel : Nat) (st : State), st.arrival = (fun _ _ => 0) → ∀ Ev : Run → Prop,
      (∀ rand, Ev (interaction.go parties (fun p => alg p (given p)) (withCoins device rand) fuel st.run)) →
        Game.prob Ev (gameOf parties alg device fuel st) (honestOf parties alg device given fuel st) = 1
  | 0, st, _, Ev, h => by
    have h0 : Ev st.run := h fun _ _ _ => none
    simp [gameOf, honestOf, Game.prob, h0]
  | fuel + 1, st, h0, Ev, h => by
    let i := st.run.log.size + st.run.waits
    let turn := honestTurn alg device given st
    show Game.prob Ev ((flips (fun p r => moveAt alg device st turn r p) (parties.eraseDups.filter (· != Party.prover))
        fun _ _ => none).bind _) (Game.Strategy.bind _ _ (flipsStrategy _ _ _) _) = 1
    refine prob_flips_bind _ _ _ Ev (fun r => ?_) _ _
    have key := fun rand => step_honest parties alg device given st h0 r rand
    refine prob_after _ _ Ev _
      (fun run (hs : step (sendAt device st turn) turn.first
          (parties.map fun p => (p, moveAt alg device st turn (r p) p)) st.run = .inl run) => ?_)
      (fun run (hs : step (sendAt device st turn) turn.first
          (parties.map fun p => (p, moveAt alg device st turn (r p) p)) st.run = .inr run) => ?_)
    · have hr := h (coinsAt i r fun _ _ _ => none)
      rw [go_succ, ← key, hs] at hr
      exact hr
    · show Game.avg _ = 1
      refine (congrArg Game.avg (funext fun c => ?_)).trans (Verity.Game.avg_const 1)
      refine honest_gameOf given fuel _ ?_ Ev fun rand => ?_
      · funext t q
        show (if _ then _ else _) = 0
        split
        · rfl
        · simp [h0]
      · have hr := h (coinsAt i r rand)
        rw [go_succ, ← key, hs] at hr
        dsimp only at hr
        rwa [go_withCoins parties _ device (coinsAt i r rand) rand fuel run fun p t ht => by
          have := step_inr _ _ _ _ _ hs
          simp only [coinsAt, i]
          split
          · omega
          · rfl] at hr

/-- The honest prover's turn is `honestTurn`. -/
theorem turn_honest (given : (p : Party) → p.Reads W) (st : State) :
    (honestProver alg device given).turn device st = honestTurn alg device given st := rfl

/-- **The honest prover's strategy is the honest strategy**: `honestOf` reads only what the prover has of the run. -/
theorem playOf_honest (given : (p : Party) → p.Reads W) :
    ∀ (fuel : Nat) (st : State),
      playOf parties alg device (honestProver alg device given) fuel st = honestOf parties alg device given fuel st
  | 0, _ => rfl
  | fuel + 1, st => by
    have ih : playOf parties alg device (honestProver alg device given) fuel
        = honestOf parties alg device given fuel := funext (playOf_honest given fuel)
    unfold playOf honestOf
    rw [ih]
    rfl

end Loop

/-- **The honest prover of `S` plays `S`'s honest strategy.** -/
theorem play_honest (S : Spec) (pp : S.Params) (x : S.Statement) (given : (p : Party) → p.Reads S.Input)
    (device : Party → Nat → Capabilities) (fuel : Nat) :
    S.play pp x device fuel (honestProver (fun p given => build S pp p x given) device given)
      = S.honestStrategy pp x given device fuel :=
  playOf_honest S.parties (fun p given => build S pp p x given) device given fuel {}

theorem honestPlays : HonestPlays := by
  intro S pp x given device fuel Ev h
  exact honest_gameOf S.parties (fun p given => build S pp p x given) device given fuel {} rfl Ev h

theorem secureAt : SecureAt := by
  intro S pp x device fuel C circuit enforced error feasible prohibited h hex
  refine Verity.SecurityProofs.Secure _ ⟨[Spec.layer enforced error], feasible, prohibited⟩
    (Verity.Layer.soundIn_of_enforces fun p hp => by rw [List.mem_singleton.1 hp]; exact h) ?_
  intro a ha M hM hF
  exact hex a (ha _ List.mem_cons_self) M (hM _ List.mem_cons_self) hF

end Core.Spec
