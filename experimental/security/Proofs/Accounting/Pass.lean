import security.Proofs.Accounting.Memory
import security.Proofs.Interaction
import verity.protocols.accounting.memory.PoUB

/-! One accepted pass of Core's `poub` on fixed hardware. The seed is
    released at round 0; the receipt is round 1, a function of the seed
    alone, so it is fixed before the attester's position at round 2. The
    attester's measurement is checked at round 4 on the same run. The
    window is the measured one, from the seed's release to the receipt's
    arrival. The starting cache is what the chips hold when the window
    opens, side information is every input supplied inside it, and
    recomputation inside the chips is free: only information is charged. -/
set_option autoImplicit false
namespace Verity.PoUB
open Rounds Accounting Security


section Trial
variable {I : Inputs} {X Y Z : Type}

/-- What a strategy holds at the receipt: the seed and nothing else. -/
def seedOnly (s : Rounds.Message) : Nat → Option Rounds.Message := fun j => if j = 0 then some s else none

/-- An accepted pass exposes, on one trial, the seed (the attester's first
    request), the receipt the strategy sent holding the seed alone, the
    position (its second request), the opening and the measurement (its
    third) under which the attester's check passed. -/
theorem accepted_pass (p a v : Party) (pa : p ≠ a) (pv : p ≠ v)
    (witness : I p X) (seed : I a Rounds.Message) (sample : I a Y) (measurement : I a Z)
    (receipt : X → Rounds.Message → Option Rounds.Message)
    (position : Y → Rounds.Message → Rounds.Message → Option Rounds.Message)
    (opening : X → Rounds.Message → Rounds.Message → Option Rounds.Message)
    (pass : Z → List Rounds.Message → Bool) (A : Strategy) (supply : Supply I)
    (acc : (poub p a v witness seed sample measurement receipt position opening pass).Accepted p v A supply) :
    ∃ s r y q o z, supply seed 0 = some s ∧ A 1 [s] (seedOnly s) = some r ∧ supply sample 1 = some y ∧
      position y s r = some q ∧ (∃ mem, A 3 [s, q] mem = some o) ∧ supply measurement 2 = some z ∧
      pass z [s, r, q, o] = true := by
  have h1 : ¬ a = p := Ne.symm pa
  have h2 : ¬ v = p := Ne.symm pv
  have t0 : Protocol.trial [(⟨a, [], .ask seed, fun bits _ => some bits, false⟩ : Round I)] supply =
      some #[supply seed 0] := by
    rw [Protocol.trial_steps rfl]; simp [Protocol.steps, Round.step, Round.reply]
  have mem1 : ∀ x, (poub p a v witness seed sample measurement receipt position opening pass).remembered
      p 1 #[x] = fun j => if j = 0 then x else none := by
    intro x; funext j
    by_cases j0 : j = 0
    · subst j0; simp [Protocol.remembered, Protocol.known, Protocol.project, poub, challenge, report, verdict,
        h1, h2, List.eraseDups_cons]
    · simp [Protocol.remembered, Protocol.known, Protocol.project, poub, challenge, report, verdict,
        h1, h2, List.eraseDups_cons, j0]
  simp only [poub, challenge, report, verdict] at mem1
  obtain ⟨h, run, acc⟩ := acc
  rw [Protocol.played, Protocol.trial_steps (by rw [Protocol.deviate_valid]; rfl), Option.some.injEq] at run
  subst run
  simp [Protocol.accepts, Protocol.outputs, poub, report, verdict, challenge] at acc
  simp [Protocol.deviate, Protocol.replace, h1, h2, Protocol.steps, Round.step, Round.reply,
    Round.count, t0, mem1] at acc
  cases hs : supply seed 0 with
  | none => simp [hs] at acc
  | some s =>
  cases hr : A 1 [s] (fun j => if j = 0 then some s else none) with
  | none => simp [hs, hr] at acc
  | some r =>
  cases hy : supply sample 1 with
  | none => simp [hs, hr, hy, Counts.next] at acc
  | some y =>
  cases hq : position y s r with
  | none => simp [hs, hr, hy, hq, Counts.next] at acc
  | some q =>
  simp [hs, hr, hy, hq, Counts.next] at acc
  generalize Protocol.remembered _ p 3 _ = m3 at acc
  cases ho : A 3 [s, q] m3 with
  | none => simp [ho] at acc
  | some o =>
  cases hz : supply measurement 2 with
  | none => simp [ho, hz] at acc
  | some z =>
  simp [ho, hz] at acc
  exact ⟨s, r, y, q, o, z, rfl, hr, rfl, hq, ⟨m3, ho⟩, rfl, acc⟩

end Trial

/-- The measured window is the model's: on a run whose program used u, a
    measured clock answers with the attester's reading of u. So `measured`
    below holds once the device reads the window it watches. -/
theorem measured_window {I : Inputs} {p v : Party} {Trial Usage Z : Type} {q : Party}
    (S : Measurement I p v Trial Usage) (E : Experiment I Trial) (clock : I q Z)
    (window : Z → Std.Rco Nat) (pass : Usage → Std.Rco Nat)
    (measures : S.measured clock = true)
    (reads : ∀ t u n z, S.reading t u clock n = some z → window z = pass u)
    (t : Trial) (u : Usage) (n : Nat) (z : Z) (answer : S.supply E t u clock n = some z) :
    window z = pass u := by
  simp only [Measurement.supply, measures, ite_true] at answer
  exact reads t u n z answer

/-- **PoUB on fixed hardware.** Fix the placed circuit, its legal pebbling,
    the chips and the window before the prover's strategies. Vary the
    store w under one seed s. Suppose every store's pass is accepted at
    every position, its strategy's receipt (holding the seed alone) is read
    off the chips' block in the window, the attester measured that window
    on the same run, and the check binds: a receipt that passes at every
    position under such a measurement is the store's table. Then the
    arrivals into the chips, beside the starting cache and the side bits,
    carry the table's `m` bits less `held + c`. -/
theorem receipt_requires {I : Inputs} {X Y Z J W : Type}
    {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {pl : Placement C L} {c m : Nat}
    (p a v : Party) (pa : p ≠ a) (pv : p ≠ v)
    (witness : I p X) (seed : I a Rounds.Message) (sample : I a Y) (measurement : I a Z)
    (receipt : X → Rounds.Message → Option Rounds.Message)
    (position : Y → Rounds.Message → Rounds.Message → Option Rounds.Message)
    (opening : X → Rounds.Message → Rounds.Message → Option Rounds.Message)
    (pass : Z → List Rounds.Message → Bool)
    (q : Pebbling pl) (chips : L → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → C.Trace) (side : W → Bits c)
    (fresh : ∀ u v, side u = side v → ∀ g, pl.supplied chips ticks g → x u g = x v g)
    (publish : ({g // pl.block chips ticks g} → Bool) → Rounds.Message)
    (A : W → Strategy) (supply : W → J → Supply I) (s : Rounds.Message)
    (seeded : ∀ w j, supply w j seed 0 = some s)
    (emitted : ∀ w, A w 1 [s] (seedOnly s) =
      some (publish (C.values (pl.block chips ticks) (C.evaluate eval (x w)))))
    (window : Z → Std.Rco Nat) (measured : ∀ w j z, supply w j measurement 2 = some z → window z = ticks)
    (accepted : ∀ w j, (poub p a v witness seed sample measurement receipt position opening pass).Accepted
      p v (A w) (supply w j))
    (table : W → Rounds.Message)
    (binds : ∀ w r, (∀ j, ∃ y q o z, supply w j sample 1 = some y ∧ position y s r = some q ∧
      supply w j measurement 2 = some z ∧ window z = ticks ∧ pass z [s, r, q, o] = true) → r = table w)
    (many : ∀ {N}, possibilities (fun _ => True) table N → 2^m ≤ N) :
    let τ := fun w => C.evaluate eval (x w)
    let held := q.resident chips ticks.lower
    Requires (fun w => (Pebbling.contents held.length held (τ w), side w))
      (fun w => Pebbling.contents (q.delivered chips ticks) (q.received chips ticks) (τ w))
      table (m - (held.length + c)) := by
  have isTable (w : W) : publish (C.values (pl.block chips ticks) (C.evaluate eval (x w))) = table w := by
    apply binds
    intro j
    obtain ⟨s', r, y, q', o, z, hs, hr, hy, hq, -, hz, ok⟩ :=
      accepted_pass p a v pa pv witness seed sample measurement receipt position opening pass
        (A w) (supply w j) (accepted w j)
    obtain rfl : s' = s := Option.some.inj (hs.symm.trans (seeded w j))
    obtain rfl := Option.some.inj (hr.symm.trans (emitted w))
    exact ⟨y, q', o, z, hy, hq, hz, measured w j z hz, ok⟩
  apply required_incoming q chips ticks legal eval x side fresh table many
  intro u v same
  exact (isTable u).symm.trans ((congrArg publish same).trans (isTable v))

/-- One bit of store, nothing on the chips: the arriving bit is charged. -/
example : Requires (fun _ : Bool => ()) (fun w (_ : Fin 1) => w) id 1 := by
  refine ⟨fun u v same => congrFun (Prod.mk.inj same).2 0, fun k f enough => ?_⟩
  cases k with
  | succ k => omega
  | zero =>
    have flat : f () (fun _ => true) = f () (fun _ => false) := funext fun i => i.elim0
    exact absurd (enough (u := true) (v := false) (by simp only [flat])) (by decide)

/-- The same bit arrives, but the chips already held it: an accepted pass
    whose arrivals carry the whole store is charged nothing, so "the
    store's bits arrived, so they are charged" overstates. -/
example : Requires (fun w : Bool => w) (fun w (_ : Fin 1) => w) id 0 ∧
    ¬ Requires (fun w : Bool => w) (fun w (_ : Fin 1) => w) id 1 := by
  refine ⟨⟨fun _ _ same => (Prod.mk.inj same).1, fun _ _ _ => Nat.zero_le _⟩, fun h => ?_⟩
  exact absurd (h.cached fun _ _ same => same) (by decide)

end Verity.PoUB
