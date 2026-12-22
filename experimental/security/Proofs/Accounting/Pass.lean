import security.Proofs.Accounting.Memory
import security.Properties.Interaction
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

/-- An accepted pass exposes, on one trial, the seed, the receipt the
    strategy sent on the seed alone, the position, the opening and the
    measurement under which the attester's check passed. -/
theorem accepted_pass (p a v : Party) (pa : p ≠ a) (pv : p ≠ v)
    (witness : I p X) (seed : I a Rounds.Message) (sample : I a Y) (measurement : I a Z)
    (receipt : X → Rounds.Message → Option Rounds.Message)
    (position : Y → Rounds.Message → Rounds.Message → Option Rounds.Message)
    (opening : X → Rounds.Message → Rounds.Message → Option Rounds.Message)
    (pass : Z → List Rounds.Message → Bool) (A : Strategy) (ans : Answers I)
    (acc : (poub p a v witness seed sample measurement receipt position opening pass).Accepted p v A ans) :
    ∃ s r y q o z, ans seed = some s ∧ A 1 [s] = some r ∧ ans sample = some y ∧
      position y s r = some q ∧ A 3 [s, q] = some o ∧ ans measurement = some z ∧
      pass z [s, r, q, o] = true := by
  have h1 : (a == p) = false := by simp [Ne.symm pa]
  have h2 : (v == p) = false := by simp [Ne.symm pv]
  obtain ⟨h, trial, acc⟩ := acc
  simp [Protocol.trial, Protocol.deviate, poub, Protocol.run, Protocol.valid,
    Protocol.received, Protocol.known, Protocol.project, Round.run, challenge, report, verdict,
    h1, h2, Ne.symm pa, Ne.symm pv, List.eraseDups_cons, bne] at trial
  simp [Protocol.accepts, Protocol.outputs, poub, report, verdict, challenge] at acc
  have out (e : History) (t : (pure e : Except String History).toOption = some h) : e = h := by
    simpa [pure, Except.pure, Except.toOption] using t
  cases hs : ans seed with
  | none => simp [*] at trial; cases out _ trial; simp at acc
  | some s =>
  cases hr : A 1 [s] with
  | none => simp [*] at trial; cases out _ trial; simp at acc
  | some r =>
  cases hy : ans sample with
  | none => simp [*] at trial; cases out _ trial; simp at acc
  | some y =>
  cases hq : position y s r with
  | none => simp [*] at trial; cases out _ trial; simp at acc
  | some q =>
  cases ho : A 3 [s, q] with
  | none => simp [*] at trial; cases out _ trial; simp at acc
  | some o =>
  cases hz : ans measurement with
  | none => simp [*] at trial; cases out _ trial; simp at acc
  | some z =>
  simp [*] at trial; cases out _ trial
  simp at acc
  exact ⟨s, r, y, q, o, z, rfl, hr, rfl, hq, ho, rfl, by simpa using acc⟩

end Trial

/-- **PoUB on fixed hardware.** Fix the placed circuit, its legal pebbling,
    the chips and the window before the prover's strategies. Vary the
    store w under one seed s. Suppose every store's pass is accepted at
    every position, its strategy's receipt is read off the chips' block in
    the window, the attester measured that window on the same run, and the
    check binds: a receipt that passes at every position under such a
    measurement is the store's table. Then the arrivals into the chips,
    beside the starting cache and the side bits, carry the table's `m`
    bits less `held + c`. -/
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
    (A : W → Strategy) (ans : W → J → Answers I) (s : Rounds.Message)
    (seeded : ∀ w j, ans w j seed = some s)
    (emitted : ∀ w, A w 1 [s] = some (publish (C.values (pl.block chips ticks) (C.evaluate eval (x w)))))
    (window : Z → Std.Rco Nat) (measured : ∀ w j z, ans w j measurement = some z → window z = ticks)
    (accepted : ∀ w j, (poub p a v witness seed sample measurement receipt position opening pass).Accepted
      p v (A w) (ans w j))
    (table : W → Rounds.Message)
    (binds : ∀ w r, (∀ j, ∃ y q o z, ans w j sample = some y ∧ position y s r = some q ∧
      ans w j measurement = some z ∧ window z = ticks ∧ pass z [s, r, q, o] = true) → r = table w)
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
        (A w) (ans w j) (accepted w j)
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
