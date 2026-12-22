import security.Proofs.Accounting.Consequences
import security.Proofs.Interaction
import verity.protocols.accounting.memory.PoUS

/-! PoUS's timed read, run by Core's `pous`, on a device fixed before the
    program. The memory attester releases a fresh address at the cut and
    accepts when the answer is the stored word and its clock reads at most
    the deadline. The device is a placed circuit with a schedule; the time
    cut is the window from the address's release to the deadline. What the
    device retains at the cut, what arrives in the window (once, and again
    per other address when produced after the cut) and c bits of fresh
    local input are charged; recomputation inside the window is free. The
    one premise that ties the attester's clock to the device is `onTime`:
    an answer measured on time is read off the values the device computed
    in the window, on the same run. The wipe's claims are separate. -/
set_option autoImplicit false
namespace Verity.Accounting.Timed
open Rounds

abbrev prover : Party := "prover"
abbrev memory : Party := "memory"
abbrev verifier : Party := "verifier"

/-- The requests of one timed read. The honest prover asks for its store;
    the memory attester asks for the address, then for its reading: the
    expected word and the time its clock measured. -/
inductive Read (S : Type) : Inputs where
  | store : Read S prover S
  | address : Read S memory Rounds.Message
  | reading : Read S memory (Rounds.Message × Nat)

/-- One timed read through Core's `pous`. -/
def read (S : Type) (deadline : Nat) (honest : S → Rounds.Message → Option Rounds.Message) : Protocol (Read S) :=
  pous prover memory verifier 1 .store (fun _ => .address) (fun _ => .reading) honest
    fun _ (expected, elapsed) _ b => b == expected && decide (elapsed ≤ deadline)

variable {S : Type} (deadline : Nat) (honest : S → Rounds.Message → Option Rounds.Message)

/-- The memory attester's clock: its reading of the read is the expected
    word, from the trial, and the time the model reports for the run. -/
def clock {Trial : Type} (expected : Trial → Rounds.Message) :
    Measurement (Read S) prover verifier Trial Nat where
  measured := fun {_ _} r => match r with
    | Read.reading => true
    | _ => false
  attested := fun {_ _} r h => by cases r <;> first | exact Bool.noConfusion h | decide
  reading := fun t u {_ _} r _ => match r with
    | Read.reading => some (expected t, u)
    | _ => none

/-- The prover's rounds replaced by a strategy: it reads the address, and
    remembers only that. -/
theorem read_deviate (A : Strategy) (supply : Supply (Read S)) :
    (read S deadline honest).deviate prover A supply =
    [challenge memory [] .address,
     ⟨prover, [0], .none, fun _ xs =>
        A 1 xs ((read S deadline honest).remembered prover 1
          ((Protocol.trial [challenge memory [] (Read.address (S := S))] supply).getD #[])), false⟩,
     ⟨memory, [0,1], .ask .reading, fun (x : Rounds.Message × Nat) xs => match xs with
        | [_,b] => some [b == x.1 && decide (x.2 ≤ deadline)]
        | _ => none, false⟩,
     ⟨memory, [2], .none, fun _ xs => some [1 > 0 && xs.all (· == [true])], false⟩,
     report verifier 3] := rfl

/-- What the prover remembers at its round: the address alone. -/
abbrev heard (q : Rounds.Message) : Nat → Option Rounds.Message :=
  (read S deadline honest).remembered prover 1 #[some q]

theorem address_trial (supply : Supply (Read S)) :
    Protocol.trial [challenge memory [] (Read.address (S := S))] supply = some #[supply .address 0] := by
  rw [Protocol.trial_steps rfl]
  simp [Protocol.steps, Round.step, Round.reply, challenge]

/-- The verifier accepts the timed read exactly when the address is
    released, the strategy answers it, the attester's reading (its second
    request) is available, and the answer is the expected word within the
    deadline. A missing answer, a missing reading or a late one is a
    rejection. -/
theorem read_accepted (A : Strategy) (supply : Supply (Read S)) :
    (read S deadline honest).Accepted prover verifier A supply ↔
      ∃ q y b, supply .address 0 = some q ∧ supply .reading 1 = some y ∧
        A 1 [q] (heard deadline honest q) = some b ∧ b = y.1 ∧ y.2 ≤ deadline := by
  have verdict_of : ∀ h : History, (read S deadline honest).accepts verifier h ↔
      h[4]?.join = some [true] := by
    intro h
    simp [Protocol.accepts, Protocol.outputs, read, pous, report, verdict, List.finRange, challenge]
  simp only [Protocol.Accepted, Protocol.played, read_deviate, address_trial, verdict_of]
  rw [Protocol.trial_steps rfl]
  cases hq : supply Read.address 0 with
  | none => simp [hq, Protocol.steps, Round.step, Round.reply, Round.count, challenge, report, verdict]
  | some q =>
  cases hb : A 1 [q] (heard deadline honest q) with
  | none => simp [hq, hb, heard, Protocol.steps, Round.step, Round.reply, Round.count, challenge, report, verdict]
  | some b =>
  cases hy : supply Read.reading 1 with
  | none => simp [hq, hb, hy, heard, Protocol.steps, Round.step, Round.reply, Round.count, Counts.next, challenge, report, verdict]
  | some y =>
  simp [hq, hb, hy, heard, Protocol.steps, Round.step, Round.reply, Round.count, Counts.next, challenge, report, verdict]

/-- The device, fixed before any program: a placed circuit, the devices
    that answer, and the window from the address's release to the deadline. -/
structure Machine (Op : Nat → Type) (L : Type) where
  circuit : CircuitDescription Op
  place : Placement circuit L
  devices : L → Prop
  window : Std.Rco Nat
  eval : ∀ {n}, Op n → Bits n → Bool

/-- A store of m+1 words of q values, and whatever else varies. -/
abbrev World (m q : Nat) (X : Type) := (Fin (m+1) → Fin q) × X

/-- A program on the machine. On world w and address i, the same run has
    a trace of the machine, the strategy's answer and the attester's
    measured time. `reply` reads a word off the values computed in the window. -/
structure Program {Op : Nat → Type} {L : Type} (M : Machine Op L) (m q c : Nat) (X : Type) where
  schedule : Pebbling M.place
  legal : schedule.Legal
  trace : World m q X → Fin (m+1) → M.circuit.Trace
  side : World m q X → Bits c
  strategy : World m q X → Strategy
  elapsed : World m q X → Fin (m+1) → Nat
  reply : Fin (m+1) → ({g // M.place.block M.devices M.window g} → Bool) → Fin q

variable {Op : Nat → Type} {L X : Type} {m q c : Nat} {M : Machine Op L}

/-- What the device computed in the window on world w and address i. -/
def Program.computed (P : Program M m q c X) (w : World m q X) (i : Fin (m+1)) :=
  M.circuit.values (M.place.block M.devices M.window) (M.circuit.evaluate M.eval (P.trace w i))

/-- The program as a model: one program, whose strategy reads the world and
    whose usage is the attester's measured time on each (world, address). -/
def Program.model (P : Program M m q c X) : Model (World m q X) (World m q X × Fin (m+1)) Nat :=
  ⟨Unit, fun _ w => P.strategy w, fun _ t => P.elapsed t.1 t.2⟩

/-- The attester's clock on (world, address): the stored word, and the time. -/
abbrev wordClock (word : Fin q → Rounds.Message) :
    Measurement (Read S) prover verifier (World m q X × Fin (m+1)) Nat :=
  clock fun t => word (t.1.1 t.2)

/-- ⟨P,V⟩ = 1 on world w at address i: the program plays the prover, the
    experiment answers the store and the address, and the attester's clock
    reads the stored word and the time of this same run. -/
def accepted (E : Experiment (Read S) (World m q X × Fin (m+1))) (word : Fin q → Rounds.Message)
    (P : Program M m q c X) (w : World m q X) (i : Fin (m+1)) : Prop :=
  P.model.Accepted E (wordClock word) Prod.fst (fun _ => read S deadline honest) () (w, i)

instance (E : Experiment (Read S) (World m q X × Fin (m+1))) (word : Fin q → Rounds.Message)
    (P : Program M m q c X) (w : World m q X) (i : Fin (m+1)) :
    Decidable (accepted deadline honest E word P w i) :=
  inferInstanceAs (Decidable (Protocol.Accepted ..))

/-- **Timed storage.** Count every (store, fresh address) pair, rejections
    included. With k the bits the device retained at the cut, the arrivals
    in the window, the arrivals after the cut once more for each other
    address, and c bits of fresh local input, accepted pairs number at most
    `(m+1−(e+1))·|worlds| + (e+1)·2^k·((m+1)q+1)^e` for every e. -/
theorem timed_read (E : Experiment (Read S) (World m q X × Fin (m+1))) (word : Fin q → Rounds.Message)
    (injective : ∀ a b, word a = word b → a = b) (address : Fin (m+1) → Rounds.Message)
    (addressed : ∀ w i, E.answer (w, i) .address 0 = some (address i))
    (worlds : List (World m q X)) (unique : worlds.Nodup) (P : Program M m q c X) (e : Nat)
    (past : ∀ w g, M.circuit.computed g = false → M.place.tick g < M.window.lower →
      ∀ i, P.trace w i g = P.trace w 0 g)
    (fresh : ∀ u v, P.side u = P.side v → ∀ i g, M.place.supplied M.devices M.window g →
      P.trace u i g = P.trace v i g)
    (onTime : ∀ w i memory b, P.strategy w 1 [address i] memory = some b → P.elapsed w i ≤ deadline →
      b = word (P.reply i (P.computed w i)))
    (target : ∀ u v, (∀ i, P.computed u i = P.computed v i) → u.1 = v.1 → u.2 = v.2) :
    let k := (P.schedule.resident M.devices M.window.lower).length +
      P.schedule.delivered M.devices M.window +
      (P.schedule.later M.devices M.window).length * m + c
    (worlds.flatMap fun w => (List.finRange (m+1)).map (Prod.mk w)).countP
      (fun t => decide (accepted deadline honest E word P t.1 t.2)) ≤
      (m+1-(e+1)) * worlds.length + (e+1) * (2^k * ((m+1)*q+1)^e) := by
  intro k
  apply storage worlds unique P.schedule M.devices M.window P.legal M.eval P.trace P.side
    (fun w i => decide (accepted deadline honest E word P w i)) e
    (fun w _ g c t i => past w g c t i) (fun u v _ _ s i g h => fresh u v s i g h) P.reply
  · intro w i ok
    have acc : accepted deadline honest E word P w i := of_decide_eq_true ok
    obtain ⟨_, y, b, hq, hy, hb, eq, late⟩ := (read_accepted deadline honest _ _).mp acc
    simp [Measurement.supply, wordClock, clock, Program.model, addressed] at hq hy
    subst hq; subst hy
    exact injective _ _ ((onTime w i _ b hb late).symm.trans eq)
  · exact fun u v _ _ h => target u v h

/-! The three answers to one read: on time, late and missing. Deadline 5,
    the stored word `[true]`, the address `[false]`. -/

def word : Fin 2 → Rounds.Message := fun x => [x.val == 1]

/-- The answers of one read, its time measured at `elapsed`. -/
def answers (elapsed : Nat) : Supply (Read Unit) := fun {_ _} r _ => match r with
  | .store => some ()
  | .address => some [false]
  | .reading => some ([true], elapsed)

example : (read Unit 5 fun _ _ => none).Accepted prover verifier (fun _ _ _ => some [true]) (answers 3) :=
  (read_accepted 5 _ _ _).mpr ⟨_, _, _, rfl, rfl, rfl, rfl, by decide⟩

example : ¬(read Unit 5 fun _ _ => none).Accepted prover verifier (fun _ _ _ => some [true]) (answers 7) := by
  rw [read_accepted]
  rintro ⟨_, _, _, ⟨⟩, ⟨⟩, _, _, late⟩
  exact absurd late (by decide)

example : ¬(read Unit 5 fun _ _ => none).Accepted prover verifier (fun _ _ _ => none) (answers 0) := by
  rw [read_accepted]
  rintro ⟨_, _, _, ⟨⟩, _, ⟨⟩, _⟩

/-- **Acceptance alone bounds nothing.** A strategy that carries the whole
    store answers every address on time, so every one of the 8 pairs of a
    two-word store of bits passes. With nothing retained, no arrivals and
    no side bits (k = 0, e = 0), `timed_read`'s bound is 5. The premise
    `onTime` is what fails: the answer is not read off the device. -/
theorem carried (a b : Fin 2) (i : Fin 2) :
    (read Unit 0 fun _ _ => none).Accepted prover verifier
      (fun _ xs _ => match xs with
        | [[x]] => some (word (if x then b else a))
        | _ => none)
      (fun {_ _} r _ => match r with
        | .store => some ()
        | .address => some [i.val == 1]
        | .reading => some (word (if i.val == 1 then b else a), 0)) :=
  (read_accepted 0 _ _ _).mpr ⟨_, _, _, rfl, rfl, rfl, rfl, Nat.le_refl 0⟩

example : (2-(0+1)) * 4 + (0+1) * (2^0 * ((1+1)*2+1)^0) = 5 := rfl

end Verity.Accounting.Timed
