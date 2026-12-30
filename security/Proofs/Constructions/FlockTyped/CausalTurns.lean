import Proofs.Constructions.FlockTyped.DrawsBack

/-! `Causal` piece by piece: two runs' draws and messages agree at the moves (`Agrees`) where each message is the same
once the draws before it are; agreement of the moves' pieces gives the whole's (`agrees_append`), a move at a time
(`agrees_draw`, `agrees_send`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- Two runs' messages agree wherever their draws before the message do. -/
def Agrees (ts : List Move) (d d' ms ms' : List Message) : Prop :=
  ∀ k, d.take (drawsBeforeSend ts k) = d'.take (drawsBeforeSend ts k) → ms[k]? = ms'[k]?

theorem sendCount_send (ts : List Move) : sendCount (.send :: ts) = sendCount ts + 1 := by
  simp [sendCount, Move.isDraw]

theorem sendCount_draw (b : Nat) (ts : List Move) : sendCount (.draw b :: ts) = sendCount ts := by
  simp [sendCount, Move.isDraw]

theorem drawCount_send (ts : List Move) : drawCount (.send :: ts) = drawCount ts := by
  simp [drawCount, Move.isDraw]

theorem drawCount_draw (b : Nat) (ts : List Move) : drawCount (.draw b :: ts) = drawCount ts + 1 := by
  simp [drawCount, List.countP_cons, Move.isDraw]

theorem drawsBeforeSend_le : ∀ (ts : List Move) (k : Nat), drawsBeforeSend ts k ≤ drawCount ts
  | [], _ => Nat.le_refl _
  | .send :: _, 0 => Nat.zero_le _
  | .send :: ts, k + 1 => by
    rw [drawCount_send]
    exact drawsBeforeSend_le ts k
  | .draw _ :: ts, k => by
    have := drawsBeforeSend_le ts k
    rw [drawCount_draw]
    simp only [drawsBeforeSend]
    omega

theorem drawsBeforeSend_append_lt : ∀ (a b : List Move) (k : Nat), k < sendCount a →
    drawsBeforeSend (a ++ b) k = drawsBeforeSend a k
  | [], _, _, h => by simp [sendCount] at h
  | .send :: _, _, 0, _ => rfl
  | .send :: a, b, k + 1, h => by
    rw [sendCount_send] at h
    exact drawsBeforeSend_append_lt a b k (by omega)
  | .draw _ :: a, b, k, h => by
    rw [sendCount_draw] at h
    simp only [List.cons_append, drawsBeforeSend]
    rw [drawsBeforeSend_append_lt a b k h]

theorem drawsBeforeSend_append_ge : ∀ (a b : List Move) (j : Nat),
    drawsBeforeSend (a ++ b) (sendCount a + j) = drawCount a + drawsBeforeSend b j
  | [], _, _ => by simp [sendCount, drawCount]
  | .send :: a, b, j => by
    rw [sendCount_send, drawCount_send, show sendCount a + 1 + j = (sendCount a + j) + 1 by omega]
    exact drawsBeforeSend_append_ge a b j
  | .draw _ :: a, b, j => by
    rw [sendCount_draw, drawCount_draw]
    simp only [List.cons_append, drawsBeforeSend, drawsBeforeSend_append_ge a b j]
    omega

/-- **Agreement of two pieces**: the first piece's, and the second's once the first's draws are the same. -/
theorem agrees_append {a b : List Move} {d₁ d₂ d₁' d₂' m₁ m₂ m₁' m₂' : List Message}
    (hd : d₁.length = drawCount a) (hd' : d₁'.length = drawCount a) (hm : m₁.length = sendCount a)
    (hm' : m₁'.length = sendCount a) (first : Agrees a d₁ d₁' m₁ m₁') (second : d₁ = d₁' → Agrees b d₂ d₂' m₂ m₂') :
    Agrees (a ++ b) (d₁ ++ d₂) (d₁' ++ d₂') (m₁ ++ m₂) (m₁' ++ m₂') := by
  intro k same
  by_cases lt : k < sendCount a
  · rw [drawsBeforeSend_append_lt a b k lt] at same
    have le := drawsBeforeSend_le a k
    rw [List.take_append_of_le_length (by omega), List.take_append_of_le_length (by omega)] at same
    rw [List.getElem?_append_left (by omega), List.getElem?_append_left (by omega)]
    exact first k same
  · obtain ⟨j, rfl⟩ : ∃ j, k = sendCount a + j := ⟨k - sendCount a, by omega⟩
    have t₁ : d₁.take (drawCount a + drawsBeforeSend b j) = d₁ := List.take_of_length_le (by omega)
    have t₁' : d₁'.take (drawCount a + drawsBeforeSend b j) = d₁' := List.take_of_length_le (by omega)
    rw [drawsBeforeSend_append_ge, List.take_append, List.take_append, t₁, t₁', hd, hd',
      Nat.add_sub_cancel_left] at same
    obtain ⟨e₁, e₂⟩ := List.append_inj same (by rw [hd, hd'])
    rw [List.getElem?_append_right (by omega), List.getElem?_append_right (by omega), hm, hm',
      Nat.add_sub_cancel_left]
    exact second e₁ j e₂

/-- A draw first: the rest agrees once it is the same. -/
theorem agrees_draw {bits : Nat} {ts : List Move} {x x' : Message} {d d' ms ms' : List Message}
    (rest : x = x' → Agrees ts d d' ms ms') : Agrees (.draw bits :: ts) (x :: d) (x' :: d') ms ms' := by
  intro k same
  simp only [drawsBeforeSend, Nat.add_comm 1, List.take_succ_cons, List.cons.injEq] at same
  exact rest same.1 k same.2

/-- A message first: it is the same, and the rest agrees. -/
theorem agrees_send {ts : List Move} {m m' : Message} {d d' ms ms' : List Message} (here : m = m')
    (rest : Agrees ts d d' ms ms') : Agrees (.send :: ts) d d' (m :: ms) (m' :: ms') := by
  intro k same
  cases k with
  | zero => simp [here]
  | succ k => exact rest k same

theorem agrees_nil (ts : List Move) (d d' : List Message) : Agrees ts d d' [] [] := fun _ _ => rfl

/-- Agreement at the same draws and messages. -/
theorem agrees_rfl (ts : List Move) (d d' ms : List Message) : Agrees ts d d' ms ms := fun _ _ => rfl

theorem causal_of_agrees {C : Type} {ts : List Move} {fit : C → Prop} {draws messages : C → List Message}
    (h : ∀ c c', fit c → fit c' → Agrees ts (draws c) (draws c') (messages c) (messages c')) :
    Causal ts fit draws messages := fun c c' k f f' same => h c c' f f' k same

/-- What two readings read from the same message is the same. -/
theorem Reads.inj {X : Type} {r : Draws X} {m m' : Message} {x x' : X} (a : Reads r m x) (a' : Reads r m' x')
    (e : m = m') : x = x' := by
  have h := a []
  rw [e, a' []] at h
  exact (Prod.mk.inj (Option.some.inj h)).1.symm

theorem rounds_succ (n bits : Nat) : rounds (n + 1) bits = .send :: .draw bits :: rounds n bits := rfl

theorem sendCount_rounds (n bits : Nat) : sendCount (rounds n bits) = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [rounds_succ, sendCount_send, sendCount_draw, ih]

/-- Round i of n rounds, with the rounds before it and after it. -/
theorem rounds_split (bits : Nat) : ∀ (n i : Nat), i < n →
    rounds n bits = rounds i bits ++ .send :: .draw bits :: rounds (n - i - 1) bits
  | n + 1, 0, _ => by simp [rounds_succ, show rounds 0 bits = [] from rfl]
  | n + 1, i + 1, h => by
    rw [rounds_succ, rounds_succ, rounds_split bits n i (by omega)]
    simp

theorem length_rounds (n bits : Nat) : (rounds n bits).length = 2 * n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [rounds_succ]; simp [ih]; omega

theorem sendCount_flatMap {X : Type} (xs : List X) (g : X → List Move) :
    sendCount (xs.flatMap g) = (xs.map fun x => sendCount (g x)).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.flatMap_cons, sendCount_append, ih]

theorem drawsBeforeSend_rounds (bits : Nat) : ∀ n k, k < n → drawsBeforeSend (rounds n bits) k = k
  | _ + 1, 0, _ => rfl
  | n + 1, k + 1, h => by
    rw [rounds_succ]
    simp only [drawsBeforeSend]
    rw [drawsBeforeSend_rounds bits n k (by omega)]
    omega

theorem ofFn_eq_map_finRange {X : Type} {n : Nat} (f : Fin n → X) : List.ofFn f = (List.finRange n).map f :=
  List.ext_getElem (by simp) fun i _ _ => by simp

theorem take_ofFn_before {X : Type} {n : Nat} (w : X → Message) (r : Fin n → X) (k : Nat) :
    (List.ofFn fun i => w (r i)).take k = (before r k).map w := by
  simp only [before, ofFn_eq_map_finRange, List.map_take, List.map_map, Function.comp_def]

/-- **A sumcheck's rounds**: message i is the same where the coins before round i are. -/
theorem agrees_rounds {X : Type} (w : X → Message) (inj : ∀ x y, w x = w y → x = y) {n : Nat} (bits : Nat)
    (r r' : Fin n → X) (msg msg' : Fin n → Message) (h : ∀ i : Fin n, before r i = before r' i → msg i = msg' i) :
    Agrees (rounds n bits) (List.ofFn fun i => w (r i)) (List.ofFn fun i => w (r' i)) (List.ofFn msg)
      (List.ofFn msg') := by
  intro k same
  by_cases hk : k < n
  · rw [drawsBeforeSend_rounds bits n k hk, take_ofFn_before, take_ofFn_before] at same
    have e := (List.map_inj_right inj).mp same
    rw [List.getElem?_ofFn, List.getElem?_ofFn]
    simp only [hk, dite_true]
    rw [h ⟨k, hk⟩ e]
  · rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by simp; omega)]

/-! ## A phase's messages agree, proved once for each way a phase is made -/

namespace Phase
variable {R C R' C' : Type}

/-- **A phase's messages are fixed by the coins before them**: of its responses `resp` at its coins, two coins that fit
give messages that agree. -/
def Agrees (p : Phase R C) (resp : C → R) : Prop :=
  ∀ c c', p.fits c → p.fits c' →
    FlockTyped.Agrees p.turns (p.draws c) (p.draws c') (p.messages (resp c)) (p.messages (resp c'))

/-- The prover's message: it draws no coins. -/
theorem Agrees.send (f : Format R) (resp : Unit → R) : (send f).Agrees resp :=
  fun () () _ _ => agrees_rfl _ _ _ _

/-- One phase, then one whose responses may read the first's coins: the first's agreement, and the second's at each of
the first's coins. -/
theorem Agrees.append {p : Phase R C} {q : Phase R' C'} (o : p.InOrder) (b : p.ReadsBack) (r₁ : C → R)
    (r₂ : C → C' → R') (shaped : ∀ c, p.shaped (r₁ c)) (first : p.Agrees r₁) (second : ∀ c, q.Agrees (r₂ c)) :
    (p.append q).Agrees fun c => (r₁ c.1, r₂ c.1 c.2) := fun ⟨c₁, c₂⟩ ⟨c₁', c₂'⟩ f f' =>
  agrees_append (o.drawn _ f.1) (o.drawn _ f'.1) (o.sent _ (shaped _)) (o.sent _ (shaped _)) (first _ _ f.1 f'.1)
    fun e => by
      obtain rfl := Reads.inj (b.coins _ f.1) (b.coins _ f'.1) (congrArg List.flatten e)
      exact second _ _ _ f.2 f'.2

/-- What the prover's message's reader read, of any messages: one message, its value. -/
theorem send_reads {f : Format R} {ms rest : List Message} {x : R} (h : (send f).reply ms = some (x, rest)) :
    ∃ m, ms = m :: rest ∧ f.codec.decode m = some x :=
  next_reads h

end Phase

end Constructions.FlockTyped
