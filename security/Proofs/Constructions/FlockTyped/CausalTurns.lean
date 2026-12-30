import Proofs.Constructions.FlockTyped.PhaseLaw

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

theorem drawCount_rounds (n bits : Nat) : drawCount (rounds n bits) = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [rounds_succ, drawCount_send, drawCount_draw, ih]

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

/-! ## A phase's messages agree, proved once for every phase -/

namespace Phase

/-- **Of two responses against two coins, each message is the same where the coins before it are.** -/
@[phase] def Follows {R C : Type} : Phase R C → C → C → R → R → Prop
  | .send _, _, _, r, r' => r = r'
  | .draw .., _, _, _, _ => True
  | .append p q, c, c', r, r' => p.Follows c.1 c'.1 r.1 r'.1 ∧ (c.1 = c'.1 → q.Follows c.2 c'.2 r.2 r'.2)
  | .each _ p, c, c', r, r' => ∀ i : Fin _, before c i = before c' i → p.Follows (c i) (c' i) (r i) (r' i)
  | .via p _ r₀ _ c₀ .., c, c', r, r' => p.Follows (c₀ c) (c₀ c') (r₀ r) (r₀ r')

/-- **The phase's messages agree** where they follow the coins. -/
theorem agrees {R C : Type} (p : Phase R C) (b : p.Backs) {c c' : C} (f : p.Fits c) (f' : p.Fits c') {r r' : R}
    (h : p.Follows c c' r r') : Agrees p.turns (p.draws c) (p.draws c') (p.messages r) (p.messages r') := by
  induction p with
  | send => exact agrees_send (congrArg _ h) (agrees_nil _ _ _)
  | draw => exact agrees_nil _ _ _
  | append p q hp hq =>
    rw [turns_append]
    exact agrees_append (length_draws ..) (length_draws ..) (length_messages ..) (length_messages ..)
      (hp b.1 f.1 f'.1 h.1) fun e =>
        hq b.2 f.2 f'.2 (h.2 (Reads.inj (p.drawn b.1 _ f.1) (p.drawn b.1 _ f'.1) (congrArg _ e)))
  | each n p hp =>
    induction n with
    | zero => exact agrees_nil _ _ _
    | succ n ih =>
      simp only [turns_each, draws, messages, List.replicate_succ, List.ofFn_succ, List.flatten_cons] at ih ⊢
      refine agrees_append (length_draws ..) (length_draws ..) (length_messages ..) (length_messages ..)
        (hp b (f 0) (f' 0) (h 0 rfl)) fun e => ih b (fun i => f i.succ) (fun i => f' i.succ) fun i s => h i.succ ?_
      rw [Fin.val_succ, before_cons, before_cons, s,
        Reads.inj (p.drawn b _ (f 0)) (p.drawn b _ (f' 0)) (congrArg _ e)]
  | via _ _ _ _ _ _ _ h' => exact h' b f.1 f'.1 h

end Phase

end Constructions.FlockTyped
