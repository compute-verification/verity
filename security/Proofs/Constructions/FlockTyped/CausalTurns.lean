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

/-- The move of the prover's k-th message. -/
def sendAt : List Move → Nat → Nat
  | [], _ => 0
  | .send :: _, 0 => 0
  | .send :: ts, k + 1 => sendAt ts k + 1
  | .draw _ :: ts, k => sendAt ts k + 1

/-- **The prover's k-th message**, of any moves: the moves before it hold k messages and the draws before it. -/
theorem send_shape : ∀ (ts : List Move) (k : Nat), k < sendCount ts →
    ts = ts.take (sendAt ts k) ++ .send :: ts.drop (sendAt ts k + 1) ∧ sendCount (ts.take (sendAt ts k)) = k ∧
      drawCount (ts.take (sendAt ts k)) = drawsBeforeSend ts k ∧ sendAt ts k < ts.length
  | [], _, h => by simp [sendCount] at h
  | .send :: _, 0, _ => by simp [sendAt, sendCount, drawCount, drawsBeforeSend]
  | .send :: ts, k + 1, h => by
    rw [sendCount_send] at h
    obtain ⟨e, s, d, l⟩ := send_shape ts k (by omega)
    refine ⟨congrArg (.send :: ·) e, ?_, ?_, by simp [sendAt, l]⟩
    · rw [sendAt, List.take_succ_cons, sendCount_send, s]
    · rw [sendAt, List.take_succ_cons, drawCount_send, d]; rfl
  | .draw b :: ts, k, h => by
    rw [sendCount_draw] at h
    obtain ⟨e, s, d, l⟩ := send_shape ts k h
    refine ⟨congrArg (.draw b :: ·) e, ?_, ?_, by simp [sendAt, l]⟩
    · rw [sendAt, List.take_succ_cons, sendCount_draw, s]
    · rw [sendAt, List.take_succ_cons, drawCount_draw, d, drawsBeforeSend, Nat.add_comm]

theorem sendAt_append (X Y : List Move) : sendAt (X ++ .send :: Y) (sendCount X) = X.length := by
  induction X with
  | nil => rfl
  | cons t X ih => cases t <;> simp [sendCount_send, sendCount_draw, sendAt, ih]

/-! ## A phase's messages agree, proved once for every phase -/

namespace Phase

/-- **Of two responses against two coins, each message is the same where the coins before it are.** -/
@[phase] def Follows {R C : Type} : Phase R C → C → C → R → R → Prop
  | .send _, _, _, r, r' => r = r'
  | .draw .., _, _, _, _ => True
  | .append p q, c, c', r, r' => p.Follows c.1 c'.1 r.1 r'.1 ∧ (c.1 = c'.1 → q.Follows c.2 c'.2 r.2 r'.2)
  | .each _ p, c, c', r, r' => ∀ i : Fin _, before c i = before c' i → p.Follows (c i) (c' i) (r i) (r' i)
  | .list xs p, d, d', r, r' => ∀ i : Nat, d.take i = d'.take i → ∀ x a a' m m', xs[i]? = some x →
      d[i]? = some a → d'[i]? = some a' → r[i]? = some m → r'[i]? = some m' → (p x).Follows a a' m m'
  | .via p _ r₀ _ c₀ .., c, c', r, r' => p.Follows (c₀ c) (c₀ c') (r₀ r) (r₀ r')

/-- **The phase's messages agree** where they follow the coins. -/
theorem agrees {R C : Type} {sends : Prop} (p : Phase R C) (b : p.Backs sends) {c c' : C} (f : p.Fits c) (f' : p.Fits c') {r r' : R}
    (s : p.Shaped r) (s' : p.Shaped r') (h : p.Follows c c' r r') : Agrees p.turns (p.draws c) (p.draws c') (p.messages r) (p.messages r') := by
  induction p with
  | send => exact agrees_send (congrArg _ h) (agrees_nil _ _ _)
  | draw => exact agrees_nil _ _ _
  | append p q hp hq =>
    rw [turns_append]
    exact agrees_append (length_draws _ _ f.1) (length_draws _ _ f'.1) (length_messages _ _ s.1)
      (length_messages _ _ s'.1) (hp b.1 f.1 f'.1 s.1 s'.1 h.1) fun e =>
        hq b.2 f.2 f'.2 s.2 s'.2 (h.2 (Reads.inj (p.drawn b.1 _ f.1) (p.drawn b.1 _ f'.1) (congrArg _ e)))
  | each n p hp =>
    induction n with
    | zero => exact agrees_nil _ _ _
    | succ n ih =>
      simp only [turns_each, draws, messages, List.replicate_succ, List.ofFn_succ, List.flatten_cons] at ih ⊢
      refine agrees_append (length_draws _ _ (f 0)) (length_draws _ _ (f' 0)) (length_messages _ _ (s 0))
        (length_messages _ _ (s' 0)) (hp b (f 0) (f' 0) (s 0) (s' 0) (h 0 rfl)) fun e =>
          ih b (fun i => f i.succ) (fun i => f' i.succ) (fun i => s i.succ) (fun i => s' i.succ)
            fun i same => h i.succ ?_
      rw [Fin.val_succ, before_cons, before_cons, same,
        Reads.inj (p.drawn b _ (f 0)) (p.drawn b _ (f' 0)) (congrArg _ e)]
  | list xs p hp =>
    rw [turns_list]
    induction xs generalizing c c' r r' with
    | nil => exact agrees_nil _ _ _
    | cons x xs ih =>
      match c, c', r, r', f, f', s, s' with
      | a :: c, a' :: c', m :: r, m' :: r', f, f', s, s' =>
        simp only [Shaped, Fits, List.zip_cons_cons, List.forall_mem_cons, List.length_cons,
          Nat.add_right_cancel_iff] at f f' s s'
        refine agrees_append (length_draws _ _ f.2.1) (length_draws _ _ f'.2.1) (length_messages _ _ s.2.1)
          (length_messages _ _ s'.2.1) (hp x (b x (by simp)) f.2.1 f'.2.1 s.2.1 s'.2.1
            (h 0 rfl x a a' m m' rfl rfl rfl rfl rfl)) fun e =>
          ih (fun x m => b x (by simp [m])) ⟨f.1, f.2.2⟩ ⟨f'.1, f'.2.2⟩ ⟨s.1, s.2.2⟩ ⟨s'.1, s'.2.2⟩ fun i same =>
            h (i + 1) ?_
        rw [List.take_succ_cons, List.take_succ_cons, same,
          Reads.inj ((p x).drawn (b x (by simp)) _ f.2.1) ((p x).drawn (b x (by simp)) _ f'.2.1) (congrArg _ e)]
      | [], _, _, _, f, _, _, _ => simp [Fits] at f
      | _ :: _, [], _, _, _, f', _, _ => simp [Fits] at f'
      | _ :: _, _ :: _, [], _, _, _, s, _ => simp [Shaped] at s
      | _ :: _, _ :: _, _ :: _, [], _, _, _, s' => simp [Shaped] at s'
  | via _ _ _ _ _ _ _ h' => exact h' b f.1 f'.1 s.1 s'.1 h

/-- **Of two responses that follow the same coins, one is the other.** -/
theorem follows_self {R C : Type} (p : Phase R C) {c : C} (f : p.Fits c) {r r' : R} (s : p.Shaped r) (s' : p.Shaped r')
    (h : p.Follows c c r r') : r = r' := by
  induction p with
  | send => exact h
  | draw => rfl
  | append p q hp hq => exact Prod.ext (hp f.1 s.1 s'.1 h.1) (hq f.2 s.2 s'.2 (h.2 rfl))
  | each n p hp => exact funext fun i => hp (f i) (s i) (s' i) (h i rfl)
  | list xs p hp =>
    refine List.ext_getElem (s.1.trans s'.1.symm) fun i lt lt' => ?_
    have hx : i < xs.length := s.1 ▸ lt
    have hc : i < c.length := f.1 ▸ hx
    have mem : ∀ {X : Type} (ys : List X) (hy : i < ys.length), (xs[i], ys[i]) ∈ xs.zip ys := fun ys hy =>
      List.mem_iff_getElem.mpr ⟨i, by simp [hx, hy], by simp⟩
    exact hp _ (f.2 _ (mem c hc)) (s.2 _ (mem r lt)) (s'.2 _ (mem r' lt')) (h i rfl _ _ _ _ _
      (List.getElem?_eq_getElem hx) (List.getElem?_eq_getElem hc) (List.getElem?_eq_getElem hc)
      (List.getElem?_eq_getElem lt) (List.getElem?_eq_getElem lt'))
  | via p r₁ _ _ _ _ _ hp => exact s.2.symm.trans ((congrArg r₁ (hp f.1 s.1 s'.1 h)).trans s'.2)

/-- A list filled value by value, `n x` messages at x. -/
def fillList {X R : Type} (f : X → R → (Nat → Option Message) → R) (n : X → Nat) :
    List X → List R → (Nat → Option Message) → List R
  | x :: xs, d :: ds, get => f x d get :: fillList f n xs ds fun k => get (n x + k)
  | _, _, _ => []

/-- Its value at x, after the messages of those before it. -/
theorem fillList_get {X R : Type} (f : X → R → (Nat → Option Message) → R) (n : X → Nat) {x : X} {d : R} :
    ∀ (xs : List X) (ds : List R) (get : Nat → Option Message) (l : Nat), xs[l]? = some x → ds[l]? = some d →
      (fillList f n xs ds get)[l]? = some (f x d fun k => get (((xs.take l).map n).sum + k))
  | _ :: _, _ :: _, get, 0, hx, hd => by
    obtain rfl := Option.some.inj hx
    obtain rfl := Option.some.inj hd
    simp [fillList]
  | _ :: xs, _ :: ds, get, l + 1, hx, hd => by
    simpa [fillList, Nat.add_assoc] using fillList_get f n xs ds _ l hx hd
  | [], _, _, _, hx, _ => by simp at hx
  | _ :: _, [], _, _, _, hd => by simp at hd

/-- The response whose message k is read from `get k`, d's where that does not read. -/
def fill {R C : Type} : Phase R C → R → (Nat → Option Message) → R
  | .send f, d, get => ((get 0).bind f.codec.decode).getD d
  | .draw .., d, _ => d
  | .append p q, d, get => (p.fill d.1 get, q.fill d.2 fun k => get (sendCount p.turns + k))
  | .each _ p, d, get => fun i => p.fill (d i) fun k => get (i.val * sendCount p.turns + k)
  | .list xs p, d, get => fillList (fun x => (p x).fill) (fun x => sendCount (p x).turns) xs d get
  | .via p r r' .., d, get => r (p.fill (r' d) get)

/-- **What a phase's reader reads is the response its messages fill**, from any response d of its shape. -/
theorem fill_reads {R C : Type} (p : Phase R C) : ∀ {ms rest : List Message} {x : R} (d : R)
    (get : Nat → Option Message), p.Shaped d → p.reply ms = some (x, rest) → (∀ k < sendCount p.turns, get k = ms[k]?) →
    p.fill d get = x := by
  induction p with
  | send f =>
    intro ms rest x d get _ h g
    obtain ⟨m, rfl, e⟩ := next_reads h
    have g0 := g 0 (by simp [turns, onto, sendCount, Move.isDraw])
    simp [fill, g0, e]
  | draw => intro ms rest x d get _ h _; exact (pure_reads h).1
  | append p q hp hq =>
    intro ms rest x d get s h g
    obtain ⟨_, _, e, h⟩ := bind_reads h
    obtain ⟨_, _, e', h⟩ := bind_reads h
    obtain ⟨rfl, rfl⟩ := pure_reads h
    obtain ⟨-, rfl⟩ := p.takes _ _ _ e
    rw [turns_append, sendCount_append] at g
    exact Prod.ext (hp d.1 get s.1 e fun k lt => g k (by omega)) (hq d.2 _ s.2 e' fun k lt => by
      rw [g _ (by omega), List.getElem?_drop])
  | each n p hp =>
    induction n with
    | zero => intro _ _ _ _ _ _ _ _; funext i; exact i.elim0
    | succ n ih =>
      intro ms rest x d get s h g
      obtain ⟨_, _, e, h⟩ := bind_reads h
      obtain ⟨_, _, e', h⟩ := bind_reads h
      obtain ⟨rfl, rfl⟩ := pure_reads h
      obtain ⟨-, rfl⟩ := p.takes _ _ _ e
      rw [turns_each, List.replicate_succ, List.flatten_cons, sendCount_append] at g
      have tail := ih (fun i => d i.succ) (fun k => get (sendCount p.turns + k)) (fun i => s i.succ) e' fun k lt => by
        rw [g _ (by rw [turns_each] at lt; omega), List.getElem?_drop]
      funext i
      cases i using Fin.cases with
      | zero => exact hp (d 0) _ (s 0) e fun k lt => by simpa using g k (by omega)
      | succ i =>
        have := congrFun tail i
        simp only [fill, Fin.val_succ] at this ⊢
        refine (congrArg (p.fill (d i.succ)) (funext fun k => ?_)).trans this
        rw [Nat.succ_mul]; congr 1; omega
  | list xs p hp =>
    induction xs with
    | nil =>
      intro ms rest x d get _ h _
      rw [reply, List.mapM_nil] at h
      exact (pure_reads h).1
    | cons a xs ih =>
      intro ms rest x d get s h g
      cases d with
      | nil => simp [Shaped] at s
      | cons d ds =>
        simp only [Shaped, List.zip_cons_cons, List.forall_mem_cons, List.length_cons, Nat.add_right_cancel_iff] at s
        rw [reply, List.mapM_cons] at h
        obtain ⟨_, _, e, h⟩ := bind_reads h
        obtain ⟨_, _, e', h⟩ := bind_reads h
        obtain ⟨rfl, rfl⟩ := pure_reads h
        obtain ⟨-, rfl⟩ := (p a).takes _ _ _ e
        rw [turns_list, List.flatMap_cons, sendCount_append] at g
        exact congrArg₂ List.cons (hp a d get s.2.1 e fun k lt => g k (by omega))
          (ih ds _ ⟨s.1, s.2.2⟩ e' fun k lt => by
            rw [turns_list] at lt
            rw [g _ (Nat.add_lt_add_left lt _), List.getElem?_drop])
  | via p r r' c c' rr cc hp =>
    intro ms rest x d get s h g
    obtain ⟨_, _, e, h⟩ := bind_reads h
    obtain ⟨rfl, rfl⟩ := pure_reads h
    exact congrArg r (hp _ get s.1 e g)

/-- A filled response is of the phase's shape, where the one it is filled from is. -/
theorem fill_shaped {R C : Type} (p : Phase R C) : ∀ (d : R) (get : Nat → Option Message), p.Shaped d →
    p.Shaped (p.fill d get) := by
  induction p with
  | send | draw => exact fun _ _ _ => trivial
  | append p q hp hq => exact fun d _ s => ⟨hp d.1 _ s.1, hq d.2 _ s.2⟩
  | each n p hp => exact fun d _ s i => hp (d i) _ (s i)
  | list xs p hp =>
    induction xs with
    | nil => exact fun _ _ _ => ⟨rfl, by simp⟩
    | cons x xs ih =>
      intro d get s
      cases d with
      | nil => simp [Shaped] at s
      | cons d ds =>
        simp only [Shaped, List.zip_cons_cons, List.forall_mem_cons, List.length_cons, Nat.add_right_cancel_iff] at s
        have t := ih ds (fun k => get (sendCount (p x).turns + k)) ⟨s.1, s.2.2⟩
        exact ⟨congrArg (· + 1) t.1, List.forall_mem_cons.mpr ⟨hp x d get s.2.1, t.2⟩⟩
  | via p r r' _ _ rr _ hp =>
    exact fun d _ s => ⟨by rw [fill, rr]; exact hp _ _ s.1, by rw [fill, rr]⟩

/-- **A response filled from messages that follow the coins follows them**: where message k is the same whenever the
draws before it are. -/
theorem fill_follows {R C : Type} (p : Phase R C) : ∀ {c c' : C} (d : R) (get get' : Nat → Option Message),
    p.Fits c → p.Fits c' → (∀ k < sendCount p.turns, (p.draws c).take (drawsBeforeSend p.turns k) =
      (p.draws c').take (drawsBeforeSend p.turns k) → get k = get' k) →
    p.Follows c c' (p.fill d get) (p.fill d get') := by
  induction p with
  | send f =>
    intro c c' d get get' _ _ h
    simp only [Follows, fill, h 0 (by simp [turns, onto, sendCount, Move.isDraw]) rfl]
  | draw => intro _ _ _ _ _ _ _ _; trivial
  | append p q hp hq =>
    intro c c' d get get' f f' h
    rw [turns_append, sendCount_append] at h
    refine ⟨hp d.1 get get' f.1 f'.1 fun k lt same => h k (by omega) ?_,
      fun e => hq d.2 _ _ f.2 f'.2 fun k lt same => h _ (by omega) ?_⟩
    · have le := drawsBeforeSend_le p.turns k
      rw [drawsBeforeSend_append_lt _ _ k lt]
      simp only [draws]
      rw [List.take_append_of_le_length (by rw [length_draws _ _ f.1]; omega),
        List.take_append_of_le_length (by rw [length_draws _ _ f'.1]; omega), same]
    · rw [drawsBeforeSend_append_ge]
      simp only [draws]
      rw [e, ← length_draws p c'.1 f'.1, List.take_length_add_append, List.take_length_add_append, same]
  | each n p hp =>
    induction n with
    | zero => intro _ _ _ _ _ _ _ _ i; exact i.elim0
    | succ n ih =>
      intro c c' d get get' f f' h
      have split : ∀ c : Fin (n + 1) → _,
          (each (n + 1) p).draws c = p.draws (c 0) ++ (each n p).draws fun i => c i.succ :=
        fun c => by simp only [draws, List.ofFn_succ, List.flatten_cons]
      rw [split, split, turns_each, List.replicate_succ, List.flatten_cons, sendCount_append] at h
      intro i
      cases i using Fin.cases with
      | zero =>
        intro _
        refine hp (d 0) _ _ (f 0) (f' 0) fun k lt same => ?_
        have le := drawsBeforeSend_le p.turns k
        simpa using h k (by omega) (by
          rw [drawsBeforeSend_append_lt _ _ k lt, List.take_append_of_le_length (by rw [length_draws _ _ (f 0)]; omega),
            List.take_append_of_le_length (by rw [length_draws _ _ (f' 0)]; omega), same])
      | succ i =>
        intro same
        rw [Fin.val_succ, before_cons, before_cons, List.cons.injEq] at same
        have tail := ih (c := fun i => c i.succ) (c' := fun i => c' i.succ) (fun i => d i.succ)
          (fun k => get (sendCount p.turns + k)) (fun k => get' (sendCount p.turns + k)) (fun i => f i.succ)
          (fun i => f' i.succ) (fun k lt s => h _ (by
            rw [turns_each] at lt; omega) (by
            rw [drawsBeforeSend_append_ge, same.1, ← length_draws p (c' 0) (f' 0), List.take_length_add_append,
              List.take_length_add_append, ← turns_each, s])) i same.2
        have shift : ∀ g : Nat → Option Message,
            (fun k => g ((i.val + 1) * sendCount p.turns + k)) =
              fun k => g (sendCount p.turns + (i.val * sendCount p.turns + k)) :=
          fun g => funext fun k => by rw [Nat.succ_mul]; congr 1; omega
        simp only [fill, Fin.val_succ, shift]
        exact tail
  | list xs p hp =>
    induction xs with
    | nil => intro _ _ _ _ _ _ _ _ i _ x _ _ _ _ hx; simp at hx
    | cons x xs ih =>
      intro c c' d get get' f f' h
      match c, c', d, f, f' with
      | _, _, [], _, _ => intro i _ x _ _ _ _ _ _ _ hm; simp [fill, fillList] at hm
      | [], _, _ :: _, f, _ => simp [Fits] at f
      | _ :: _, [], _ :: _, _, f' => simp [Fits] at f'
      | a :: c, a' :: c', d :: ds, f, f' =>
        simp only [Fits, List.zip_cons_cons, List.forall_mem_cons, List.length_cons, Nat.add_right_cancel_iff] at f f'
        rw [turns_list, List.flatMap_cons, sendCount_append] at h
        have cons : ∀ a c, (list (x :: xs) p).draws (a :: c) = (p x).draws a ++ (list xs p).draws c := fun _ _ => rfl
        rw [cons, cons] at h
        intro i same
        cases i with
        | zero =>
          rintro _ _ _ _ _ ⟨⟩ ⟨⟩ ⟨⟩ ⟨⟩ ⟨⟩
          refine hp x d _ _ f.2.1 f'.2.1 fun k lt same => h k (by omega) ?_
          have le := drawsBeforeSend_le (p x).turns k
          rw [drawsBeforeSend_append_lt _ _ k lt, List.take_append_of_le_length (by rw [length_draws _ _ f.2.1]; omega),
            List.take_append_of_le_length (by rw [length_draws _ _ f'.2.1]; omega), same]
        | succ i =>
          rw [List.take_succ_cons, List.take_succ_cons, List.cons.injEq] at same
          refine ih ds _ _ ⟨f.1, f.2.2⟩ ⟨f'.1, f'.2.2⟩ (fun k lt s => h _ (by rw [turns_list] at lt; exact Nat.add_lt_add_left lt _) ?_)
            i same.2
          rw [drawsBeforeSend_append_ge, same.1, ← length_draws _ a' f'.2.1, List.take_length_add_append,
            List.take_length_add_append, ← turns_list, s]
  | via p r r' c c' rr cc hp =>
    intro x x' d get get' f f' h
    simp only [Follows, fill, rr]
    exact hp _ get get' f.1 f'.1 h

end Phase

end Constructions.FlockTyped
