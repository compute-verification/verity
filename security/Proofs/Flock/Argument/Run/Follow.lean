import Proofs.Flock.Argument.Run.GameCoins
import Proofs.Flock.Soundness.Refine.LiveSim

/-!
# A strategy that follows a script

The code's prover answers round by round: its bytes, then the round's coins. A game's strategy that follows it
sends the messages decoded from each round's bytes while they fit the game, then draws the round's coin, and so on.

* **`Play.out`**: a play's output; **`Play.bind`**, a play followed by one at its output; **`Exact.play`**, a play of a
  game of exact coins over them.
* **`Script`**: after each coin, the next state, the messages before the next coin, and the coin as a tape has it.
* **`follow`**: the strategy of `g >>= f` that follows a script through `g`, then continues with a play of `f`'s
  game. It sends a default message where the script's does not fit, and tells the continuation whether every
  message and every coin fitted.
* **`walk`** and **`out_follow`**: where the play of `follow` leaves `g` at given coins.
* **`walk_playsT`**, **`playsT_walk`**: the play fitted throughout exactly when `g` runs on the script's tape
  (`PlaysT`), and then it ends where that run ends. A path that left the coins (`Shape.skip`) never fits, and no run
  on the tape reaches it where each tape coin is read the standard way (`playsT_walk`'s `hstd`).
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Game
open FlockSoundness.Game (Msg Step PlaysT AllInh)

variable {α β : Type}

/-! ## A strategy with its coins -/

/-- The play's output at a point of `Ω`. -/
def Play.out {g : Game α} {Ω : Type} (P : Play g Ω) (ω : Ω) : α := Draws.out g P.strategy P.draws ω

def Play.ret (a : α) (Ω : Type) : Play (.ret a) Ω := ⟨PUnit.unit, PUnit.unit⟩

def Play.send {M : Type} {k : M → Game α} {Ω : Type} (m : M) (P : Play (k m) Ω) : Play (.send M k) Ω :=
  ⟨⟨m, P.strategy⟩, P.draws⟩

def Play.coin {C : Type} [Fintype C] [Nonempty C] {k : C → Game α} {Ω Ω' : Type} [Fintype Ω'] (e : Ω ≃ C × Ω')
    (P : (c : C) → Play (k c) Ω') : Play (.coin C k) Ω :=
  ⟨fun c => (P c).strategy, ⟨Ω', inferInstance, e, fun c => (P c).draws⟩⟩

@[simp] theorem Play.out_ret (a : α) (Ω : Type) (ω : Ω) : (Play.ret a Ω).out ω = a := rfl

@[simp] theorem Play.out_send {M : Type} {k : M → Game α} {Ω : Type} (m : M) (P : Play (k m) Ω) (ω : Ω) :
    (Play.send m P).out ω = P.out ω := rfl

@[simp] theorem Play.out_coin {C : Type} [Fintype C] [Nonempty C] {k : C → Game α} {Ω Ω' : Type} [Fintype Ω']
    (e : Ω ≃ C × Ω') (P : (c : C) → Play (k c) Ω') (ω : Ω) :
    (Play.coin e P).out ω = (P (e ω).1).out (e ω).2 := rfl

/-- Coins `X` beside the ones the play reads are left over. -/
def Draws.left (X : Type) [Fintype X] : ∀ (g : Game α) (s : Strategy g) {Ω : Type}, Draws g s Ω → Draws g s (X × Ω)
  | .ret _, _, _, _ => PUnit.unit
  | .send _ k, s, _, d => Draws.left X (k s.1) s.2 d
  | @Game.coin _ C _ _ k, s, Ω, d =>
    let d' : (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω') := d
    haveI := d'.2.1
    ⟨X × d'.1, inferInstance,
      ⟨fun p => ((d'.2.2.1 p.2).1, (p.1, (d'.2.2.1 p.2).2)), fun p => (p.2.1, d'.2.2.1.symm (p.1, p.2.2)),
        fun p => by simp, fun p => by simp⟩,
      fun c => Draws.left X (k c) (s c) (d'.2.2.2 c)⟩

theorem Draws.out_left (X : Type) [Fintype X] : ∀ (g : Game α) (s : Strategy g) {Ω : Type} (d : Draws g s Ω) (x : X)
    (ω : Ω), Draws.out g s (Draws.left X g s d) (x, ω) = Draws.out g s d ω
  | .ret _, _, _, _, _, _ => rfl
  | .send _ k, s, _, d, x, ω => Draws.out_left X (k s.1) s.2 d x ω
  | @Game.coin _ C _ _ k, s, Ω, d, x, ω => by
    obtain ⟨Ω', iF, e, rest⟩ := d
    exact Draws.out_left X (k (e ω).1) (s (e ω).1) (rest (e ω).1) x (e ω).2

def Play.left (X : Type) [Fintype X] {g : Game α} {Ω : Type} (P : Play g Ω) : Play g (X × Ω) :=
  ⟨P.strategy, Draws.left X g P.strategy P.draws⟩

@[simp] theorem Play.out_left (X : Type) [Fintype X] {g : Game α} {Ω : Type} (P : Play g Ω) (x : X) (ω : Ω) :
    (P.left X).out (x, ω) = P.out ω := Draws.out_left X g P.strategy P.draws x ω

/-- **A play, then a play at its output**: the first's coins, then the second's. -/
noncomputable def Play.bindD {f : α → Game β} {Ω₂ : Type} [Fintype Ω₂] (cont : (a : α) → Play (f a) Ω₂) :
    ∀ (g : Game α) (s : Strategy g) (Ω₁ : Type) [Fintype Ω₁], Draws g s Ω₁ → Play (g.bind f) (Ω₁ × Ω₂)
  | .ret a, _, Ω₁, _, _ => (cont a).left Ω₁
  | .send _ k, s, Ω₁, _, d => Play.send (k := fun m => (k m).bind f) s.1 (Play.bindD cont (k s.1) s.2 Ω₁ d)
  | @Game.coin _ C _ _ k, s, Ω₁, _, d =>
    let d' : (Ω' : Type) × Fintype Ω' × (Ω₁ ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω') := d
    haveI := d'.2.1
    Play.coin (k := fun c => (k c).bind f)
      ((Equiv.prodCongr d'.2.2.1 (Equiv.refl Ω₂)).trans (Equiv.prodAssoc C d'.1 Ω₂))
      fun c => Play.bindD cont (k c) (s c) d'.1 (d'.2.2.2 c)

theorem Play.out_bindD {f : α → Game β} {Ω₂ : Type} [Fintype Ω₂] (cont : (a : α) → Play (f a) Ω₂) :
    ∀ (g : Game α) (s : Strategy g) (Ω₁ : Type) [Fintype Ω₁] (d : Draws g s Ω₁) (ω₁ : Ω₁) (ω₂ : Ω₂),
      (Play.bindD cont g s Ω₁ d).out (ω₁, ω₂) = (cont (Draws.out g s d ω₁)).out ω₂
  | .ret a, _, Ω₁, _, _, ω₁, ω₂ => Play.out_left Ω₁ (cont a) ω₁ ω₂
  | .send _ k, s, Ω₁, _, d, ω₁, ω₂ => Play.out_bindD cont (k s.1) s.2 Ω₁ d ω₁ ω₂
  | @Game.coin _ C _ _ k, s, Ω₁, _, d, ω₁, ω₂ => by
    obtain ⟨Ω', iF, e, rest⟩ := d
    exact Play.out_bindD cont (k (e ω₁).1) (s (e ω₁).1) Ω' (rest (e ω₁).1) (e ω₁).2 ω₂

/-- **A play of `g`, then a play of `f` at its output.** -/
noncomputable def Play.bind {f : α → Game β} {g : Game α} {Ω₁ Ω₂ : Type} [Fintype Ω₁] [Fintype Ω₂] (P : Play g Ω₁)
    (cont : (a : α) → Play (f a) Ω₂) : Play (g.bind f) (Ω₁ × Ω₂) :=
  Play.bindD cont g P.strategy Ω₁ P.draws

@[simp] theorem Play.out_bind {f : α → Game β} {g : Game α} {Ω₁ Ω₂ : Type} [Fintype Ω₁] [Fintype Ω₂]
    (P : Play g Ω₁) (cont : (a : α) → Play (f a) Ω₂) (ω₁ : Ω₁) (ω₂ : Ω₂) :
    (P.bind cont).out (ω₁, ω₂) = (cont (P.out ω₁)).out ω₂ :=
  Play.out_bindD cont g P.strategy Ω₁ P.draws ω₁ ω₂

/-- The coins of `L'` beside those a play reads are left over. -/
def Play.lefts {g : Game α} : (L' : List ℕ) → {L : List ℕ} → Play g (CoinBits L) → Play g (CoinBits (L' ++ L))
  | [], _, P => P
  | n :: L', _, P => (Play.lefts L' P).left (Fin (128 * n) → Bool)

theorem allInh_nonempty {M : Type} {k : M → Game α} (h : AllInh (.send M k)) : Nonempty M := by
  cases h
  assumption

open Classical in
/-- **A play of a game of exact coins over them**: any message at each node, each coin read by the shape's
bijection. -/
noncomputable def Exact.play {std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop} :
    ∀ (g : Game α) {L : List ℕ}, Exact std L g → AllInh g → Play g (CoinBits L)
  | .ret a, L, _, _ => Play.ret a (CoinBits L)
  | .send M k, _, h, hinh =>
    haveI := allInh_nonempty hinh
    Play.send (Classical.arbitrary M) (Exact.play (k _) (h _) (hinh.send_k _))
  | @Game.coin _ _ _ _ _, [], h, _ => nomatch h
  | @Game.coin _ _ _ _ k, _ :: L, h, hinh =>
    Play.coin (Equiv.prodCongr h.1.1 (Equiv.refl (CoinBits L))) fun c => Exact.play (k c) (h.2 c) (hinh.coin_k c)

/-! ## Following a script -/

/-- **What the prover gives after a coin**: from the state before the coin, the coin's size and its bits, the
next state, the messages before the next coin, and the coin as the tape has it. -/
structure Script (St : Type) where
  after : St → (n : ℕ) → (Fin (128 * n) → Bool) → St × List Msg × Msg

variable {St : Type}

/-- The script's tape over the coins of `L`: the pending messages, then each coin and the messages after it. -/
def Script.tape (sc : Script St) : (L : List ℕ) → St → List Msg → CoinBits L → List Step
  | [], _, cur, _ => cur.map .inl
  | n :: L, st, cur, b =>
    cur.map .inl ++ .inr (sc.after st n b.1).2.2 :: sc.tape L (sc.after st n b.1).1 (sc.after st n b.1).2.1 b.2

/-- The script's state after the coins of `L`. -/
def Script.final (sc : Script St) : (L : List ℕ) → St → CoinBits L → St
  | [], st, _ => st
  | n :: L, st, b => sc.final L (sc.after st n b.1).1 b.2

open Classical in
/-- The message to send at a node of type `M`: the pending one if it has that type, else any. -/
noncomputable def fit (M : Type) [Nonempty M] : List Msg → M × List Msg × Bool
  | ⟨M', m⟩ :: q => if h : M' = M then (h ▸ m, q, true) else (Classical.arbitrary M, [], false)
  | [] => (Classical.arbitrary M, [], false)

variable {std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop}

open Classical in
/-- **Where the play that follows the script leaves `g`** at the coins `b`: `g`'s output, the script's state, and
whether every message and every coin fitted and the script ended with `g`. -/
noncomputable def walk (sc : Script St) : ∀ (g : Game α) {L : List ℕ}, Shape std L g → AllInh g → St → List Msg →
    Bool → CoinBits L → α × St × Bool
  | .ret a, L, _, _, st, cur, ok, _ => (a, st, ok && cur.isEmpty && L.isEmpty)
  | .send M k, _, x, hinh, st, cur, ok, b =>
    haveI := allInh_nonempty hinh
    walk sc (k (fit M cur).1) (x _) (hinh.send_k _) st (fit M cur).2.1 (ok && (fit M cur).2.2) b
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _ => nomatch x
  | @Game.coin _ C _ _ k, n :: _, .inl x, hinh, st, cur, ok, b =>
    walk sc (k (x.1.1 b.1)) (x.2 _) (hinh.coin_k _) (sc.after st n b.1).1 (sc.after st n b.1).2.1
      (ok && cur.isEmpty && decide ((sc.after st n b.1).2.2 = ⟨C, x.1.1 b.1⟩)) b.2
  | @Game.coin _ _ _ _ _, _ :: _, .inr x, _, st, _, _, b => (x.2.out b.2, st, false)

open Classical in
/-- **The strategy that follows the script through `g`**, then plays `cont` in what follows `g`: at a message node
it sends the pending message if it has the node's type, else any message; at a coin it takes the script's next
messages. `cont` is told `g`'s output, the script's state and whether everything fitted. -/
noncomputable def follow (sc : Script St) {f : α → Game β} {Ω₂ : Type} [Fintype Ω₂] :
    ∀ (g : Game α) {L : List ℕ}, Shape std L g → AllInh g → St → List Msg → Bool →
      ((a : α) → St → Bool → Play (f a) Ω₂) → Play (g.bind f) (CoinBits L × Ω₂)
  | .ret a, L, _, _, st, cur, ok, cont => (cont a st (ok && cur.isEmpty && L.isEmpty)).left (CoinBits L)
  | .send M k, _, x, hinh, st, cur, ok, cont =>
    haveI := allInh_nonempty hinh
    Play.send (k := fun m => (k m).bind f) (fit M cur).1
      (follow sc (k (fit M cur).1) (x _) (hinh.send_k _) st (fit M cur).2.1 (ok && (fit M cur).2.2) cont)
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _ => nomatch x
  | @Game.coin _ _ _ _ _, n :: _, .inr x, _, st, _, _, cont =>
    (x.2.left (Fin (128 * n) → Bool)).bind fun a => cont a st false
  | @Game.coin _ C _ _ k, n :: L, .inl x, hinh, st, cur, ok, cont =>
    Play.coin (k := fun c => (k c).bind f)
      ((Equiv.prodCongr (Equiv.prodCongr x.1.1 (Equiv.refl (CoinBits L))) (Equiv.refl Ω₂)).trans
        (Equiv.prodAssoc C (CoinBits L) Ω₂))
      fun c => follow sc (k c) (x.2 c) (hinh.coin_k c) (sc.after st n (x.1.1.symm c)).1
        (sc.after st n (x.1.1.symm c)).2.1
        (ok && cur.isEmpty && decide ((sc.after st n (x.1.1.symm c)).2.2 = ⟨C, c⟩)) cont

open Classical in
/-- **The play of `follow` leaves `g` where `walk` says**, and goes on as `cont` plays. -/
theorem out_follow (sc : Script St) {f : α → Game β} {Ω₂ : Type} [Fintype Ω₂] :
    ∀ (g : Game α) {L : List ℕ} (x : Shape std L g) (hinh : AllInh g) (st : St) (cur : List Msg) (ok : Bool)
      (cont : (a : α) → St → Bool → Play (f a) Ω₂) (b : CoinBits L) (ω : Ω₂),
      (follow sc g x hinh st cur ok cont).out (b, ω) =
        (cont (walk sc g x hinh st cur ok b).1 (walk sc g x hinh st cur ok b).2.1
          (walk sc g x hinh st cur ok b).2.2).out ω
  | .ret a, L, _, _, st, cur, ok, cont, b, ω => by
    simp only [follow, walk]
    exact Play.out_left _ _ _ _
  | .send M k, _, x, hinh, st, cur, ok, cont, b, ω => by
    have := allInh_nonempty hinh
    simp only [follow, walk]
    exact out_follow sc (k (fit M cur).1) (x _) (hinh.send_k _) st (fit M cur).2.1 (ok && (fit M cur).2.2) cont b ω
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _, _, _ => nomatch x
  | @Game.coin _ _ _ _ _, n :: _, .inr x, _, st, _, _, cont, b, ω => by
    simp only [follow, walk]
    exact (Play.out_bind (x.2.left (Fin (128 * n) → Bool)) (fun a => cont a st false) b ω).trans
      (congrArg (fun a => (cont a st false).out ω) (Play.out_left _ x.2 b.1 b.2))
  | @Game.coin _ C _ _ k, n :: L, .inl x, hinh, st, cur, ok, cont, b, ω => by
    simp only [follow, walk]
    show (follow sc (k (x.1.1 b.1)) (x.2 _) (hinh.coin_k _) (sc.after st n (x.1.1.symm (x.1.1 b.1))).1
      (sc.after st n (x.1.1.symm (x.1.1 b.1))).2.1
      (ok && cur.isEmpty && decide ((sc.after st n (x.1.1.symm (x.1.1 b.1))).2.2 = ⟨C, x.1.1 b.1⟩)) cont).out
        (b.2, ω) = _
    rw [Equiv.symm_apply_apply]
    exact out_follow sc (k (x.1.1 b.1)) (x.2 _) (hinh.coin_k _) _ _ _ cont b.2 ω

/-! ## The play fits exactly when the game runs on the script's tape -/

theorem PlaysT.coin' {C : Type} {iF : Fintype C} {iN : Nonempty C} {k : C → Game α} {x : C} {s : Step}
    {ts : List Step} {a : α} (hs : s = .inr ⟨C, x⟩) (h : PlaysT (k x) ts a) :
    PlaysT (@Game.coin α C iF iN k) (s :: ts) a := hs ▸ PlaysT.coin x h

theorem Script.tape_cons (sc : Script St) (L : List ℕ) (st : St) (m : Msg) (q : List Msg) (b : CoinBits L) :
    sc.tape L st (m :: q) b = .inl m :: sc.tape L st q b := by
  cases L <;> rfl

theorem Script.tape_eq_nil (sc : Script St) {L : List ℕ} {st : St} {cur : List Msg} {b : CoinBits L}
    (h : sc.tape L st cur b = []) : cur = [] ∧ L = [] := by
  cases L with
  | nil => exact ⟨by simpa [Script.tape] using h, rfl⟩
  | cons n L => simp [Script.tape] at h

theorem fit_same (M : Type) [Nonempty M] (m : M) (q : List Msg) : fit M (⟨M, m⟩ :: q) = (m, q, true) := by
  simp [fit]

theorem fit_ok {M : Type} [Nonempty M] {cur : List Msg} (h : (fit M cur).2.2 = true) :
    cur = ⟨M, (fit M cur).1⟩ :: (fit M cur).2.1 := by
  cases cur with
  | nil => simp [fit] at h
  | cons hd q =>
    obtain ⟨M', m⟩ := hd
    by_cases hM : M' = M
    · subst hM
      simp [fit]
    · simp [fit, hM] at h

open Classical in
/-- **A walk that takes a skip ends unfitted.** -/
theorem walk_skip (sc : Script St) {C : Type} [Fintype C] [Nonempty C] {k : C → Game α} {n : ℕ} {L : List ℕ}
    (hno : ∀ e, ¬ std n C e) (P : Play (Game.coin C k) (CoinBits L)) (hinh : AllInh (Game.coin C k)) (st : St)
    (cur : List Msg) (ok : Bool) (b : CoinBits (n :: L)) :
    (walk sc (Game.coin C k) (Shape.skip hno P) hinh st cur ok b).2.2 = false := rfl

open Classical in
/-- Once a message or a coin did not fit, the play is marked so to its end. -/
theorem walk_false (sc : Script St) : ∀ (g : Game α) {L : List ℕ} (x : Shape std L g) (hinh : AllInh g) (st : St)
    (cur : List Msg) (b : CoinBits L), (walk sc g x hinh st cur false b).2.2 = false
  | .ret _, _, _, _, _, _, _ => by simp [walk]
  | .send M k, _, x, hinh, st, cur, b => by
    have := allInh_nonempty hinh
    simp only [walk, Bool.false_and]
    exact walk_false sc _ _ _ _ _ b
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _ => nomatch x
  | @Game.coin _ _ _ _ _, _ :: _, .inr x, _, _, _, _ => rfl
  | @Game.coin _ C _ _ k, n :: L, .inl x, hinh, st, cur, b => by
    simp only [walk, Bool.false_and]
    exact walk_false sc _ _ _ _ _ b.2

open Classical in
/-- **A play that fitted throughout is a run on the script's tape.** -/
theorem walk_playsT (sc : Script St) : ∀ (g : Game α) {L : List ℕ} (x : Shape std L g) (hinh : AllInh g) (st : St)
    (cur : List Msg) (ok : Bool) (b : CoinBits L), (walk sc g x hinh st cur ok b).2.2 = true →
      ok = true ∧ PlaysT g (sc.tape L st cur b) (walk sc g x hinh st cur ok b).1
  | .ret a, L, _, _, st, cur, ok, b, h => by
    simp only [walk, Bool.and_eq_true, List.isEmpty_iff] at h
    obtain ⟨⟨hok, hcur⟩, hL⟩ := h
    subst hL hcur
    exact ⟨hok, PlaysT.ret a⟩
  | .send M k, L, x, hinh, st, cur, ok, b, h => by
    have := allInh_nonempty hinh
    simp only [walk] at h ⊢
    obtain ⟨hok, hp⟩ := walk_playsT sc (k (fit M cur).1) (x _) (hinh.send_k _) st (fit M cur).2.1
      (ok && (fit M cur).2.2) b h
    rw [Bool.and_eq_true] at hok
    have ht : sc.tape L st cur b = .inl ⟨M, (fit M cur).1⟩ :: sc.tape L st (fit M cur).2.1 b := by
      conv_lhs => rw [fit_ok hok.2, Script.tape_cons]
    rw [ht]
    exact ⟨hok.1, PlaysT.send _ hp⟩
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _, _ => nomatch x
  | @Game.coin _ _ _ _ _, _ :: _, .inr x, _, _, _, _, _, h => by simp [walk] at h
  | @Game.coin _ C _ _ k, n :: L, .inl x, hinh, st, cur, ok, b, h => by
    simp only [walk] at h ⊢
    obtain ⟨hok, hp⟩ := walk_playsT sc (k (x.1.1 b.1)) (x.2 _) (hinh.coin_k _) _ _ _ b.2 h
    simp only [Bool.and_eq_true, List.isEmpty_iff, decide_eq_true_eq] at hok
    obtain ⟨⟨hok, hcur⟩, hcm⟩ := hok
    subst hcur
    exact ⟨hok, PlaysT.coin' (congrArg Sum.inr hcm) hp⟩

open Classical in
/-- **A run on the script's tape is the play, fitting throughout**, when the tape's coins are the ones the game
reads from the bits: the play ends where the run ends, with the script in its final state. -/
theorem playsT_walk (sc : Script St)
    (hcm : ∀ (st : St) (n : ℕ) (bits : Fin (128 * n) → Bool) (C : Type) (e : (Fin (128 * n) → Bool) ≃ C), std n C e →
      ∀ y : C, (sc.after st n bits).2.2 = ⟨C, y⟩ → y = e bits)
    (hstd : ∀ (st : St) (n : ℕ) (bits : Fin (128 * n) → Bool), ∃ (C : Type) (e : (Fin (128 * n) → Bool) ≃ C),
      std n C e ∧ ∃ y : C, (sc.after st n bits).2.2 = ⟨C, y⟩) :
    ∀ (g : Game α) {L : List ℕ} (x : Shape std L g) (hinh : AllInh g) (st : St) (cur : List Msg) (ok : Bool)
      (b : CoinBits L) (a : α), PlaysT g (sc.tape L st cur b) a →
        walk sc g x hinh st cur ok b = (a, sc.final L st b, ok)
  | .ret a, L, _, _, st, cur, ok, b, a', h => by
    obtain ⟨hT, rfl⟩ := h.ret_inv
    obtain ⟨rfl, rfl⟩ := sc.tape_eq_nil hT
    simp [walk, Script.final]
  | .send M k, L, x, hinh, st, cur, ok, b, a, h => by
    have := allInh_nonempty hinh
    cases cur with
    | nil =>
      cases L with
      | nil => cases h.nil_inv
      | cons n L =>
        obtain ⟨m, hm, -⟩ := PlaysT.send_inv (show PlaysT (.send M k) (.inr _ :: _) a from h)
        cases hm
    | cons hd q =>
      rw [Script.tape_cons] at h
      obtain ⟨m, hm, hp⟩ := h.send_inv
      obtain rfl := Sum.inl.inj hm
      have e : walk sc (.send M k) x hinh st (⟨M, m⟩ :: q) ok b =
          walk sc (k m) ((show ∀ m, Shape std L (k m) from x) m) (hinh.send_k m) st q (ok && true) b :=
        congrArg (fun r : M × List Msg × Bool => walk sc (k r.1) ((show ∀ m, Shape std L (k m) from x) r.1)
          (hinh.send_k r.1) st r.2.1 (ok && r.2.2) b) (fit_same M m q)
      rw [e, Bool.and_true]
      exact playsT_walk sc hcm hstd (k m) (x _) (hinh.send_k _) st q ok b a hp
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _, _, _ => nomatch x
  | @Game.coin _ C _ _ k, n :: L, .inr x, hinh, st, cur, ok, b, a, h => by
    cases cur with
    | cons hd q =>
      obtain ⟨y, hy, -⟩ := PlaysT.coin_inv (show PlaysT (Game.coin C k) (.inl hd :: _) a from h)
      cases hy
    | nil =>
      obtain ⟨y, hy, -⟩ := PlaysT.coin_inv (show PlaysT (Game.coin C k) (.inr _ :: _) a from h)
      obtain ⟨C', e', hs, y', hy'⟩ := hstd st n b.1
      obtain ⟨rfl, -⟩ := Sigma.mk.inj ((Sum.inr.inj hy).symm.trans hy')
      exact absurd hs (x.1.down e')
  | @Game.coin _ C _ _ k, n :: L, .inl x, hinh, st, cur, ok, b, a, h => by
    cases cur with
    | cons hd q =>
      obtain ⟨y, hy, -⟩ := PlaysT.coin_inv (show PlaysT (Game.coin C k) (.inl hd :: _) a from h)
      cases hy
    | nil =>
      obtain ⟨y, hy, hp⟩ := PlaysT.coin_inv (show PlaysT (Game.coin C k) (.inr _ :: _) a from h)
      have hcy := Sum.inr.inj hy
      obtain rfl := hcm st n b.1 C x.1.1 x.1.2 y hcy
      simp only [walk, List.isEmpty_nil, Bool.and_true, hcy, decide_true, Script.final]
      exact playsT_walk sc hcm hstd (k _) (x.2 _) (hinh.coin_k _) _ _ ok b.2 a hp

/-- A game runs on a tape to one output. -/
theorem PlaysT.unique : ∀ {g : Game α} {ts : List Step} {a a' : α}, PlaysT g ts a → PlaysT g ts a' → a = a'
  | _, _, _, _, .ret _, h' => h'.ret_inv.2.symm
  | _, _, _, _, .send _ h, h' => PlaysT.unique h h'.send_msg
  | _, _, _, _, .coin _ h, h' => PlaysT.unique h h'.coin_val

open Classical in
/-- The output of `g` on a tape, if it runs on it. -/
noncomputable def runOn (g : Game α) (ts : List Step) : Option α :=
  if h : ∃ a, PlaysT g ts a then some (Classical.choose h) else none

theorem runOn_eq {g : Game α} {ts : List Step} {a : α} (h : PlaysT g ts a) : runOn g ts = some a := by
  unfold runOn
  rw [dite_eq_left ⟨a, h⟩]
  exact congrArg some (PlaysT.unique (Classical.choose_spec ⟨a, h⟩) h)

theorem runOn_some {g : Game α} {ts : List Step} {a : α} (h : runOn g ts = some a) : PlaysT g ts a := by
  unfold runOn at h
  split at h
  · rename_i hex
    obtain rfl := Option.some.inj h
    exact Classical.choose_spec hex
  · cases h

/-! ## The first game to its end, then the second, is a play of the two run concurrently -/

section Sequential

variable {γ : Type}

/-- A play of a game is a play of an equal game. -/
def Play.cast {g g' : Game α} {Ω : Type} (h : g = g') (P : Play g Ω) : Play g' Ω := h ▸ P

@[simp] theorem Play.out_cast {g g' : Game α} {Ω : Type} (h : g = g') (P : Play g Ω) (ω : Ω) :
    (P.cast h).out ω = P.out ω := by
  subst h
  rfl

/-- Advancing the first of two concurrent games while the second has not ended. -/
def Play.adv {adv : Game β → Game (α × β)} {fin : β → Game (α × β)} (K : α × β → Game γ) :
    ∀ (g₂ : Game β), (∀ b, g₂ ≠ .ret b) → {Ω : Type} → Play ((adv g₂).bind K) Ω →
      Play ((Game.interleaveWith adv fin g₂).bind K) Ω
  | .ret b, h, _, _ => absurd rfl (h b)
  | .send M k, _, _, P =>
    Play.send (k := fun first : Bool => (if first then adv (.send M k) else
      .send M fun m => Game.interleaveWith adv fin (k m)).bind K) true P
  | @Game.coin _ C iF iN k, _, _, P =>
    Play.send (k := fun first : Bool => (if first then adv (@Game.coin _ C iF iN k) else
      @Game.coin _ C iF iN fun c => Game.interleaveWith adv fin (k c)).bind K) true P

theorem Play.out_adv {adv : Game β → Game (α × β)} {fin : β → Game (α × β)} (K : α × β → Game γ) :
    ∀ (g₂ : Game β) (h : ∀ b, g₂ ≠ .ret b) {Ω : Type} (P : Play ((adv g₂).bind K) Ω) (ω : Ω),
      (Play.adv (fin := fin) K g₂ h P).out ω = P.out ω
  | .ret b, h, _, _, _ => absurd rfl (h b)
  | .send _ _, _, _, _, _ => rfl
  | @Game.coin _ _ _ _ _, _, _, _, _ => rfl

/-- **The play that runs the first game to its end and then the second**, as a play of the two run concurrently:
the prover always advances the first. -/
def Play.seqL (K : α × β → Game γ) : ∀ (g₀ : Game α) (g₁ : Game β), (∀ b, g₁ ≠ .ret b) → {Ω : Type} →
    Play (g₀.bind fun a => (g₁.map fun b => (a, b)).bind K) Ω → Play ((Game.interleave g₀ g₁).bind K) Ω
  | .ret _, _, _, _, P => P
  | .send M k, g₁, hne, _, P =>
    Play.adv (adv := fun g₂ => .send M fun m => Game.interleave (k m) g₂)
      (fin := fun b => (Game.send M k).map fun a => (a, b)) K g₁ hne
      (Play.send (k := fun m => (Game.interleave (k m) g₁).bind K) P.strategy.1
        (Play.seqL K (k P.strategy.1) g₁ hne ⟨P.strategy.2, P.draws⟩))
  | @Game.coin _ C iF iN k, g₁, hne, Ω, P =>
    let d : (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') ×
      ((c : C) → Draws ((k c).bind fun a => (g₁.map fun b => (a, b)).bind K) (P.strategy c) Ω') := P.draws
    haveI := d.2.1
    Play.adv (adv := fun g₂ => @Game.coin _ C iF iN fun c => Game.interleave (k c) g₂)
      (fin := fun b => (@Game.coin _ C iF iN k).map fun a => (a, b)) K g₁ hne
      (Play.coin (k := fun c => (Game.interleave (k c) g₁).bind K) d.2.2.1
        fun c => Play.seqL K (k c) g₁ hne ⟨P.strategy c, d.2.2.2 c⟩)

theorem Play.out_seqL (K : α × β → Game γ) : ∀ (g₀ : Game α) (g₁ : Game β) (hne : ∀ b, g₁ ≠ .ret b) {Ω : Type}
    (P : Play (g₀.bind fun a => (g₁.map fun b => (a, b)).bind K) Ω) (ω : Ω),
    (Play.seqL K g₀ g₁ hne P).out ω = P.out ω
  | .ret _, _, _, _, _, _ => rfl
  | .send M k, g₁, hne, _, P, ω => by
    refine (Play.out_adv K g₁ hne _ ω).trans ?_
    exact Play.out_seqL K (k P.strategy.1) g₁ hne ⟨P.strategy.2, P.draws⟩ ω
  | @Game.coin _ C iF iN k, g₁, hne, Ω, P, ω => by
    obtain ⟨s, Ω', iF', e, rest⟩ := P
    refine (Play.out_adv K g₁ hne _ ω).trans ?_
    exact Play.out_seqL K (k (e ω).1) g₁ hne ⟨s (e ω).1, rest (e ω).1⟩ (e ω).2

/-- A play of `g` followed by `K ∘ f` is a play of `g.map f` followed by `K`. -/
theorem map_bind (f : α → β) (K : β → Game γ) : ∀ g : Game α, (g.map f).bind K = g.bind fun a => K (f a)
  | .ret _ => rfl
  | .send M k => congrArg (Game.send M) (funext fun m => map_bind f K (k m))
  | @Game.coin _ C iF iN k => congrArg (@Game.coin _ C iF iN) (funext fun c => map_bind f K (k c))

end Sequential

end FlockArgument
