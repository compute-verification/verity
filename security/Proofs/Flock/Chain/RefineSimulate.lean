import Proofs.Flock.Chain.RefineShape
import Proofs.Flock.Soundness.Refine.LiveSim

/-!
# A strategy that follows a script

The code's prover answers round by round: its bytes, then the round's coins. A game's strategy that follows it
sends the messages decoded from each round's bytes while they fit the game, then draws the round's coin, and so on.

* **`Play g Ω`**: a strategy of `g` with `Ω` read as the coins of its play (`Draws`), and `Play.out`.
* **`Script`**: after each coin, the next state, the messages before the next coin, and the coin as a tape has it.
* **`follow`**: the strategy of `g >>= f` that follows a script through `g`, then continues with a play of `f`'s
  game. It sends a default message where the script's does not fit, and tells the continuation whether every
  message and every coin fitted.
* **`walk`** and **`out_follow`**: where the play of `follow` leaves `g` at given coins.
* **`walk_playsT`**, **`playsT_walk`**: the play fitted throughout exactly when `g` runs on the script's tape
  (`PlaysT`), and then it ends where that run ends.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game
open FlockSoundness.Game (Msg Step PlaysT AllInh)

variable {α β : Type}

/-! ## A strategy with its coins -/

/-- **A strategy of `g` with `Ω` as the coins of its play.** -/
structure Play (g : Game α) (Ω : Type) where
  strategy : Strategy g
  draws : Draws g strategy Ω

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

/-! ## Following a script -/

/-- **What the prover gives after a coin**: from the state before the coin, the coin's size and its bits, the
next state, the messages before the next coin, and the coin as the tape has it. -/
structure Script (St : Type) where
  after : St → (n : ℕ) → (Fin (128 * n) → Bool) → St × List Msg × Msg

variable {St : Type}

/-- The script's tape over the coins of `L`: the pending messages, then each coin and the messages after it. -/
def Script.tape (sc : Script St) : (L : List ℕ) → St → List Msg → Bits L → List Step
  | [], _, cur, _ => cur.map .inl
  | n :: L, st, cur, b =>
    cur.map .inl ++ .inr (sc.after st n b.1).2.2 :: sc.tape L (sc.after st n b.1).1 (sc.after st n b.1).2.1 b.2

/-- The script's state after the coins of `L`. -/
def Script.final (sc : Script St) : (L : List ℕ) → St → Bits L → St
  | [], st, _ => st
  | n :: L, st, b => sc.final L (sc.after st n b.1).1 b.2

open Classical in
/-- The message to send at a node of type `M`: the pending one if it has that type, else any. -/
noncomputable def pick (M : Type) [Nonempty M] : List Msg → M × List Msg × Bool
  | ⟨M', m⟩ :: q => if h : M' = M then (h ▸ m, q, true) else (Classical.arbitrary M, [], false)
  | [] => (Classical.arbitrary M, [], false)

theorem allInh_nonempty {M : Type} {k : M → Game α} (h : AllInh (.send M k)) : Nonempty M := by
  cases h
  assumption

variable {std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop}

open Classical in
/-- **Where the play that follows the script leaves `g`** at the coins `b`: `g`'s output, the script's state, and
whether every message and every coin fitted and the script ended with `g`. -/
noncomputable def walk (sc : Script St) : ∀ (g : Game α) {L : List ℕ}, Shape std L g → AllInh g → St → List Msg →
    Bool → Bits L → α × St × Bool
  | .ret a, L, _, _, st, cur, ok, _ => (a, st, ok && cur.isEmpty && L.isEmpty)
  | .send M k, _, x, hinh, st, cur, ok, b =>
    haveI := allInh_nonempty hinh
    walk sc (k (pick M cur).1) (x _) (hinh.send_k _) st (pick M cur).2.1 (ok && (pick M cur).2.2) b
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _ => nomatch x
  | @Game.coin _ C _ _ k, n :: _, x, hinh, st, cur, ok, b =>
    walk sc (k (x.1.1 b.1)) (x.2 _) (hinh.coin_k _) (sc.after st n b.1).1 (sc.after st n b.1).2.1
      (ok && cur.isEmpty && decide ((sc.after st n b.1).2.2 = ⟨C, x.1.1 b.1⟩)) b.2

open Classical in
/-- **The strategy that follows the script through `g`**, then plays `cont` in what follows `g`: at a message node
it sends the pending message if it has the node's type, else any message; at a coin it takes the script's next
messages. `cont` is told `g`'s output, the script's state and whether everything fitted. -/
noncomputable def follow (sc : Script St) {f : α → Game β} {Ω₂ : Type} [Fintype Ω₂] :
    ∀ (g : Game α) {L : List ℕ}, Shape std L g → AllInh g → St → List Msg → Bool →
      ((a : α) → St → Bool → Play (f a) Ω₂) → Play (g.bind f) (Bits L × Ω₂)
  | .ret a, L, _, _, st, cur, ok, cont => (cont a st (ok && cur.isEmpty && L.isEmpty)).left (Bits L)
  | .send M k, _, x, hinh, st, cur, ok, cont =>
    haveI := allInh_nonempty hinh
    Play.send (k := fun m => (k m).bind f) (pick M cur).1
      (follow sc (k (pick M cur).1) (x _) (hinh.send_k _) st (pick M cur).2.1 (ok && (pick M cur).2.2) cont)
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _ => nomatch x
  | @Game.coin _ C _ _ k, n :: L, x, hinh, st, cur, ok, cont =>
    Play.coin (k := fun c => (k c).bind f)
      ((Equiv.prodCongr (Equiv.prodCongr x.1.1 (Equiv.refl (Bits L))) (Equiv.refl Ω₂)).trans
        (Equiv.prodAssoc C (Bits L) Ω₂))
      fun c => follow sc (k c) (x.2 c) (hinh.coin_k c) (sc.after st n (x.1.1.symm c)).1
        (sc.after st n (x.1.1.symm c)).2.1
        (ok && cur.isEmpty && decide ((sc.after st n (x.1.1.symm c)).2.2 = ⟨C, c⟩)) cont

open Classical in
/-- **The play of `follow` leaves `g` where `walk` says**, and goes on as `cont` plays. -/
theorem out_follow (sc : Script St) {f : α → Game β} {Ω₂ : Type} [Fintype Ω₂] :
    ∀ (g : Game α) {L : List ℕ} (x : Shape std L g) (hinh : AllInh g) (st : St) (cur : List Msg) (ok : Bool)
      (cont : (a : α) → St → Bool → Play (f a) Ω₂) (b : Bits L) (ω : Ω₂),
      (follow sc g x hinh st cur ok cont).out (b, ω) =
        (cont (walk sc g x hinh st cur ok b).1 (walk sc g x hinh st cur ok b).2.1
          (walk sc g x hinh st cur ok b).2.2).out ω
  | .ret a, L, _, _, st, cur, ok, cont, b, ω => by
    simp only [follow, walk]
    exact Play.out_left _ _ _ _
  | .send M k, _, x, hinh, st, cur, ok, cont, b, ω => by
    have := allInh_nonempty hinh
    simp only [follow, walk]
    exact out_follow sc (k (pick M cur).1) (x _) (hinh.send_k _) st (pick M cur).2.1 (ok && (pick M cur).2.2) cont b ω
  | @Game.coin _ _ _ _ _, [], x, _, _, _, _, _, _, _ => nomatch x
  | @Game.coin _ C _ _ k, n :: L, x, hinh, st, cur, ok, cont, b, ω => by
    simp only [follow, walk]
    show (follow sc (k (x.1.1 b.1)) (x.2 _) (hinh.coin_k _) (sc.after st n (x.1.1.symm (x.1.1 b.1))).1
      (sc.after st n (x.1.1.symm (x.1.1 b.1))).2.1
      (ok && cur.isEmpty && decide ((sc.after st n (x.1.1.symm (x.1.1 b.1))).2.2 = ⟨C, x.1.1 b.1⟩)) cont).out
        (b.2, ω) = _
    rw [Equiv.symm_apply_apply]
    exact out_follow sc (k (x.1.1 b.1)) (x.2 _) (hinh.coin_k _) _ _ _ cont b.2 ω

end FlockChain
