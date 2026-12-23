import Proofs.Flock.Argument.Run.Coins

/-!
# The coins a game draws, whatever it is sent

A public-coin game with a fixed schedule draws the same coins in the same order on every path: which coin
comes next does not depend on the prover's messages. `Exact L g` says so for `g` and a list `L` of coin
counts: every path of `g` draws exactly the coins of `L`, in order, the `n` coins of an entry read from
`128·n` bits through a bijection the shape holds and `std` admits. `Shape L g` allows a path to end before
`L` does (a verifier that stops early leaves coins undrawn), and to leave `L` at a coin whose type no standard reading
of `L`'s next entry gives (`Shape.skip`): the path is then a play over what is left of `L`'s coins, read any way, and
no run on a tape of `L`'s coins reaches it (`playsT_walk`). The masked repetition, which still draws its inner
proof's coins after a refused opening, leaves `L` so.

* `Exact.pure`, `Exact.recv`, `Exact.draw`, `Exact.bind`: the shape of a game built from these.
* `CoinBits L`: the bits of the coins of `L`, as one finite type: what a play through `g` draws
  (`follow`, `Run/Follow.lean`).
* `Play g Ω`: a strategy of `g` with `Ω` read as the coins of its play (`Draws`).
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Game

variable {α β : Type}

/-- **Every path of `g` draws exactly the coins of `L`**, each entry's coins read from its bits by a bijection
that `std` admits for the entry and the coin's type. -/
def Exact (std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop) : List ℕ → Game α → Type
  | L, .ret _ => PLift (L = [])
  | L, .send _ k => ∀ m, Exact std L (k m)
  | [], @Game.coin _ _ _ _ _ => PEmpty
  | n :: L, @Game.coin _ C _ _ k => {e : (Fin (128 * n) → Bool) ≃ C // std n C e} × ∀ c, Exact std L (k c)

/-- **The bits of the coins of `L`.** -/
def CoinBits : List ℕ → Type
  | [] => Unit
  | n :: L => (Fin (128 * n) → Bool) × CoinBits L

instance CoinBits.instFintype : (L : List ℕ) → Fintype (CoinBits L)
  | [] => inferInstanceAs (Fintype Unit)
  | n :: L => haveI := CoinBits.instFintype L; inferInstanceAs (Fintype ((Fin (128 * n) → Bool) × CoinBits L))

instance CoinBits.instNonempty : (L : List ℕ) → Nonempty (CoinBits L)
  | [] => ⟨()⟩
  | _ :: L => let ⟨x⟩ := CoinBits.instNonempty L; ⟨(fun _ => false, x)⟩

/-- **A strategy of `g` with `Ω` as the coins of its play.** -/
structure Play (g : Game α) (Ω : Type) where
  strategy : Strategy g
  draws : Draws g strategy Ω

/-- **Every path of `g` draws a prefix of the coins of `L`**, or leaves `L` at a coin of a type that no standard
reading of `L`'s next entry gives, and is then any play over the rest of `L`'s coins. -/
def Shape (std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop) : List ℕ → Game α → Type 1
  | _, .ret _ => PUnit
  | L, .send _ k => ∀ m, Shape std L (k m)
  | [], @Game.coin _ _ _ _ _ => PEmpty
  | n :: L, @Game.coin _ C iF iN k => ({e : (Fin (128 * n) → Bool) ≃ C // std n C e} × ∀ c, Shape std L (k c)) ⊕
      (PLift (∀ e, ¬ std n C e) × Play (@Game.coin _ C iF iN k) (CoinBits L))

variable {std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop}

def Exact.pure (a : α) : Exact std [] (Pure.pure a : Game α) := ⟨rfl⟩

def Exact.recv (M : Type) : Exact std [] (Game.recv M) := fun _ => ⟨rfl⟩

def Exact.draw {C : Type} [Fintype C] [Nonempty C] {n : ℕ} (e : (Fin (128 * n) → Bool) ≃ C) (he : std n C e) :
    Exact std [n] (Game.draw C) := ⟨⟨e, he⟩, fun _ => ⟨rfl⟩⟩

/-- The coins of a game followed by another are the first's, then the second's. -/
def Exact.bind {L₂ : List ℕ} {f : α → Game β} : ∀ {g : Game α} {L₁ : List ℕ}, Exact std L₁ g →
    (∀ a, Exact std L₂ (f a)) → Exact std (L₁ ++ L₂) (g >>= f)
  | .ret a, _, h, hf => by cases h.down; exact hf a
  | .send _ _, _, h, hf => fun m => Exact.bind (h m) hf
  | @Game.coin _ _ _ _ _, [], h, _ => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h, hf => ⟨h.1, fun c => Exact.bind (h.2 c) hf⟩

/-- A game that draws exactly `L` draws a prefix of `L` followed by anything. -/
def Exact.shape (L' : List ℕ) : ∀ {g : Game α} {L : List ℕ}, Exact std L g → Shape std (L ++ L') g
  | .ret _, _, _ => PUnit.unit
  | .send _ _, _, h => fun m => Exact.shape L' (h m)
  | @Game.coin _ _ _ _ _, [], h => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h => .inl ⟨h.1, fun c => Exact.shape L' (h.2 c)⟩

/-- A game that draws exactly `L₁` and continues within `L₂` stays within `L₁ ++ L₂`. -/
def Shape.bind {L₂ : List ℕ} {f : α → Game β} : ∀ {g : Game α} {L₁ : List ℕ}, Exact std L₁ g →
    (∀ a, Shape std L₂ (f a)) → Shape std (L₁ ++ L₂) (g >>= f)
  | .ret a, _, h, hf => by cases h.down; exact hf a
  | .send _ _, _, h, hf => fun m => Shape.bind (h m) hf
  | @Game.coin _ _ _ _ _, [], h, _ => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h, hf => .inl ⟨h.1, fun c => Shape.bind (h.2 c) hf⟩

/-- **A game leaves `L` at a coin no standard reading of `L`'s next entry gives**, its path then the play `P` over
the rest of `L`'s coins. -/
def Shape.skip {C : Type} [Fintype C] [Nonempty C] {k : C → Game α} {n : ℕ} {L : List ℕ}
    (hno : ∀ e, ¬ std n C e) (P : Play (Game.coin C k) (CoinBits L)) : Shape std (n :: L) (Game.coin C k) :=
  .inr ⟨⟨hno⟩, P⟩

/-- **A shape that never leaves `L`**: every coin node on every path reads its entry the standard way. Such a shape
holds exactly the data of a prefix shape with no skip. -/
def Shape.NoSkip : (g : Game α) → {L : List ℕ} → Shape std L g → Prop
  | .ret _, _, _ => True
  | .send _ k, _, x => ∀ m, Shape.NoSkip (k m) (x m)
  | @Game.coin _ _ _ _ _, [], _ => True
  | @Game.coin _ _ _ _ k, _ :: _, .inl x => ∀ c, Shape.NoSkip (k c) (x.2 c)
  | @Game.coin _ _ _ _ _, _ :: _, .inr _ => False

theorem Exact.shape_noSkip (L' : List ℕ) : ∀ (g : Game α) {L : List ℕ} (h : Exact std L g),
    Shape.NoSkip g (Exact.shape L' h)
  | .ret _, _, _ => trivial
  | .send _ k, _, h => fun m => Exact.shape_noSkip L' (k m) (h m)
  | @Game.coin _ _ _ _ _, [], h => nomatch h
  | @Game.coin _ _ _ _ k, _ :: _, h => fun c => Exact.shape_noSkip L' (k c) (h.2 c)

theorem Shape.bind_noSkip {L₂ : List ℕ} {f : α → Game β} : ∀ (g : Game α) {L₁ : List ℕ} (h : Exact std L₁ g)
    (hf : ∀ a, Shape std L₂ (f a)), (∀ a, Shape.NoSkip (f a) (hf a)) → Shape.NoSkip (g >>= f) (Shape.bind h hf)
  | .ret a, _, h, _, hn => by cases h.down; exact hn a
  | .send _ k, _, h, hf, hn => fun m => Shape.bind_noSkip (k m) (h m) hf hn
  | @Game.coin _ _ _ _ _, [], h, _, _ => nomatch h
  | @Game.coin _ _ _ _ k, _ :: _, h, hf, hn => fun c => Shape.bind_noSkip (k c) (h.2 c) hf hn

end FlockArgument
