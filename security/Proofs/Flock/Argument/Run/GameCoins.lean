import Proofs.Core.Game.Tapes
import Definitions.Core.Uniform

/-!
# The coins a game draws

`Draws g s Ω` reads the uniform coins `Ω` of a run as the coins the strategy `s` meets in the game `g`; `Ω` may hold
more than the play reads. `Draws.pr_out`: a uniform point of `Ω` gives the play's distribution.

`Exact std L g`: every path of `g` draws exactly the coins of `L`, in order, an entry `n` read from `128·n` bits.
`Shape std L g` also allows a path to stop early, or to leave `L` at a coin of a type its next entry never gives, as the
masked repetition does after a refused opening.
-/

namespace FlockArgument

open Verity Verity.Game

variable {α β : Type}

/-- `Ω` as the coins of the play of `s`: at each coin reached, what is left of `Ω` splits into the coin's value and the
rest. -/
def Draws : (g : Game α) → Strategy g → Type → Type 1
  | .ret _, _, _ => PUnit
  | .send _ k, s, Ω => Draws (k s.1) s.2 Ω
  | @Game.coin _ C _ _ k, s, Ω => (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω')

/-- The play's output at a point of `Ω`. -/
def Draws.out : (g : Game α) → (s : Strategy g) → {Ω : Type} → Draws g s Ω → Ω → α
  | .ret a, _, _, _, _ => a
  | .send _ k, s, _, d, ω => Draws.out (k s.1) s.2 d ω
  | @Game.coin _ C _ _ k, s, Ω, d, ω =>
    let d' : (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω') := d
    Draws.out (k (d'.2.2.1 ω).1) (s (d'.2.2.1 ω).1) (d'.2.2.2 (d'.2.2.1 ω).1) (d'.2.2.1 ω).2

/-- The mean of `f` of the output over a uniform point of `Ω` is the play's expectation. -/
theorem Draws.expect_out (f : α → ℝ) : ∀ (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (d : Draws g s Ω), Claims.Ex (fun ω => f (Draws.out g s d ω)) = expect f g s
  | .ret a, _, Ω, _, _, _ => by
      simp [Draws.out, expect, Claims.Ex]
  | .send _ k, s, _, _, _, d => Draws.expect_out f (k s.1) s.2 d
  | @Game.coin _ C iF _ k, s, Ω, _, hΩ, d => by
      obtain ⟨Ω', iF', e, rest⟩ := d
      have : Nonempty Ω' := hΩ.map fun ω => (e ω).2
      show Claims.Ex (fun ω => f (Draws.out (k (e ω).1) (s (e ω).1) (rest (e ω).1) (e ω).2)) =
        (∑ c : C, expect f (k c) (s c)) / Fintype.card C
      rw [Claims.Bridge.Ex_equiv e fun x : C × Ω' => f (Draws.out (k x.1) (s x.1) (rest x.1) x.2), Claims.Ex_prod]
      simp only [Draws.expect_out f (k _) (s _) (rest _)]
      rfl

open Classical in
/-- The probability of an event of the output over a uniform point of `Ω` is the play's. -/
theorem Draws.pr_out (p : α → Prop) (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (d : Draws g s Ω) : Claims.Pr (fun ω => p (Draws.out g s d ω)) = (prob p g s).toReal := by
  rw [prob_toReal, ← Draws.expect_out (ind p) g s d]
  exact (Claims.Ex_ind fun ω => p (Draws.out g s d ω)).symm

/-- Every path of `g` draws exactly the coins of `L`, each read from its bits by a bijection `std` admits. -/
def Exact (std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop) : List ℕ → Game α → Type
  | L, .ret _ => PLift (L = [])
  | L, .send _ k => ∀ m, Exact std L (k m)
  | [], @Game.coin _ _ _ _ _ => PEmpty
  | n :: L, @Game.coin _ C _ _ k => {e : (Fin (128 * n) → Bool) ≃ C // std n C e} × ∀ c, Exact std L (k c)

/-- The bits of the coins of `L`. -/
def CoinBits : List ℕ → Type
  | [] => Unit
  | n :: L => (Fin (128 * n) → Bool) × CoinBits L

instance CoinBits.instFintype : (L : List ℕ) → Fintype (CoinBits L)
  | [] => inferInstanceAs (Fintype Unit)
  | n :: L => haveI := CoinBits.instFintype L; inferInstanceAs (Fintype ((Fin (128 * n) → Bool) × CoinBits L))

instance CoinBits.instNonempty : (L : List ℕ) → Nonempty (CoinBits L)
  | [] => ⟨()⟩
  | _ :: L => let ⟨x⟩ := CoinBits.instNonempty L; ⟨(fun _ => false, x)⟩

/-- A strategy of `g` with `Ω` as the coins of its play. -/
structure Play (g : Game α) (Ω : Type) where
  strategy : Strategy g
  draws : Draws g strategy Ω

def Play.out {g : Game α} {Ω : Type} (P : Play g Ω) (ω : Ω) : α := Draws.out g P.strategy P.draws ω

def Play.ret (a : α) (Ω : Type) : Play (.ret a) Ω := ⟨PUnit.unit, PUnit.unit⟩

def Play.send {M : Type} {k : M → Game α} {Ω : Type} (m : M) (P : Play (k m) Ω) : Play (.send M k) Ω :=
  ⟨⟨m, P.strategy⟩, P.draws⟩

def Play.coin {C : Type} [Fintype C] [Nonempty C] {k : C → Game α} {Ω Ω' : Type} [Fintype Ω'] (e : Ω ≃ C × Ω')
    (P : (c : C) → Play (k c) Ω') : Play (.coin C k) Ω :=
  ⟨fun c => (P c).strategy, ⟨Ω', inferInstance, e, fun c => (P c).draws⟩⟩

/-- Every path of `g` draws a prefix of the coins of `L`, or leaves `L` at a coin of a type that no standard reading of
the next entry gives, and is then any play over the rest of `L`'s coins. -/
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

def Exact.shape (L' : List ℕ) : ∀ {g : Game α} {L : List ℕ}, Exact std L g → Shape std (L ++ L') g
  | .ret _, _, _ => PUnit.unit
  | .send _ _, _, h => fun m => Exact.shape L' (h m)
  | @Game.coin _ _ _ _ _, [], h => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h => .inl ⟨h.1, fun c => Exact.shape L' (h.2 c)⟩

def Shape.bind {L₂ : List ℕ} {f : α → Game β} : ∀ {g : Game α} {L₁ : List ℕ}, Exact std L₁ g →
    (∀ a, Shape std L₂ (f a)) → Shape std (L₁ ++ L₂) (g >>= f)
  | .ret a, _, h, hf => by cases h.down; exact hf a
  | .send _ _, _, h, hf => fun m => Shape.bind (h m) hf
  | @Game.coin _ _ _ _ _, [], h, _ => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h, hf => .inl ⟨h.1, fun c => Shape.bind (h.2 c) hf⟩

/-- The shape of a game that leaves `L` at its first coin and then plays `P`. -/
def Shape.skip {C : Type} [Fintype C] [Nonempty C] {k : C → Game α} {n : ℕ} {L : List ℕ}
    (hno : ∀ e, ¬ std n C e) (P : Play (Game.coin C k) (CoinBits L)) : Shape std (n :: L) (Game.coin C k) :=
  .inr ⟨⟨hno⟩, P⟩

/-- No path of the shape leaves `L`. -/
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
