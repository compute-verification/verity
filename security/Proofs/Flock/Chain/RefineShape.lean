import Proofs.Flock.Chain.RefineDraws

/-!
# The coins a game draws, whatever it is sent

A public-coin game with a fixed schedule draws the same coins in the same order on every path: which coin
comes next does not depend on the prover's messages. `Exact L g` says so for `g` and a list `L` of coin
counts: every path of `g` draws exactly the coins of `L`, in order, the `n` coins of an entry read from
`128·n` bits through a bijection the shape holds and `std` admits. `Shape L g` allows a path to end before `L` does (a
verifier that stops early leaves coins undrawn).

* `Exact.pure`, `Exact.recv`, `Exact.draw`, `Exact.bind`: the shape of a game built from these.
* `Bits L`: the bits of the coins of `L`, as one finite type.
* `CoinSpace Ω g`: `Ω` as the coins of every play of `g`, whatever the strategy; `CoinSpace.draws` is `Draws` for each.
  `Shape.coinSpace`, and `CoinSpace.bind`, `CoinSpace.interleave`: a game followed by another, and two run concurrently,
  read each its own coins.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game

variable {α β : Type}

/-- **Every path of `g` draws exactly the coins of `L`**, each entry's coins read from its bits by a bijection
that `std` admits for the entry and the coin's type. -/
def Exact (std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop) : List ℕ → Game α → Type
  | L, .ret _ => PLift (L = [])
  | L, .send _ k => ∀ m, Exact std L (k m)
  | [], @Game.coin _ _ _ _ _ => PEmpty
  | n :: L, @Game.coin _ C _ _ k => {e : (Fin (128 * n) → Bool) ≃ C // std n C e} × ∀ c, Exact std L (k c)

/-- **Every path of `g` draws a prefix of the coins of `L`.** -/
def Shape (std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop) : List ℕ → Game α → Type
  | _, .ret _ => PUnit
  | L, .send _ k => ∀ m, Shape std L (k m)
  | [], @Game.coin _ _ _ _ _ => PEmpty
  | n :: L, @Game.coin _ C _ _ k => {e : (Fin (128 * n) → Bool) ≃ C // std n C e} × ∀ c, Shape std L (k c)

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
  | @Game.coin _ _ _ _ _, _ :: _, h => ⟨h.1, fun c => Exact.shape L' (h.2 c)⟩

/-- A game that draws exactly `L₁` and continues within `L₂` stays within `L₁ ++ L₂`. -/
def Shape.bind {L₂ : List ℕ} {f : α → Game β} : ∀ {g : Game α} {L₁ : List ℕ}, Exact std L₁ g →
    (∀ a, Shape std L₂ (f a)) → Shape std (L₁ ++ L₂) (g >>= f)
  | .ret a, _, h, hf => by cases h.down; exact hf a
  | .send _ _, _, h, hf => fun m => Shape.bind (h m) hf
  | @Game.coin _ _ _ _ _, [], h, _ => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h, hf => ⟨h.1, fun c => Shape.bind (h.2 c) hf⟩

/-- **The bits of the coins of `L`.** -/
def Bits : List ℕ → Type
  | [] => Unit
  | n :: L => (Fin (128 * n) → Bool) × Bits L

instance Bits.instFintype : (L : List ℕ) → Fintype (Bits L)
  | [] => inferInstanceAs (Fintype Unit)
  | n :: L => haveI := Bits.instFintype L; inferInstanceAs (Fintype ((Fin (128 * n) → Bool) × Bits L))

instance Bits.instNonempty : (L : List ℕ) → Nonempty (Bits L)
  | [] => ⟨()⟩
  | _ :: L => let ⟨x⟩ := Bits.instNonempty L; ⟨(fun _ => false, x)⟩

/-! ## Reading a finite type as a game's coins, for every strategy -/

/-- **`Ω` as the coins of every play of `g`**: at each coin, on every path, a splitting of what is left of `Ω`
into the coin's value and the rest. `Draws` is this along one strategy's play. -/
def CoinSpace : Type → Game α → Type 1
  | _, .ret _ => PUnit
  | Ω, .send _ k => ∀ m, CoinSpace Ω (k m)
  | Ω, @Game.coin _ C _ _ k => (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → CoinSpace Ω' (k c))

def CoinSpace.draws : ∀ {g : Game α} {Ω : Type}, CoinSpace Ω g → (s : Strategy g) → Draws g s Ω
  | .ret _, _, _, _ => PUnit.unit
  | .send _ _, _, h, s => CoinSpace.draws (h s.1) s.2
  | @Game.coin _ _ _ _ _, _, h, s => ⟨h.1, h.2.1, h.2.2.1, fun c => CoinSpace.draws (h.2.2.2 c) (s c)⟩

/-- A game of shape `L` reads `Bits L`. -/
def Shape.coinSpace : ∀ {g : Game α} {L : List ℕ}, Shape std L g → CoinSpace (Bits L) g
  | .ret _, _, _ => PUnit.unit
  | .send _ _, _, h => fun m => Shape.coinSpace (h m)
  | @Game.coin _ _ _ _ _, [], h => nomatch h
  | @Game.coin _ _ _ _ _, _ :: L, h =>
    ⟨Bits L, inferInstance, Equiv.prodCongr h.1.1 (Equiv.refl _), fun c => Shape.coinSpace (h.2 c)⟩

/-- Read through a bijection. -/
def CoinSpace.congr {Ω Ω₀ : Type} (e : Ω₀ ≃ Ω) : ∀ {g : Game α}, CoinSpace Ω g → CoinSpace Ω₀ g
  | .ret _, _ => PUnit.unit
  | .send _ _, h => fun m => CoinSpace.congr e (h m)
  | @Game.coin _ _ _ _ _, h => ⟨h.1, h.2.1, e.trans h.2.2.1, h.2.2.2⟩

/-- Coins beside the ones a game reads are left over. -/
def CoinSpace.left (X : Type) [Fintype X] : ∀ {g : Game α} {Ω : Type}, CoinSpace Ω g → CoinSpace (X × Ω) g
  | .ret _, _, _ => PUnit.unit
  | .send _ _, _, h => fun m => CoinSpace.left X (h m)
  | @Game.coin _ C _ _ _, _, h =>
    haveI := h.2.1
    ⟨X × h.1, inferInstance,
      (Equiv.prodCongr (Equiv.refl X) h.2.2.1).trans
        ((Equiv.prodAssoc X C h.1).symm.trans ((Equiv.prodCongr (Equiv.prodComm X C) (Equiv.refl h.1)).trans
          (Equiv.prodAssoc C X h.1))),
      fun c => CoinSpace.left X (h.2.2.2 c)⟩

def CoinSpace.right (X : Type) [Fintype X] {g : Game α} {Ω : Type} (h : CoinSpace Ω g) : CoinSpace (Ω × X) g :=
  (CoinSpace.left X h).congr (Equiv.prodComm Ω X)

/-- A game followed by another reads the first's coins, then the second's. -/
def CoinSpace.bind {Ω₂ : Type} [Fintype Ω₂] {f : α → Game β} : ∀ {g : Game α} {Ω₁ : Type} [Fintype Ω₁], CoinSpace Ω₁ g →
    (∀ a, CoinSpace Ω₂ (f a)) → CoinSpace (Ω₁ × Ω₂) (g >>= f)
  | .ret a, Ω₁, _, _, hf => CoinSpace.left Ω₁ (hf a)
  | .send _ _, _, _, h, hf => fun m => CoinSpace.bind (h m) hf
  | @Game.coin _ C _ _ _, _, _, h, hf =>
    haveI := h.2.1
    ⟨h.1 × Ω₂, inferInstance, (Equiv.prodCongr h.2.2.1 (Equiv.refl Ω₂)).trans (Equiv.prodAssoc C h.1 Ω₂),
      fun c => CoinSpace.bind (h.2.2.2 c) hf⟩

def CoinSpace.map (f : α → β) {g : Game α} {Ω : Type} [Fintype Ω] (h : CoinSpace Ω g) : CoinSpace Ω (g.map f) :=
  (CoinSpace.bind (Ω₂ := Unit) (f := fun a => Game.ret (f a)) h fun _ => PUnit.unit).congr (Equiv.prodPUnit Ω).symm

section Interleave

variable {Ω₁ : Type} [Fintype Ω₁]

/-- The second game's steps of a concurrent run, the first game's coins `Ω₁` beside its own. -/
def CoinSpace.interleaveWith {adv : Game β → Game (α × β)} {fin : β → Game (α × β)}
    (hadv : ∀ {Ω₂ : Type} [Fintype Ω₂] (g₂ : Game β), CoinSpace Ω₂ g₂ → CoinSpace (Ω₁ × Ω₂) (adv g₂))
    (hfin : ∀ {Ω₂ : Type} [Fintype Ω₂] (b : β), CoinSpace (Ω₁ × Ω₂) (fin b)) :
    ∀ {g₂ : Game β} {Ω₂ : Type} [Fintype Ω₂], CoinSpace Ω₂ g₂ → CoinSpace (Ω₁ × Ω₂) (Game.interleaveWith adv fin g₂)
  | .ret b, _, _, _ => hfin b
  | .send M k, _, _, h => fun first => by
      cases first
      · exact fun m => CoinSpace.interleaveWith hadv hfin (h m)
      · exact hadv (.send M k) h
  | @Game.coin _ C iF iN k, Ω₂, _, h => fun first => by
      cases first
      · haveI := h.2.1
        exact ⟨Ω₁ × h.1, inferInstance,
          (Equiv.prodCongr (Equiv.refl Ω₁) h.2.2.1).trans
            ((Equiv.prodAssoc Ω₁ C h.1).symm.trans ((Equiv.prodCongr (Equiv.prodComm Ω₁ C) (Equiv.refl h.1)).trans
              (Equiv.prodAssoc C Ω₁ h.1))),
          fun c => CoinSpace.interleaveWith hadv hfin (h.2.2.2 c)⟩
      · exact hadv (@Game.coin _ C iF iN k) h

end Interleave

/-- **Two games run concurrently read each its own coins**, whichever the prover advances. -/
def CoinSpace.interleave : ∀ {g₁ : Game α} {Ω₁ : Type} [Fintype Ω₁], CoinSpace Ω₁ g₁ →
    ∀ {g₂ : Game β} {Ω₂ : Type} [Fintype Ω₂], CoinSpace Ω₂ g₂ → CoinSpace (Ω₁ × Ω₂) (Game.interleave g₁ g₂)
  | .ret a, Ω₁, _, _, _, _, _, h₂ => CoinSpace.left Ω₁ (CoinSpace.map (fun b => (a, b)) h₂)
  | .send M k, _, _, h₁, _, _, _, h₂ =>
    CoinSpace.interleaveWith (adv := fun g₂ => .send M fun m => Game.interleave (k m) g₂)
      (fin := fun b => (Game.send M k).map fun a => (a, b)) (fun _ r₂ m => CoinSpace.interleave (h₁ m) r₂)
      (fun {Ω₂} _ b => CoinSpace.right Ω₂ (CoinSpace.map (g := Game.send M k) (fun a => (a, b)) h₁)) h₂
  | @Game.coin _ C iF iN k, _, _, h₁, _, _, _, h₂ =>
    haveI := h₁.2.1
    CoinSpace.interleaveWith (adv := fun g₂ => @Game.coin _ C iF iN fun c => Game.interleave (k c) g₂)
      (fin := fun b => (@Game.coin _ C iF iN k).map fun a => (a, b))
      (fun {Ω₂} _ _ r₂ => ⟨h₁.1 × Ω₂, inferInstance,
        (Equiv.prodCongr h₁.2.2.1 (Equiv.refl Ω₂)).trans (Equiv.prodAssoc C h₁.1 Ω₂),
        fun c => CoinSpace.interleave (h₁.2.2.2 c) r₂⟩)
      (fun {Ω₂} _ b => CoinSpace.right Ω₂ (CoinSpace.map (g := @Game.coin _ C iF iN k) (fun a => (a, b)) h₁)) h₂

end FlockChain
