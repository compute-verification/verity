import Proofs.Flock.Chain.RefineDraws

/-!
# The coins a game draws, whatever it is sent

A public-coin game with a fixed schedule draws the same coins in the same order on every path: which coin
comes next does not depend on the prover's messages. `Exact L g` says so for `g` and a list `L` of coin
counts: every path of `g` draws exactly the coins of `L`, in order, the `n` coins of an entry read from
`128·n` bits through a bijection the shape holds. `Shape L g` allows a path to end before `L` does (a
verifier that stops early leaves coins undrawn).

* `Exact.pure`, `Exact.recv`, `Exact.draw`, `Exact.bind`: the shape of a game built from these.
* `Bits L`: the bits of the coins of `L`, as one finite type.
* `Reads Ω g`: `Ω` as the coins of every play of `g`, whatever the strategy; `Reads.draws` is `Draws` for each.
  `Shape.reads`, and `Reads.bind`, `Reads.interleave`: a game followed by another, and two run concurrently,
  read each its own coins.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game

variable {α β : Type}

/-- **Every path of `g` draws exactly the coins of `L`**, each entry's coins read from its bits. -/
def Exact : List ℕ → Game α → Type
  | L, .ret _ => PLift (L = [])
  | L, .send _ k => ∀ m, Exact L (k m)
  | [], @Game.coin _ _ _ _ _ => PEmpty
  | n :: L, @Game.coin _ C _ _ k => ((Fin (128 * n) → Bool) ≃ C) × ∀ c, Exact L (k c)

/-- **Every path of `g` draws a prefix of the coins of `L`.** -/
def Shape : List ℕ → Game α → Type
  | _, .ret _ => PUnit
  | L, .send _ k => ∀ m, Shape L (k m)
  | [], @Game.coin _ _ _ _ _ => PEmpty
  | n :: L, @Game.coin _ C _ _ k => ((Fin (128 * n) → Bool) ≃ C) × ∀ c, Shape L (k c)

def Exact.pure (a : α) : Exact [] (Pure.pure a : Game α) := ⟨rfl⟩

def Exact.recv (M : Type) : Exact [] (Game.recv M) := fun _ => ⟨rfl⟩

def Exact.draw {C : Type} [Fintype C] [Nonempty C] {n : ℕ} (e : (Fin (128 * n) → Bool) ≃ C) :
    Exact [n] (Game.draw C) := ⟨e, fun _ => ⟨rfl⟩⟩

/-- The coins of a game followed by another are the first's, then the second's. -/
def Exact.bind {L₂ : List ℕ} {f : α → Game β} : ∀ {g : Game α} {L₁ : List ℕ}, Exact L₁ g →
    (∀ a, Exact L₂ (f a)) → Exact (L₁ ++ L₂) (g >>= f)
  | .ret a, _, h, hf => by cases h.down; exact hf a
  | .send _ _, _, h, hf => fun m => Exact.bind (h m) hf
  | @Game.coin _ _ _ _ _, [], h, _ => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h, hf => ⟨h.1, fun c => Exact.bind (h.2 c) hf⟩

/-- A game that draws exactly `L` draws a prefix of `L` followed by anything. -/
def Exact.shape (L' : List ℕ) : ∀ {g : Game α} {L : List ℕ}, Exact L g → Shape (L ++ L') g
  | .ret _, _, _ => PUnit.unit
  | .send _ _, _, h => fun m => Exact.shape L' (h m)
  | @Game.coin _ _ _ _ _, [], h => nomatch h
  | @Game.coin _ _ _ _ _, _ :: _, h => ⟨h.1, fun c => Exact.shape L' (h.2 c)⟩

/-- A game that draws exactly `L₁` and continues within `L₂` stays within `L₁ ++ L₂`. -/
def Shape.bind {L₂ : List ℕ} {f : α → Game β} : ∀ {g : Game α} {L₁ : List ℕ}, Exact L₁ g →
    (∀ a, Shape L₂ (f a)) → Shape (L₁ ++ L₂) (g >>= f)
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
def Reads : Type → Game α → Type 1
  | _, .ret _ => PUnit
  | Ω, .send _ k => ∀ m, Reads Ω (k m)
  | Ω, @Game.coin _ C _ _ k => (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Reads Ω' (k c))

def Reads.draws : ∀ {g : Game α} {Ω : Type}, Reads Ω g → (s : Strategy g) → Draws g s Ω
  | .ret _, _, _, _ => PUnit.unit
  | .send _ _, _, h, s => Reads.draws (h s.1) s.2
  | @Game.coin _ _ _ _ _, _, h, s => ⟨h.1, h.2.1, h.2.2.1, fun c => Reads.draws (h.2.2.2 c) (s c)⟩

/-- A game of shape `L` reads `Bits L`. -/
def Shape.reads : ∀ {g : Game α} {L : List ℕ}, Shape L g → Reads (Bits L) g
  | .ret _, _, _ => PUnit.unit
  | .send _ _, _, h => fun m => Shape.reads (h m)
  | @Game.coin _ _ _ _ _, [], h => nomatch h
  | @Game.coin _ _ _ _ _, _ :: L, h =>
    ⟨Bits L, inferInstance, Equiv.prodCongr h.1 (Equiv.refl _), fun c => Shape.reads (h.2 c)⟩

/-- Read through a bijection. -/
def Reads.congr {Ω Ω₀ : Type} (e : Ω₀ ≃ Ω) : ∀ {g : Game α}, Reads Ω g → Reads Ω₀ g
  | .ret _, _ => PUnit.unit
  | .send _ _, h => fun m => Reads.congr e (h m)
  | @Game.coin _ _ _ _ _, h => ⟨h.1, h.2.1, e.trans h.2.2.1, h.2.2.2⟩

/-- Coins beside the ones a game reads are left over. -/
def Reads.left (X : Type) [Fintype X] : ∀ {g : Game α} {Ω : Type}, Reads Ω g → Reads (X × Ω) g
  | .ret _, _, _ => PUnit.unit
  | .send _ _, _, h => fun m => Reads.left X (h m)
  | @Game.coin _ C _ _ _, _, h =>
    haveI := h.2.1
    ⟨X × h.1, inferInstance,
      (Equiv.prodCongr (Equiv.refl X) h.2.2.1).trans
        ((Equiv.prodAssoc X C h.1).symm.trans ((Equiv.prodCongr (Equiv.prodComm X C) (Equiv.refl h.1)).trans
          (Equiv.prodAssoc C X h.1))),
      fun c => Reads.left X (h.2.2.2 c)⟩

def Reads.right (X : Type) [Fintype X] {g : Game α} {Ω : Type} (h : Reads Ω g) : Reads (Ω × X) g :=
  (Reads.left X h).congr (Equiv.prodComm Ω X)

/-- A game followed by another reads the first's coins, then the second's. -/
def Reads.bind {Ω₂ : Type} [Fintype Ω₂] {f : α → Game β} : ∀ {g : Game α} {Ω₁ : Type} [Fintype Ω₁], Reads Ω₁ g →
    (∀ a, Reads Ω₂ (f a)) → Reads (Ω₁ × Ω₂) (g >>= f)
  | .ret a, Ω₁, _, _, hf => Reads.left Ω₁ (hf a)
  | .send _ _, _, _, h, hf => fun m => Reads.bind (h m) hf
  | @Game.coin _ C _ _ _, _, _, h, hf =>
    haveI := h.2.1
    ⟨h.1 × Ω₂, inferInstance, (Equiv.prodCongr h.2.2.1 (Equiv.refl Ω₂)).trans (Equiv.prodAssoc C h.1 Ω₂),
      fun c => Reads.bind (h.2.2.2 c) hf⟩

def Reads.map (f : α → β) {g : Game α} {Ω : Type} [Fintype Ω] (h : Reads Ω g) : Reads Ω (g.map f) :=
  (Reads.bind (Ω₂ := Unit) (f := fun a => Game.ret (f a)) h fun _ => PUnit.unit).congr (Equiv.prodPUnit Ω).symm

section Interleave

variable {Ω₁ : Type} [Fintype Ω₁]

/-- The second game's steps of a concurrent run, the first game's coins `Ω₁` beside its own. -/
def Reads.interleaveWith {adv : Game β → Game (α × β)} {fin : β → Game (α × β)}
    (hadv : ∀ {Ω₂ : Type} [Fintype Ω₂] (g₂ : Game β), Reads Ω₂ g₂ → Reads (Ω₁ × Ω₂) (adv g₂))
    (hfin : ∀ {Ω₂ : Type} [Fintype Ω₂] (b : β), Reads (Ω₁ × Ω₂) (fin b)) :
    ∀ {g₂ : Game β} {Ω₂ : Type} [Fintype Ω₂], Reads Ω₂ g₂ → Reads (Ω₁ × Ω₂) (Game.interleaveWith adv fin g₂)
  | .ret b, _, _, _ => hfin b
  | .send M k, _, _, h => fun first => by
      cases first
      · exact fun m => Reads.interleaveWith hadv hfin (h m)
      · exact hadv (.send M k) h
  | @Game.coin _ C iF iN k, Ω₂, _, h => fun first => by
      cases first
      · haveI := h.2.1
        exact ⟨Ω₁ × h.1, inferInstance,
          (Equiv.prodCongr (Equiv.refl Ω₁) h.2.2.1).trans
            ((Equiv.prodAssoc Ω₁ C h.1).symm.trans ((Equiv.prodCongr (Equiv.prodComm Ω₁ C) (Equiv.refl h.1)).trans
              (Equiv.prodAssoc C Ω₁ h.1))),
          fun c => Reads.interleaveWith hadv hfin (h.2.2.2 c)⟩
      · exact hadv (@Game.coin _ C iF iN k) h

end Interleave

/-- **Two games run concurrently read each its own coins**, whichever the prover advances. -/
def Reads.interleave : ∀ {g₁ : Game α} {Ω₁ : Type} [Fintype Ω₁], Reads Ω₁ g₁ →
    ∀ {g₂ : Game β} {Ω₂ : Type} [Fintype Ω₂], Reads Ω₂ g₂ → Reads (Ω₁ × Ω₂) (Game.interleave g₁ g₂)
  | .ret a, Ω₁, _, _, _, _, _, h₂ => Reads.left Ω₁ (Reads.map (fun b => (a, b)) h₂)
  | .send M k, _, _, h₁, _, _, _, h₂ =>
    Reads.interleaveWith (adv := fun g₂ => .send M fun m => Game.interleave (k m) g₂)
      (fin := fun b => (Game.send M k).map fun a => (a, b)) (fun _ r₂ m => Reads.interleave (h₁ m) r₂)
      (fun {Ω₂} _ b => Reads.right Ω₂ (Reads.map (g := Game.send M k) (fun a => (a, b)) h₁)) h₂
  | @Game.coin _ C iF iN k, _, _, h₁, _, _, _, h₂ =>
    haveI := h₁.2.1
    Reads.interleaveWith (adv := fun g₂ => @Game.coin _ C iF iN fun c => Game.interleave (k c) g₂)
      (fin := fun b => (@Game.coin _ C iF iN k).map fun a => (a, b))
      (fun {Ω₂} _ _ r₂ => ⟨h₁.1 × Ω₂, inferInstance,
        (Equiv.prodCongr h₁.2.2.1 (Equiv.refl Ω₂)).trans (Equiv.prodAssoc C h₁.1 Ω₂),
        fun c => Reads.interleave (h₁.2.2.2 c) r₂⟩)
      (fun {Ω₂} _ b => Reads.right Ω₂ (Reads.map (g := @Game.coin _ C iF iN k) (fun a => (a, b)) h₁)) h₂

end FlockChain
