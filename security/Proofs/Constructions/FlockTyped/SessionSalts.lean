module

public import Proofs.Constructions.FlockTyped.PrefinalPrivacy

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {F D : Type} (S : Constraints) (sl : MaskSlot) (saltBits : ℕ)
  (leaf : List Word → List Bool → D) (M : Hm96Leaf leaf saltBits)

/-- One salt for each level-zero row, each pad column and each inner scalar. -/
abbrev SaltIndex :=
  Fin (2 ^ (hiddenLevel0 S.m).d) ⊕ (Fin 2 × Fin (2 ^ innerDepth (padCount S))) ⊕ Fin 2

local notation "Tape" => Window F S sl saltBits
local notation "Salts" => SaltIndex S → SaltBits saltBits

def prefinalSeedsEquiv : PrefinalSeeds leaf saltBits S M ≃ (SaltIndex S → M.B × SaltBits saltBits) where
  toFun x := Sum.elim x.1 (Sum.elim (Function.uncurry x.2.1) x.2.2)
  invFun y := (fun i => y (.inl i), fun r i => y (.inr (.inl (r,i))), fun r => y (.inr (.inr r)))
  left_inv _ := rfl
  right_inv y := by funext i; rcases i with i | ⟨r,i⟩ | r <;> rfl

/-- Resample precisely the salts whose commitments can reveal private
data before the final answer. Keep the randomness for the higher levels. -/
def replaceSalts (r : Tape) (s : Salts) : Tape :=
  { r with
    salts := levelZeroSalts saltBits S (((levelZeroSalts saltBits S).symm r.salts).1, fun i => s (.inl i))
    pads := fun j => { r.pads j with
      salts := fun i => bitsEquiv saltBits (s (.inr (.inl (j,i))))
      tauSalt := bitsEquiv saltBits (s (.inr (.inr j))) } }

def sessionSalts (r : Tape) : Salts :=
  Sum.elim ((levelZeroSalts saltBits S).symm r.salts).2 <| Sum.elim
    (fun p => (bitsEquiv saltBits).symm ((r.pads p.1).salts p.2))
    (fun j => (bitsEquiv saltBits).symm (r.pads j).tauSalt)

def swapSalts : Equiv.Perm ((Tape) × (Salts)) :=
  let swap := fun p : (Tape) × (Salts) => (replaceSalts S sl saltBits p.1 p.2, sessionSalts S sl saltBits p.1)
  have inv : Function.Involutive swap := by
    rintro ⟨t,s⟩
    apply Prod.ext
    · simp only [swap, replaceSalts, sessionSalts, Sum.elim_inl, Sum.elim_inr,
        Equiv.apply_symm_apply, Equiv.symm_apply_apply]
      exact congrArg (fun a => {t with salts := a}) ((levelZeroSalts saltBits S).apply_symm_apply t.salts)
    · funext i
      rcases i with i | ⟨r,i⟩ | r <;>
        simp only [swap, replaceSalts, sessionSalts, Sum.elim_inl, Sum.elim_inr, Equiv.symm_apply_apply]
  inv.toPerm

end Constructions.FlockTyped
