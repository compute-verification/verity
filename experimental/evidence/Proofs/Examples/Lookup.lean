import evidence.Proofs.Accounting.Tiles
import security.Proofs.Accounting.Compute.Trace
import security.Proofs.Examples.Boolean

/-! The count of distinct checked outputs against the cost of a tile, on
    the four-salt family. The first is priced exactly here. The second
    is the gate count of the byte arithmetic and appears nowhere. -/
namespace Rounds.Examples.Matrix
open Verity Verity.Matrix

/-- The eight formed bits of tile 0 on the four-salt family. -/
def tileBits (w : Fin 4) (b : Fin 8) : Bool := honestBit (tileSalts w) data (0,b)

/-- Salt bits 0 and 2 and the two constants, then five gates. None of
    them multiplies or adds bytes. -/
def lookup : CircuitDescription Binary.Op where
  size := 9
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => .input
    | ⟨4,_⟩ => .apply Binary.Op.mul (fun i => if i = 0 then 2 else 3)
    | ⟨5,_⟩ => .apply Binary.Op.add (fun i => if i = 0 then 2 else 3)
    | ⟨6,_⟩ => .apply Binary.Op.add (fun i => if i = 0 then 1 else 5)
    | ⟨7,_⟩ => .apply Binary.Op.add (fun i => if i = 0 then 2 else 4)
    | ⟨8,_⟩ => .apply Binary.Op.add (fun i => if i = 0 then 3 else 7)
  outputCount := 8
  output b := if b = 0 then 6 else if b = 1 then 5 else if b = 2 then 8 else if b = 3 then 7
    else if b = 4 then 4 else if b = 5 then 1 else 0

private def lookupTrace (w : Fin 4) : lookup.Trace :=
  let x := tileSalts w 0
  let y := tileSalts w 2
  fun g => match g with
    | ⟨0,_⟩ => false | ⟨1,_⟩ => true | ⟨2,_⟩ => x | ⟨3,_⟩ => y
    | ⟨4,_⟩ => x && y | ⟨5,_⟩ => x ^^ y | ⟨6,_⟩ => true ^^ (x ^^ y)
    | ⟨7,_⟩ => x ^^ (x && y) | ⟨8,_⟩ => y ^^ (x ^^ (x && y))

private def lookupFeed (g : lookup.Gate) : Bool ⊕ Fin 8 :=
  if g.val = 1 then .inl true else if g.val = 2 then .inr 0 else if g.val = 3 then .inr 2
  else .inl false

/-- **Distinct checked outputs cost exactly five gates.** This prices
    the checked outputs of tile 0, not the tile. From the salt bits
    and constants, one circuit outputs every formed bit of tile 0 on all
    four salts with five gates, and none does with fewer. The five-gate
    lower bound on C_P therefore says nothing about byte arithmetic. -/
theorem lookup_exact {u : Nat} :
    (withConstants tileSalts) ⟶[Binary.eval, (fun _ => True), u] tileBits ↔ 5 ≤ u := by
  constructor
  · intro small
    exact small.lower [0,1,2,3,4] (by unfold DistinctOn; decide +kernel) (by
      simp only [withConstants,Sum.exists,forall_const]
      decide +kernel)
  · intro enough
    refine ⟨lookup,Nat.le_trans (by decide) enough,lookupFeed,lookup.output,fun w _ => ?_⟩
    have traced : lookup.evaluate Binary.eval (withConstants tileSalts w ∘ lookupFeed) = lookupTrace w := by
      apply lookup.evaluate_eq
      · intro g
        match g with
        | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => trivial
        | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ | ⟨7,_⟩ | ⟨8,_⟩ => rfl
      · intro g input
        match g with
        | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl
        | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ | ⟨7,_⟩ | ⟨8,_⟩ => contradiction
    have table : ∀ (w : Fin 4) (b : Fin 8), lookupTrace w (lookup.output b) = tileBits w b := by
      decide +kernel
    rw [traced]
    exact funext (table w)

end Rounds.Examples.Matrix
