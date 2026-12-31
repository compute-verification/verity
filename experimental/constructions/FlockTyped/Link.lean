module

public import constructions.FlockTyped.Values

/-! ## The link

Each region fixes some in-block address bits and frees the others; its bits are public. At a link point r the
verifier puts r's first coordinates on the free bits (free bit t on coordinate t), the fixed bits' values on the fixed
ones, and coordinates 24 on on the block bits (block bit i on coordinate 24 + i). The table's extension there reads
only the region's positions, so its value is the public Σ_o eq(r₂₄…, o)·Σ_i eq(r₀…, i)·bits(o, i). Claims are region
by region, link point 0 before point 1. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-- A region's point at link point r, address bit j its coordinate j. -/
def regionPoint (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) : Fin S.m → E :=
  fun j =>
    if h : j.val < S.kLog then
      if hf : (⟨j.val, h⟩ : Fin S.kLog) ∈ R.free then
        r ⟨R.free.idxOf ⟨j.val, h⟩, by have := List.idxOf_lt_length_of_mem hf; have := R.few; omega⟩
      else if R.fixed.testBit j.val then 1 else 0
    else r ⟨24 + (j.val - S.kLog), by have := j.isLt; unfold Constraints.m at this; omega⟩

/-- A region's value at link point r: Σ_o eq(r₂₄…, o)·Σ_i eq(r₀…, i)·bits(o, i). -/
def regionValue (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) : E :=
  (List.finRange (2^S.blocksLog)).foldl (fun acc o => acc +
    eqAt (fun i : Fin S.blocksLog => r ⟨24 + i.val, by omega⟩) o.val *
      (List.finRange (2^R.free.length)).foldl (fun acc i =>
        if R.bits o i then acc + eqAt (fun t : Fin R.free.length => r ⟨t.val, by have := R.few; omega⟩) i.val
        else acc) 0) 0

/-- A region's claim at link point r: its value there, skip weights eq(p₀…₅, ·) and point p₆…, p the region's point. -/
def regionClaim (S : Constraints) (R : Region S.kLog S.blocksLog) (r : Fin (24 + S.blocksLog) → E) : Claim E E S :=
  let p := regionPoint S R r
  ⟨regionValue S R r, fun s => eqAt (fun j : Fin 6 => p ⟨j.val, by have := S.six; unfold Constraints.m; omega⟩) s.val,
    fun j => p ⟨6 + j.val, by omega⟩⟩

/-- **The link.** Claim i is region i / 2's at link point i mod 2. -/
def link (S : Constraints) (points : LinkPoints E S) (i : Fin (2 * S.regions.length)) : Claim E E S :=
  regionClaim S (S.regions.get ⟨i.val / 2, by omega⟩) (points ⟨i.val % 2, by omega⟩)

end Constructions.FlockTyped
