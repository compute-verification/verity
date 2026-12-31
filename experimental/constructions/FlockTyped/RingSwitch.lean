module

public import constructions.FlockTyped.Values

/-! ## The ring switch

The claims so far are about the table's bits; the commitment is to the table packed 128 bits to an element, element y
holding addresses 128·y + v at its bits v. A claim's skip weights read address bits 0 to 5, and coordinate i of its
point address bit 6 + i. So of a packed element's bit v, bits 0 to 5 are the skip index and bit 6 is the point's
coordinate 0, and bit j of the element's index y is the point's coordinate 1 + j, lowest first: the claim's value is
Σ_v w(v)·s(v), with w(v) = skip(v mod 64)·(x₀ if v ≥ 64 else 1 + x₀) and s(v) = Σ_y bit(128·y + v)·eq(x₁…, y), the
claim's 128 slices.

For each claim the prover sends its slices and the verifier checks that one equation; it then draws seven coins r and
transposes the slices: column u is Σ_v bit u of s(v)·basis(v), and β = Σ_u column(u)·eq(r, u), coin j on bit j of u.
Last the batch coins γ, one a claim: the total is Σ_k β_k·γ_k, and the basis at y is
Σ_k Σ_u eq(r_k, u)·bit u of eq(x₁…, y)·γ_k. What is left is Σ_y f(y)·basis(y) = total, f the packed table. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- E as 128 bits: an element's bit v, the same bits by the byte, byte j's bit k the element's bit 8j + k, and the
    element bit v stands for. `pack` reads 128 bits as an element. Its facts are `PackingFacts`. -/
structure Packing (E : Type) where
  (bit : E → Fin 128 → Bool)
  (byte : E → Fin 16 → Fin 256)
  (byte_bit : ∀ e (j : Fin 16) (k : Fin 8), (byte e j).val.testBit k.val = bit e ⟨8 * j.val + k.val, by omega⟩)
  (basis : Fin 128 → E)

section phase
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

def Packing.pack (p : Packing E) (b : Fin 128 → Bool) : E :=
  (List.finRange 128).foldl (fun acc v => if b v then acc + p.basis v else acc) 0

/-- Bit u of an element, as an element. -/
def Packing.coordinate (p : Packing E) (u : Fin 128) (e : E) : E := if p.bit e u then 1 else 0

/-- A claim's point at address bit 6; zero when there is none, where the claim reads 64 bits and 64 to 127 are past
    the table. -/
def Claim.low {A : Type} {S : Constraints} (c : Claim E A S) : E :=
  if h : 0 < S.m - 6 then c.point ⟨0, h⟩ else 0

/-- A claim's point at address bits 7 on: the bits of a packed element's index, lowest first. -/
def Claim.tail {A : Type} {S : Constraints} (c : Claim E A S) : Fin (S.m - 7) → E :=
  fun j => c.point ⟨j.val + 1, by omega⟩

/-- The weight of a packed element's bit v in a claim: skip(v mod 64)·(x₀ if v ≥ 64 else 1 + x₀). -/
def switchWeight {A : Type} {S : Constraints} (c : Claim E A S) (v : Fin 128) : E :=
  c.skip ⟨v.val % 64, Nat.mod_lt _ (by decide)⟩ * if v.val / 64 = 1 then c.low else 1 + c.low

/-- Sixteen tables of 256, one a byte: at 256j + b, the sum of the weights w(8j + k) at b's bits k. -/
def byteTables (w : Vector E 128) : Vector E (16 * 256) := Vector.ofFn fun i =>
  Fin.foldl 8 (fun acc k => if (i.val % 256).testBit k.val then acc + w[8 * (i.val / 256) + k.val] else acc) 0

/-- Σ_u w(u)·(bit u of e), one entry a byte of e from w's `byteTables` (`weigh_eq`). -/
def Packing.weigh (p : Packing E) (tables : Vector E (16 * 256)) (e : E) : E :=
  Fin.foldl 16 (fun acc j => acc + tables[256 * j.val + (p.byte e j).val]) 0

/-- The batched basis: at y, Σ_k Σ_u eq(r_k, u)·(bit u of eq(x₁…, y))·γ_k. It reads the claims' points and the coins
    only, one claim's two tables of eq at a time. -/
def switchBasis (p : Packing E) {A : Type} (S : Constraints) (cs : Fin S.claims → Claim E A S)
    (c : RingSwitchCoins E S) : Vector E (2^(S.m - 7)) :=
  Fin.foldl S.claims (fun (table : Vector E (2^(S.m - 7))) k =>
    let weights := byteTables (eqTable (c.points k))
    let γ := c.batch k
    table.zipWith (fun acc e => acc + p.weigh weights e * γ) (eqTable (cs k).tail)) (Vector.replicate _ 0)

variable {A : Type} [Sent E A]

/-- The total: each claim's slices transposed, column u Σ_v (bit u of s(v))·basis(v), weighed by eq(r_k, u), and the
    claims batched by γ. -/
def switchTotal (p : Packing E) (S : Constraints) (m : RingSwitchResponse E S) (c : RingSwitchCoins E S) : E :=
  (List.finRange S.claims).foldl (fun acc k => acc +
    (List.finRange 128).foldl (fun acc u => acc +
      (List.finRange 128).foldl (fun acc v => acc + p.coordinate u (m.slices k v) * p.basis v) 0 *
        eqAt (c.points k) u.val) 0 * c.batch k) 0

/-- Claim k's equation: its slices at its weights are its value. -/
def switchEquation {S : Constraints} (cl : Claim E A S) (s : Fin 128 → E) : Equation A :=
  ((Sent.zero E : A) + (List.finRange 128).foldl (fun acc v => acc + s v * switchWeight cl v) 0, cl.value)

/-- A form of the batched basis: its type, and how it is computed from the claims and the coins. -/
structure BasisForm (E : Type) (S : Constraints) where
  (Basis : Type)
  (of : {A : Type} → (Fin S.claims → Claim E A S) → RingSwitchCoins E S → Basis)

/-- The basis as its table, `switchBasis`. -/
abbrev basisTable (p : Packing E) (S : Constraints) : BasisForm E S := ⟨Vector E (2^(S.m - 7)), switchBasis p S⟩

/-- **The ring switch's check**: the batched claim the slices leave, and one equation a claim. The slices are sent in
    the clear in Flock and in masked Flock: what hides the table there is its mask slot, which is the privacy proof's
    business, not this check's; masked, only the claims' values are forms. The basis is in the form `form`. -/
def checkRingSwitch (p : Packing E) (S : Constraints) (cs : Fin S.claims → Claim E A S) (m : RingSwitchResponse E S)
    (c : RingSwitchCoins E S) (form : BasisForm E S := basisTable p S) : Batched E A S form.Basis × List (Equation A) :=
  let claims := Vector.ofFn cs
  let cs := fun k : Fin S.claims => claims[k]
  (⟨(Sent.zero E : A) + switchTotal p S m c, form.of cs c⟩,
    (List.finRange S.claims).map fun k => switchEquation (cs k) (m.slices k))

theorem checkRingSwitch_eq (p : Packing E) (S : Constraints) (cs : Fin S.claims → Claim E A S)
    (m : RingSwitchResponse E S) (c : RingSwitchCoins E S) : checkRingSwitch p S cs m c =
      (⟨(Sent.zero E : A) + switchTotal p S m c, switchBasis p S cs c⟩,
        (List.finRange S.claims).map fun k => switchEquation (cs k) (m.slices k)) := by
  simp [checkRingSwitch]

end phase

section honest
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-- The slices of every claim can be computed before any switch challenge. -/
def switchSlices (S : Constraints) (z : Table S) (cs : Fin S.claims → Claim E E S) :
    Vector (Vector E 128) S.claims :=
  let bits := memo (2^S.m) (bit z)
  let claims := Vector.ofFn cs
  Vector.ofFn fun k : Fin S.claims =>
    let eq := eqTable (claims[k]).tail
    Vector.ofFn fun v : Fin 128 => (List.finRange (2^(S.m - 7))).foldl (fun acc y =>
      if bits.fn (128 * y.val + v.val) then acc + eq[y] else acc) 0

/-- **The ring switch.** Its useful value is the batched claim; its response is each claim's 128 slices,
    s(v) = Σ_y bit(128·y + v)·eq(x₁…, y). -/
def ringSwitch (p : Packing E) (S : Constraints) (z : Table S) (cs : Fin S.claims → Claim E E S)
    (c : RingSwitchCoins E S) : Batched E E S × RingSwitchResponse E S :=
  let claims := Vector.ofFn cs
  let slices := cell (switchSlices S z (entry claims))
  (⟨switchTotal p S ⟨slices⟩ c, switchBasis p S (entry claims) c⟩, ⟨slices⟩)

theorem ringSwitch_eq (p : Packing E) (S : Constraints) (z : Table S) (cs : Fin S.claims → Claim E E S)
    (c : RingSwitchCoins E S) : ringSwitch p S z cs c =
      let slices := fun k (v : Fin 128) => (List.finRange (2^(S.m - 7))).foldl (fun acc y =>
        if bit z (128 * y.val + v.val) then acc + eqAt (cs k).tail y.val else acc) 0
      (⟨switchTotal p S ⟨slices⟩ c, switchBasis p S cs c⟩, ⟨slices⟩) := by
  simp only [ringSwitch, switchSlices, memo_fn, cell_ofFn, entry_ofFn, Fin.getElem_fin, Vector.getElem_ofFn, eqTable_get]

end honest

end Constructions.FlockTyped
