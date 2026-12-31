module

public import constructions.FlockTyped.BatchProgram

/-! Masked Flock's inner argument, one more phase and one more check. The prover has committed its pads h, beside a
mask μ, each row padded by 192 symbols and encoded at rate 1/8, a column a leaf under its salt, as the pads' root. It
sends the repeated c, padded; after the sacrifice coin ε the triple's openings ρ, σ; after the rows' batching coins γ a
commitment to τ = ⟨a, μ⟩, a the batched coefficients; after β, Y = h + β·μ; and after every coin of the session, τ and
the columns the column coins choose. The check: ⟨a, Y⟩ = t + β·τ, t the batched constant, and each opened column
(u, v) is code(Y) there as u + β·v, with a path to the pads' root. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-! ## Sizes -/

/-- The padding symbols of each row of the pads' code. -/
def innerPadding : Nat := 192

/-- The columns the inner check opens. -/
def innerQueries : Nat := 168

/-- log₂ of the pads' code's length: the padded row's next power of two, at rate 1/8. -/
def innerDepth (k : Nat) : Nat := Nat.log2 (k + innerPadding).nextPowerOfTwo + 3

/-! ## The values -/

/-- The prover's inner randomness for k pads: the pads with their padding, the mask with its, the columns' salts and
    τ's salt. -/
structure Pads (E : Type) (k : Nat) where
  (h : Fin k → E)
  (hPad : Fin innerPadding → E)
  (μ : Fin k → E)
  (μPad : Fin innerPadding → E)
  (salts : Nat → List Bool)
  (tauSalt : List Bool)

/-- The pads' salts have `saltBits` bits: τ's and every committed column's, the columns below 2^`innerDepth k`. -/
def Pads.Salted {E : Type} {k : Nat} (saltBits : Nat) (p : Pads E k) : Prop :=
  p.tauSalt.length = saltBits ∧ ∀ j < 2 ^ innerDepth k, (p.salts j).length = saltBits

/-- The inner argument's coins, in the order drawn: the sacrifice coin ε, one batching coin a row, β, and the column
    coins. -/
structure InnerCoins (E : Type) where
  (sacrifice : E)
  (batch : List E)
  (β : E)
  (columns : List E)

/-- What the inner argument sends before the session's last coin: the repeated c, padded; ρ and σ; τ's commitment; Y. -/
structure InnerResponse (E Digest : Type) where
  (c : E)
  (ρ σ : E)
  (sealed : Digest)
  (y : List E)

/-- What it owes until after the session's last coin: τ and its salt, and each opened column, its salt and its path. -/
structure InnerOpenings (E Digest : Type) where
  (τ : E)
  (salt : List Bool)
  (columns : List (E × E))
  (salts : List (List Bool))
  (paths : List (List Digest))

section phase
variable {E : Type} [Add E] [Mul E] [Zero E] [OfNat E 1] {k : Nat}

/-- A row of k numbers and its padding, as the code reads it. -/
def withPadding (v : Fin k → E) (pad : Fin innerPadding → E) : List E := List.ofFn v ++ List.ofFn pad

/-- **The batched row**: Σ γ_i·(l_i + r_i), each row l_i = r_i a form that is zero where it holds. -/
def batchRows (rows : List (Equation (Affine E k))) (γ : List E) : Affine E k :=
  (rows.zip γ).foldl (fun acc (e, g) => acc + (e.1 + e.2) * g) 0

@[csimp] theorem batchRows_eq : @batchRows = @Batching.combine := by
  funext E add mul zero k rows γ
  exact (Batching.combine_eq rows γ).symm

variable {S : Constraints}

/-- The form of the pad at slot s. -/
def Slot.pad (s : Slot S) : Affine E (padCount S) := Affine.received (0 : E) s.index

/-- **The triple's rows** at the sacrifice coin ε and the openings ρ, σ: ρ = ε·h_a + h_x; σ = h_b + h_y;
    ρσ = ε·h_ab + w + σ·x + ρ·y. With x·y = w they hold exactly where h_ab = h_a·h_b. -/
def tripleRows (ε ρ σ : E) : List (Equation (Affine E (padCount S))) :=
  let pad := fun s : Slot S => (s.pad : Affine E (padCount S))
  [(pad .a * ε + pad .x, .clear ρ), (pad .b + pad .y, .clear σ),
    (pad .product * ε + pad .w + pad .x * σ + pad .y * ρ, .clear (ρ * σ))]

variable {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest)
  (saltBits : Nat) (unpack : E → Word) (point : Nat → E) (low : E → Nat)

/-- The leaf of column j: the two rows' code values there, under its salt. -/
def columnLeaf (p : Pads E k) (j : Nat) : Digest :=
  leaf [unpack (codeAt (withPadding p.h p.hPad) (point j)), unpack (codeAt (withPadding p.μ p.μPad) (point j))] (p.salts j)

/-- The tree over the columns' leaves, from the leaves up. -/
def padsLayers [Inhabited Digest] (p : Pads E k) : List (List Digest) :=
  layersUp node (innerDepth k) ((List.range (2 ^ innerDepth k)).map (columnLeaf leaf unpack point p))

/-- **The pads' root**: the top of the tree over the columns' leaves. -/
def padsRoot [Inhabited Digest] (p : Pads E k) : Digest := ((padsLayers node leaf unpack point p).getLastD []).getD 0 default

/-- The columns the column coins choose. -/
def columnsAt (coins : List E) : List Nat := coins.map fun w => low w % 2 ^ innerDepth k

variable [DecidableEq E] [Inhabited Digest]

/-- The triple's openings ρ, σ and the batched row of the rows and the triple's, at the pads and the coins. -/
def innerBatch (p : Pads E (padCount S)) (rows : List (Equation (Affine E (padCount S)))) (coins : InnerCoins E) :
    E × E × Affine E (padCount S) :=
  let ρ := coins.sacrifice * p.h (Slot.a : Slot S).index + p.h (Slot.x : Slot S).index
  let σ := p.h (Slot.b : Slot S).index + p.h (Slot.y : Slot S).index
  (ρ, σ, batchRows (rows ++ tripleRows (S := S) coins.sacrifice ρ σ) coins.batch)

/-- **The inner argument's answer**, at any pads and coins: the openings it owes until the session's last coin, and
    what it sends. -/
def innerResponse (p : Pads E (padCount S)) (c : E) (rows : List (Equation (Affine E (padCount S)))) (coins : InnerCoins E) :
    InnerOpenings E Digest × InnerResponse E Digest :=
  let (ρ, σ, l) := innerBatch p rows coins
  let τ := padDot l.coeff (List.ofFn p.μ)
  let y := List.zipWith (fun u v => u + coins.β * v) (withPadding p.h p.hPad) (withPadding p.μ p.μPad)
  let js := columnsAt (k := padCount S) low coins.columns
  let layers := padsLayers node leaf unpack point p
  (⟨τ, p.tauSalt,
      js.map fun j => (codeAt (withPadding p.h p.hPad) (point j), codeAt (withPadding p.μ p.μPad) (point j)),
      js.map p.salts, js.map (siblings layers (innerDepth (padCount S)))⟩,
    ⟨c + p.h (Slot.c : Slot S).index, ρ, σ, tauLeaf (unpack τ) p.tauSalt, y⟩)

/-- Whether the batched row fails on the pads: never for an honest prover's pads on true rows. -/
def innerFails (p : Pads E (padCount S)) (rows : List (Equation (Affine E (padCount S)))) (coins : InnerCoins E) : Bool :=
  !decide ((innerBatch p rows coins).2.2.eval p.h = 0)

/-- **The inner argument.** Its answer, or none where the batched row fails on the pads or β is zero, where Y would be
    the pads themselves. -/
def innerProof (p : Pads E (padCount S)) (c : E) (rows : List (Equation (Affine E (padCount S)))) (coins : InnerCoins E) :
    Option (InnerOpenings E Digest × InnerResponse E Digest) :=
  if innerFails p rows coins || decide (coins.β = 0) then none
  else some (innerResponse node leaf tauLeaf unpack point low p c rows coins)

variable [DecidableEq Digest]

namespace Polynomial

/-- The verifier owes one equation for the batched row and one per query. -/
def sides (point : Nat → E) (a : Fin k → E) (y : List E)
    (β t τ : E) (qs : List (Nat × E × E)) : List (E × E) :=
  (padDot a y,t + β*τ) :: qs.map fun (i,u,v) => (codeAt y (point i),u + β*v)

/-- The program dimensions are fixed by the protocol. For malformed
sizes retain the original equations, which the length checks reject. -/
def runSides (point : Nat → E) (a : Fin k → E) (y : List E)
    (β t τ : E) (qs : List (Nat × E × E)) : List (E × E) :=
  if h : y.length = k + innerPadding ∧ qs.length = innerQueries then
    innerSides point a y (by rw [List.length_reverse,h.1]; omega) β t τ qs
  else sides point a y β t τ qs

@[csimp] theorem sides_eq : @sides = @runSides := by
  funext E add mul zero k point a y β t τ qs
  unfold runSides
  split
  · exact (innerSides_eq ..).symm
  · rfl

end Polynomial

/-- **The inner check**: from the pads' root, the rows, the response, the coins and the openings, the equations over E
    that must hold, ⟨a, Y⟩ = t + β·τ and one a column, and whether every list it reads has its deployed length, τ's
    salt of `saltBits` bits among them, β is not zero, τ opens its commitment and every column opens to the root, a cap
    of one entry (`opens`, which tests its salt's width). -/
def checkInner (root : Digest) (rows : List (Equation (Affine E (padCount S)))) (r : InnerResponse E Digest) (coins : InnerCoins E)
    (o : InnerOpenings E Digest)
    (authenticate : CheckPath Digest := opens node leaf saltBits) : List (Equation E) × Bool :=
  let all := rows ++ tripleRows (S := S) coins.sacrifice r.ρ r.σ
  let l := batchRows all coins.batch
  let js := columnsAt (k := padCount S) low coins.columns
  (Polynomial.sides point l.coeff r.y coins.β l.const o.τ (js.zip o.columns),
    coins.batch.length == all.length && r.y.length == padCount S + innerPadding &&
      coins.columns.length == innerQueries && o.columns.length == innerQueries && o.salts.length == innerQueries &&
      o.paths.length == innerQueries && !decide (coins.β = 0) && o.salt.length == saltBits &&
      tauLeaf (unpack o.τ) o.salt == r.sealed &&
      ((js.zip (o.columns.zip (o.salts.zip o.paths))).all fun (j, (u, v), salt, path) =>
        authenticate [root] 0 (innerDepth (padCount S)) 2 j [unpack u, unpack v] salt path))

end phase

end Constructions.FlockTyped
