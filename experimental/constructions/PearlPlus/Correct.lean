module

public import constructions.PearlPlus.Honest
public import constructions.Common.Count
meta import constructions.PearlPlus.Honest
meta import constructions.Common.Count

/-! Useful output and committed words from one product, with the same row selection as the verifier. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus

variable {Y : Type}

namespace Scheme
variable (S : Scheme) (decode : Nat → Operands → S.Product → Y)

/-- Keep the words the verifier checks alongside the result computed from them.
    If the product fails, there is no pair. -/
def decodedProduct (challenge : Nat) (x : Operands) : Option (Y × S.Product) :=
  (S.product challenge x).map fun T => (decode challenge x T, T)

/-- A local arithmetic law. The relation can express equality or a rounding bound. -/
def Denoises (R : Nat → Operands → S.Product → Y → Prop) : Prop :=
  ∀ c x T, S.product c x = some T → R c x T (decode c x T)

/-- The honest graph hashes exactly the response used in the calculation.
    A failed product keeps the wire format's zero placeholder. -/
theorem leaves (w : Witness) (c : Nat) :
    w.leaves S c = (w.inputs S).mapIdx fun u x =>
      ((S.decodedProduct decode c x).map fun (_, T) => S.digest T).getD 0 :: w.blind u := by
  simp only [Witness.leaves, decodedProduct, Option.map_map, Function.comp_def]

end Scheme

/-- The equation from the verifier yields a useful result for the opened rows,
    the committed digest and the actual bound flag, including false. -/
theorem Tile.Holds.result {S : Scheme} {roots : List Nat} {σ : Nat} {t : Ticket} {u : Nat}
    {o : TileOpening} {inBound : Bool} (eq : Tile.Holds S roots σ t u o inBound)
    {decode : Nat → Operands → S.Product → Y} {R} (law : S.Denoises decode R) :
    ∃ c g root y T, (tiles S t)[u]? = some (c, g) ∧ roots[c.operand]? = some root ∧
      let x : Operands := ⟨root, c.shape, g, o.a.map Prod.fst, o.b.map Prod.fst⟩
      S.decodedProduct decode σ x = some (y, T) ∧ R σ x T y ∧
      S.opens (domainT σ (tiles S t).length roots) t.root u (S.digest T :: o.blind) o.path = true ∧
      S.within c.shape g T = inBound := by
  obtain ⟨c,g,root,T,atTile,atRoot,_,_,prod,digest,_,bound⟩ := eq
  let x : Operands := ⟨root, c.shape, g, o.a.map Prod.fst, o.b.map Prod.fst⟩
  refine ⟨c,g,root,decode σ x T,T,atTile,atRoot,?_,law σ x T prod,digest,bound⟩
  simp only [Scheme.decodedProduct,prod,Option.map_some]
  rfl

namespace Toy

/-- The cells of a tile, in the order of its words: a row of A, a position in B and the row there. -/
def cells (x : Operands) : List (List Nat × Nat × List Nat) :=
  Common.product x.a (x.tile.cols.zip x.b)

/-- A cell of the plain product: the inner product of the rows' entries. -/
def plainCell (c : List Nat × Nat × List Nat) : Nat :=
  (((entries c.1).zip (entries c.2.2)).map fun p => p.1 * p.2).sum % 65536

/-- What the noise adds to a cell: x·m + n·(y + m), over its entries x and y with their noises n and m. -/
def noiseCell (salt rootB : Nat) (c : List Nat × Nat × List Nat) : Nat :=
  (((entries c.1).zip (entries c.2.2)).mapIdx fun l p =>
    p.1 * noiseB salt rootB c.2.1 l + noiseA salt rootB c.1 l * (p.2 + noiseB salt rootB c.2.1 l)).sum

def plain (x : Operands) : List Nat := (cells x).map plainCell

def removeNoise (c : Nat) (x : Operands) (T : List Nat) : List Nat :=
  List.zipWith (fun w cell => (w + (65536 - noiseCell c x.rootB cell % 65536)) % 65536) T (cells x)

theorem sum_noised (l : List (Nat × Nat)) (n m : Nat → Nat) :
    (l.mapIdx fun i p => (p.1 + n i) * (p.2 + m i)).sum =
      (l.map fun p => p.1 * p.2).sum + (l.mapIdx fun i p => p.1 * m i + n i * (p.2 + m i)).sum := by
  induction l generalizing n m with
  | nil => rfl
  | cons p l ih =>
    simp only [List.mapIdx_cons, List.map_cons, List.sum_cons]
    rw [ih (fun i => n (i + 1)) fun i => m (i + 1), Nat.add_mul, Nat.mul_add p.1]
    omega

/-- The toy scheme keeps the law: its ring's arithmetic is exact. -/
theorem denoises : scheme.Denoises removeNoise fun _ x _ y => y = plain x := by
  intro salt x T e
  have words : T = (cells x).map fun c => (((entries c.1).zip (entries c.2.2)).mapIdx fun l p =>
      (p.1 + noiseA salt x.rootB c.1 l) * (p.2 + noiseB salt x.rootB c.2.1 l)).sum % 65536 := by
    rw [← Option.some.inj e]
    simp only [cells, Common.product, List.map_flatMap, List.map_map]
    rfl
  subst words
  simp only [removeNoise, plain, List.zipWith_map_left, List.zipWith_self]
  refine List.map_congr_left fun c _ => ?_
  simp only [sum_noised, plainCell, noiseCell]
  omega

/-- The first tile of the first call of `work`. -/
def operands : Operands := (work.inputs scheme)[0]'(by decide)

-- At two salts the useful output is the same and the additional values differ.
#guard plain operands = [17, 41, 38, 83]
#guard (scheme.decodedProduct removeNoise 5 operands).map (·.1) = (scheme.decodedProduct removeNoise 6 operands).map (·.1)
#guard ((scheme.decodedProduct removeNoise 5 operands).map Prod.snd : Option (List Nat)) != (scheme.decodedProduct removeNoise 6 operands).map Prod.snd

end Toy

end Constructions.PearlPlus
