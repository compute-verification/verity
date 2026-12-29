import constructions.PearlPlus.Satisfiable

/-! The construction as a function g(x, c) = (f(x), T(x, c)): x a tile's operands, c the salt.

    * The useful output is f(x), the plain product of the opened rows.
    * The additional values are T, the tile's words: the salted product, `Scheme.product`.
    * The response of the protocol is neither: it is T's digest under the ticket's root, with openings of the
      sampled tiles' input rows.

    `correct` is about ONE evaluation, with no assumption beyond the law `Denoises`. It is no security claim. -/
set_option autoImplicit false
namespace Constructions.PearlPlus

/-- What `Scheme.product` reads beside the salt: the fixed operand's root, the call's shape, the tile, and its
    rows of A and of B. -/
structure Operands where
  rootB : Nat
  shape : List Nat
  tile : Tile
  a : List (List Nat)
  b : List (List Nat)

/-- What a scheme's tiles are computed for. `f` is the useful output, the plain product; `denoise salt x T`
    takes the noise off the words T. The verifier's check reads neither. `denoise` may read x, as the noise's
    products do; that it uses T is each instance's definition, not the law. -/
structure Useful (S : Scheme) where
  Output : Type
  f : Operands → Output
  denoise : Nat → Operands → S.Product → Output

namespace Useful
variable {S : Scheme} (U : Useful S)

/-- **The construction**: the useful output, read off the salted product, and the salted product T. None where
    the scheme's product is: the rows are inadmissible under the salt. -/
def g (x : Operands) (salt : Nat) : Option (U.Output × S.Product) :=
  (S.product salt x.rootB x.shape x.tile x.a x.b).map fun T => (U.denoise salt x T, T)

/-- **The law**: at every salt, on all operands, the denoised words stand in the relation R to the plain product. R
    may read the salt, the operands and the words, as the bound of a scheme that rounds does. -/
def Denoises (R : Nat → Operands → S.Product → U.Output → U.Output → Prop) : Prop :=
  ∀ salt x T, S.product salt x.rootB x.shape x.tile x.a x.b = some T → R salt x T (U.denoise salt x T) (U.f x)

/-- **The first component of g is f**, for all operands and every salt at which g is defined, where the noise comes
    off exactly: the law at equality. ONE evaluation; no assumption beyond the law. -/
theorem correct (law : U.Denoises fun _ _ _ => Eq) (x : Operands) (salt : Nat) :
    (U.g x salt).map (·.1) = (U.g x salt).map fun _ => U.f x := by
  unfold g
  cases e : S.product salt x.rootB x.shape x.tile x.a x.b with
  | none => rfl
  | some T => exact congrArg some (law salt x T e)

end Useful

namespace Toy
open Common.Toy (mix)

/-- The noise `tileWords` adds to entry l of a row of A, and of the row of B at position j. -/
def noiseA (salt rootB : Nat) (ra : List Nat) (l : Nat) : Nat := mix [salt, mix ra, rootB, l] % 4
def noiseB (salt rootB j l : Nat) : Nat := mix [salt, rootB, j, l] % 4

/-- The cells of a tile, in the order of its words: a row of A, a position in B and the row there. -/
def cells (x : Operands) : List (List Nat × Nat × List Nat) :=
  x.a.flatMap fun ra => (x.tile.cols.zip x.b).map (Prod.mk ra)

/-- A cell of the plain product: the inner product of the rows' entries. -/
def plainCell (c : List Nat × Nat × List Nat) : Nat :=
  (((entries c.1).zip (entries c.2.2)).map fun p => p.1 * p.2).sum % 65536

/-- What the noise adds to a cell: x·m + n·(y + m), over its entries x and y with their noises n and m. -/
def noiseCell (salt rootB : Nat) (c : List Nat × Nat × List Nat) : Nat :=
  (((entries c.1).zip (entries c.2.2)).mapIdx fun l p =>
    p.1 * noiseB salt rootB c.2.1 l + noiseA salt rootB c.1 l * (p.2 + noiseB salt rootB c.2.1 l)).sum

/-- The toy scheme's useful output, and the noise's part of each word subtracted modulo 2^16. -/
abbrev useful : Useful scheme where
  Output := List Nat
  f x := (cells x).map plainCell
  denoise salt x T :=
    List.zipWith (fun (w : Nat) c => (w + (65536 - noiseCell salt x.rootB c % 65536)) % 65536) T (cells x)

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
theorem denoises : useful.Denoises fun _ _ _ => Eq := by
  intro salt x T e
  have words : T = (cells x).map fun c => (((entries c.1).zip (entries c.2.2)).mapIdx fun l p =>
      (p.1 + noiseA salt x.rootB c.1 l) * (p.2 + noiseB salt x.rootB c.2.1 l)).sum % 65536 := by
    rw [← Option.some.inj e]
    simp only [cells, List.map_flatMap, List.map_map]
    rfl
  subst words
  simp only [useful, List.zipWith_map_left, List.zipWith_self]
  refine List.map_congr_left fun c _ => ?_
  simp only [sum_noised, plainCell, noiseCell]
  omega

/-- **The toy construction is correct**, with no hypothesis: at every salt, on all operands. -/
theorem correct (x : Operands) (salt : Nat) : (useful.g x salt).map (·.1) = some (useful.f x) :=
  useful.correct denoises x salt

/-- The first tile of the first call of `work`. -/
def operands : Operands :=
  ⟨7, [4, 4, 3], ⟨[0, 1], [0, 1], 3⟩, [[3, 1, 4, 81], [1, 5, 9, 82]], [[1, 2, 3, 91], [4, 5, 6, 92]]⟩

-- At two salts the useful output is the same and the additional values differ.
#guard useful.f operands = [17, 41, 38, 83]
#guard (useful.g operands 5).map (·.1) = (useful.g operands 6).map (·.1)
#guard tileWords 5 7 operands.tile operands.a operands.b != tileWords 6 7 operands.tile operands.a operands.b

end Toy

namespace Uniform

/-- `satisfiable`'s scheme has the toy scheme's product, so its useful output and its law. -/
abbrev useful (t : Nat) : Useful (scheme t) := ⟨Toy.useful.Output, Toy.useful.f, Toy.useful.denoise⟩

theorem correct (t : Nat) (x : Operands) (salt : Nat) :
    ((useful t).g x salt).map (·.1) = some ((useful t).f x) :=
  (useful t).correct (fun salt x T e => Toy.denoises salt x T e) x salt

end Uniform
end Constructions.PearlPlus
