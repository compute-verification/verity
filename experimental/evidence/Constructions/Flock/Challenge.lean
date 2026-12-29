import Lean.Elab.Tactic
import evidence.Constructions.Flock.Spot

/-! The first challenge at sixteen blocks. Its first nine bytes, read as a
    number, are never rejected, so the selected block is four of its bits
    and every block has as many challenges as any other. -/
set_option autoImplicit false

open Lean Elab Tactic in
/-- Unfolds a private definition of an imported module. -/
elab "unfold_private " module:ident name:ident : tactic => do
  evalTactic (← `(tactic| unfold $(mkIdent (mkPrivateNameCore module.getId name.getId))))

namespace Verity.SPOT

theorem challengeBytes_sixteen : challengeBytes 16 1 = 82 := by decide

theorem subset_sixteen (c : ByteArray) (h : c.size = 82) : subset 16 1 c = some #[c[8].toNat % 16] := by
  have first : (((((((c[0].toNat * 256 + c[1].toNat) * 256 + c[2].toNat) * 256 + c[3].toNat) * 256 + c[4].toNat) * 256 +
      c[5].toNat) * 256 + c[6].toNat) * 256 + c[7].toNat) * 256 + c[8].toNat < 4722366482869645213696 := by
    have b : ∀ x : UInt8, x.toNat < 256 := fun x => x.toNat_lt
    have := b c[0]; have := b c[1]; have := b c[2]; have := b c[3]; have := b c[4]; have := b c[5]; have := b c[6]
    have := b c[7]; have := b c[8]
    omega
  unfold subset
  unfold_private evidence.Constructions.Subset Verity.SPOT.uniform
  unfold_private evidence.Constructions.Subset Verity.SPOT.width
  simp [challengeBytes_sixteen, h, show Nat.log2 16 = 4 by decide, Std.Legacy.Range.forIn_eq_forIn_range',
    Std.Legacy.Range.size, List.range'_succ, first, Array.qsort]
  unfold_private Init.Data.Array.QSort.Basic Array.qsort.sort
  simp [guard]
  omega

end Verity.SPOT

namespace Verity.Flock.Argument

/-- The byte string of a message of whole bytes. -/
theorem toBytes_ofFn {n : Nat} (c : Bits n) (whole : n % 8 = 0) : toBytes (List.ofFn c) = some (bytesOfBits c) := by
  have same : ∀ {m k : Nat} (e : m = k) (f : Bits m) (g : Bits k),
      (∀ i (a : i < m) (b : i < k), f ⟨i,a⟩ = g ⟨i,b⟩) → bytesOfBits f = bytesOfBits g := by
    intro m k e f g h
    subst e
    exact congrArg _ (funext fun i => h i.val i.isLt i.isLt)
  simp only [toBytes, List.size_toArray, List.length_ofFn, whole, ↓reduceIte, Option.some.injEq]
  exact same (by simp) _ _ fun i a b => by simp

namespace Challenge

private def nibble (a b c d : Bool) : Fin 16 :=
  ⟨a.toNat + 2*b.toNat + 4*c.toNat + 8*d.toNat,by cases a <;> cases b <;> cases c <;> cases d <;> decide⟩

/-- The block that a first challenge selects among sixteen. -/
def block (c : Bits (8*82)) : Fin 16 := nibble (c ⟨64,by omega⟩) (c ⟨65,by omega⟩) (c ⟨66,by omega⟩) (c ⟨67,by omega⟩)

/-- A challenge as its block and its other bits. -/
def split (c : Bits (8*82)) : Fin 16 × Bits (8*82-4) :=
  (block c,fun i => c ⟨if i.val < 64 then i.val else i.val + 4,by have := i.isLt; split <;> omega⟩)

def join (p : Fin 16 × Bits (8*82-4)) : Bits (8*82) := fun i =>
  if h : i.val < 64 then p.2 ⟨i.val,by omega⟩
  else if h' : i.val < 68 then p.1.val.testBit (i.val - 64)
  else p.2 ⟨i.val - 4,by have := i.isLt; omega⟩

theorem block_split (c : Bits (8*82)) : block c = (split c).1 := rfl

theorem join_split (c : Bits (8*82)) : join (split c) = c := by
  have bit : ∀ a b c d : Bool, ∀ k : Fin 4,
      (nibble a b c d).val.testBit k.val = [a,b,c,d][k.val]'(by simp) := by decide
  funext ⟨i,lt⟩
  simp only [join, split]
  split
  · simp [*]
  · split
    · have k : i = 64 ∨ i = 65 ∨ i = 66 ∨ i = 67 := by omega
      have := bit (c ⟨64,by omega⟩) (c ⟨65,by omega⟩) (c ⟨66,by omega⟩) (c ⟨67,by omega⟩)
      rcases k with k | k | k | k <;> subst k
      · exact this 0
      · exact this 1
      · exact this 2
      · exact this 3
    · simp [show ¬ i - 4 < 64 by omega, show i - 4 + 4 = i by omega]

theorem split_join (p : Fin 16 × Bits (8*82-4)) : split (join p) = p := by
  have value : ∀ v : Fin 16, nibble (v.val.testBit 0) (v.val.testBit 1) (v.val.testBit 2) (v.val.testBit 3) = v := by
    decide
  obtain ⟨v,r⟩ := p
  refine Prod.ext ?_ (funext fun ⟨i,lt⟩ => ?_)
  · simpa [split, block, join] using value v
  · by_cases h : i < 64
    · simp [split, join, h]
    · simp [split, join, h, show ¬ i + 4 < 64 by omega, show ¬ i + 4 < 68 by omega]

/-- The ninth byte of the challenge holds the block in its low four bits. -/
theorem byte (c : Bits (8*82)) :
    ((bytesOfBits c)[8]'(by rw [bytesOfBits_size]; omega)).toNat % 16 = (block c).val := by
  have low : ∀ a b c d e f g h : Bool,
      (UInt8.ofBitVec ((BitVec.ofBoolListLE [a,b,c,d,e,f,g,h]).cast rfl)).toNat % 16 = (nibble a b c d).val := by
    decide
  have word : ∀ f : Fin 8 → Bool, (UInt8.ofBitVec ((BitVec.ofBoolListLE (List.ofFn f)).cast (by simp))).toNat % 16 =
      (nibble (f 0) (f 1) (f 2) (f 3)).val := fun f => by
    exact low (f 0) (f 1) (f 2) (f 3) (f 4) (f 5) (f 6) (f 7)
  rw [ByteArray.getElem_eq_getElem_data]
  simp only [bytesOfBits, Array.getElem_ofFn]
  exact word _

/-- The selection reads the bytes that `decision` takes from the message
    `List.ofFn c` (`toBytes_ofFn`). -/
theorem selects (c : Bits (8*82)) : SPOT.subset 16 1 (bytesOfBits c) = some #[(split c).1.val] := by
  rw [SPOT.subset_sixteen _ ((bytesOfBits_size c).trans rfl), byte, block_split]

end Challenge

/-- Every first challenge of sixteen blocks selects its block, and one
    second bit the child. -/
theorem Registered.sample_sixteen (r : Registered) (h : r.blocks = 16) (c : Bits (8*82)) (b : Bool) :
    r.sample (bytesOfBits c) [b] =
      .ok (⟨(Challenge.block c).val,Nat.lt_of_lt_of_eq (Challenge.block c).isLt h.symm⟩,
        if b then ⟨1,Nat.lt_succ_self 1⟩ else ⟨0,Nat.succ_pos 1⟩) := by
  have lt := (Challenge.block c).isLt
  obtain ⟨_,_,_,_,_,_,blocks,_⟩ := r
  cases h
  unfold sample
  rw [SPOT.subset_sixteen _ ((bytesOfBits_size c).trans rfl), Challenge.byte]
  exact dite_eq_left lt

end Verity.Flock.Argument
