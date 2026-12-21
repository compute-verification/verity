import verity.Message.Basic
namespace Verity
variable {n w : Nat}

/-- Take a bit from already computed words. Keep the table outside
    the lookup, so a bit read never runs the word producer again. -/
private def readBit (words : Vector (Vector Bool w) n) (i : Fin (n*w)) : Bool :=
  have hw : w > 0 := Nat.pos_of_ne_zero fun e => by have := i.isLt; simp [e] at this
  (words[i.val / w]'((Nat.div_lt_iff_lt_mul hw).mpr i.isLt)).get ⟨_,Nat.mod_lt i.val hw⟩

def pack (xs : Fin n → Vector Bool w) : Message (n*w) :=
  let words := Vector.ofFn xs
  .pure (readBit words)

def word (x : Bits (n*w)) (j : Fin n) : Bits w := fun i =>
  x ⟨j.val*w + i.val,Nat.lt_of_lt_of_le (Nat.add_lt_add_left i.isLt _)
    (by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right w j.isLt)⟩

theorem get_ofFn (f : Bits w) : (Vector.ofFn f).get = f := by
  funext j
  exact Vector.getElem_ofFn (h := j.isLt)

@[simp] theorem word_pack (xs : Fin n → Vector Bool w) (j : Fin n) :
    word (pack xs).get j = (xs j).get := by
  funext i
  have hw : w > 0 := Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
  unfold pack word
  simp only [Message.get, Thunk.get, Thunk.pure]
  unfold readBit
  simp only [Vector.getElem_ofFn,Nat.mul_comm j.val w, Nat.mul_add_div hw, Nat.div_eq_of_lt i.isLt,
    Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
end Verity
