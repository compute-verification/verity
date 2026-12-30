module

public import evidence.Constructions.Flock.Frames
public import Batteries.Tactic.OpenPrivate

/-!
# The frame round trip

`decodeProof_frame`: `decodeProof` returns the proof of every frame `encodeProof` builds, under the same bound, table
and repetition.
-/

@[expose] public section

namespace FlockArgument

open Verity Verity.Flock

open private word header from evidence.Constructions.Flock.Frames

/-- The bytes of a byte string's bits, zero past its end, are the string followed by zeros. -/
theorem bytesOfBits_padded (bound : Nat) (p : ByteArray) (hp : p.size ≤ bound) :
    Bits.toBytes (fun i : Fin (8 * bound) => (p[i.val / 8]?.getD 0).toBitVec.getLsbD (i.val % 8)) =
      p ++ ⟨Array.replicate (bound - p.size) 0⟩ := by
  have hz : (ByteArray.mk (Array.replicate (bound - p.size) 0)).size = bound - p.size := by
    exact Array.size_replicate ..
  apply ByteArray.ext_getElem (by rw [Bits.toBytes_size, ByteArray.size_append, hz]; omega)
  intro i hi h
  have hib : i < bound := by rw [Bits.toBytes_size] at hi; omega
  apply UInt8.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  rw [ByteArray.getElem_eq_getElem_data]
  simp only [Bits.toBytes, Array.getElem_ofFn, UInt8.toBitVec_ofBitVec]
  rw [BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE]
  simp only [List.getD, List.getElem?_ofFn, hj, ↓reduceDIte, Option.getD,
    show i * 8 + j < 8 * bound by omega, show (i * 8 + j) / 8 = i by omega, show (i * 8 + j) % 8 = j by omega]
  by_cases hip : i < p.size
  · rw [ByteArray.getElem_append_left hip]
    simp [hip]
  · rw [ByteArray.getElem_append_right (by omega)]
    simp [hip, ByteArray.getElem_eq_getElem_data]

/-- A loop over a list whose every step continues returns. -/
theorem forIn_ok_of_yield {α ε : Type} (f : α → PUnit → Except ε (ForInStep PUnit)) :
    ∀ L : List α, (∀ a ∈ L, f a ⟨⟩ = .ok (.yield ⟨⟩)) → forIn L PUnit.unit f = .ok ⟨⟩
  | [], _ => rfl
  | a :: L, h => by
      rw [List.forIn_cons, h a (List.mem_cons_self ..)]
      exact forIn_ok_of_yield f L fun b hb => h b (List.mem_cons_of_mem _ hb)

theorem decodeProof_frame (bound : Nat) (table : String) (rep : Nat) (proof : ByteArray)
    (frame : Bits (8 * bound)) (h : encodeProof bound table rep proof = some frame) :
    decodeProof bound table rep frame = .ok proof := by
  unfold encodeProof at h
  unfold decodeProof
  cases ht : header table rep with
  | none => rw [ht] at h; cases h
  | some tag =>
    rw [ht] at h
    by_cases hg : proof.size < 2 ^ 32 ∧ tag.size + 4 + proof.size ≤ bound
    · obtain ⟨hn, hb⟩ := hg
      simp only [Option.bind_eq_bind, Option.bind_some, hn, hb, guard, Bool.and_self, decide_true, ↓reduceIte,
        Option.pure_def, Option.some.injEq] at h
      subst h
      have hw : (word proof.size).size = 4 := Array.size_ofFn
      have hwi : ∀ (i : Nat) (hi : i < (word proof.size).size),
          (word proof.size)[i] = (proof.size >>> (8 * i)).toUInt8 := fun i hi => by
        rw [ByteArray.getElem_eq_getElem_data]
        exact Array.getElem_ofFn ..
      rw [bytesOfBits_padded bound _ (by simp only [ByteArray.size_append, hw]; exact hb)]
      generalize hZ : ByteArray.mk (Array.replicate (bound - (tag ++ word proof.size ++ proof).size) 0) = Z
      have hZs : Z.size = bound - (tag.size + 4 + proof.size) := by
        rw [← hZ, ← hw, ← ByteArray.size_append, ← ByteArray.size_append]
        exact Array.size_replicate ..
      have hZi : ∀ (i : Nat) (hi : i < Z.size), Z[i] = 0 := fun i hi => by
        subst hZ
        rw [ByteArray.getElem_eq_getElem_data]
        exact Array.getElem_replicate ..
      generalize hF : tag ++ word proof.size ++ proof ++ Z = F
      have hFs : F.size = bound := by
        rw [← hF]; simp only [ByteArray.size_append, hw, hZs]; omega
      have h1 : (F.extract 0 tag.size != tag) = false := by
        rw [← hF, ByteArray.append_assoc, ByteArray.append_assoc, ByteArray.extract_append_eq_left rfl]
        show (!(tag.data == tag.data)) = false
        simp
      have h2 : List.foldr (fun i n => (F[tag.size + i]?.getD 0).toNat + 256 * n) 0 (List.range 4) = proof.size := by
        have hb : ∀ i < 4, (F[tag.size + i]?.getD 0).toNat = proof.size >>> (8 * i) % 256 := fun i hi => by
          rw [getElem?_pos F (tag.size + i) (by omega)]
          subst hF
          rw [ByteArray.getElem_append_left (by simp only [ByteArray.size_append, hw]; omega),
            ByteArray.getElem_append_left (by simp only [ByteArray.size_append, hw]; omega),
            ByteArray.getElem_append_right (by omega)]
          simp [hwi]
        rw [show List.range 4 = [0, 1, 2, 3] from rfl]
        simp only [List.foldr_cons, List.foldr_nil, hb 0 (by omega), hb 1 (by omega), hb 2 (by omega),
          hb 3 (by omega), Nat.shiftRight_eq_div_pow]
        omega
      have h3 : F.extract (tag.size + 4) (tag.size + 4 + proof.size) = proof := by
        rw [← hF, ByteArray.append_assoc,
          ByteArray.extract_append_size_add' (i := 0) (by rw [ByteArray.size_append, hw])]
        exact ByteArray.extract_append_eq_left rfl
      have h4 : ∀ i, tag.size + 4 + proof.size ≤ i → i < bound → F[i]? = some 0 := fun i hi hib => by
        rw [getElem?_pos F i (by omega)]
        subst hF
        rw [ByteArray.getElem_append_right (by simp only [ByteArray.size_append, hw]; omega), hZi]
      simp only [h1, h2, h3, hFs, Bool.false_eq_true, ↓reduceIte, gt_iff_lt, Nat.not_lt.2 hb,
        Nat.not_lt.2 (Nat.le_of_add_right_le hb), Std.Legacy.Range.forIn_eq_forIn_range']
      rw [forIn_ok_of_yield]
      · rfl
      · intro i hi
        obtain ⟨hlo, hhi⟩ := List.mem_range'_1.1 hi
        simp only [Std.Legacy.Range.size] at hhi
        rw [h4 i hlo (by omega)]
        rfl
    · simp only [Option.bind_eq_bind, Option.bind_some, guard, Bool.and_eq_true, decide_eq_true_eq, hg,
        ↓reduceIte] at h
      nomatch h
