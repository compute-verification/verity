import Proofs.Constructions.Poub.Graph
import Proofs.Flock.Bytes

/-!
# PoUB, the byte boundary read back

`bytes?` reads back the bits `bitsOf` writes (`bytes?_bitsOf`), and `frames?` the strings `frame` writes, each shorter
than `2^64` bytes (`frames?_frame`). So `Boundary.bytes` reads a framed list back from its message (`coins_frame`,
`openings_frame`), and a list of lists framed twice (`roots_frame`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph

open _root_.Poub

/-! ## Bits -/

/-- A byte's eight bits, least significant first, as `bitsOf` writes them. -/
def byteBits (x : UInt8) : List Bool := List.ofFn fun j : Fin 8 => x.toBitVec.getLsbD j

theorem ofNat_bits_lt : ∀ n < 256, UInt8.ofNat
    ((if n.toUInt8.toBitVec.getLsbD 0 then 2 ^ 0 else 0) + (if n.toUInt8.toBitVec.getLsbD 1 then 2 ^ 1 else 0) +
     (if n.toUInt8.toBitVec.getLsbD 2 then 2 ^ 2 else 0) + (if n.toUInt8.toBitVec.getLsbD 3 then 2 ^ 3 else 0) +
     (if n.toUInt8.toBitVec.getLsbD 4 then 2 ^ 4 else 0) + (if n.toUInt8.toBitVec.getLsbD 5 then 2 ^ 5 else 0) +
     (if n.toUInt8.toBitVec.getLsbD 6 then 2 ^ 6 else 0) + (if n.toUInt8.toBitVec.getLsbD 7 then 2 ^ 7 else 0)) =
      n.toUInt8 := by
  decide +kernel

theorem ofNat_bits (x : UInt8) : UInt8.ofNat
    ((if x.toBitVec.getLsbD 0 then 2 ^ 0 else 0) + (if x.toBitVec.getLsbD 1 then 2 ^ 1 else 0) +
     (if x.toBitVec.getLsbD 2 then 2 ^ 2 else 0) + (if x.toBitVec.getLsbD 3 then 2 ^ 3 else 0) +
     (if x.toBitVec.getLsbD 4 then 2 ^ 4 else 0) + (if x.toBitVec.getLsbD 5 then 2 ^ 5 else 0) +
     (if x.toBitVec.getLsbD 6 then 2 ^ 6 else 0) + (if x.toBitVec.getLsbD 7 then 2 ^ 7 else 0)) = x := by
  have h := ofNat_bits_lt x.toNat x.toNat_lt
  simpa using h

theorem byteBits_eq (x : UInt8) : byteBits x = [x.toBitVec.getLsbD 0, x.toBitVec.getLsbD 1, x.toBitVec.getLsbD 2,
    x.toBitVec.getLsbD 3, x.toBitVec.getLsbD 4, x.toBitVec.getLsbD 5, x.toBitVec.getLsbD 6, x.toBitVec.getLsbD 7] := rfl

theorem go_ofFn : ∀ (n : Nat) (f : Fin n → UInt8) (acc : ByteArray),
    bytes?.go (fun b i => if b then 2 ^ i else 0) (List.ofFn fun i => byteBits (f i)).flatten acc =
      some ⟨acc.data ++ Array.ofFn f⟩
  | 0, f, acc => by simp [bytes?.go]
  | n + 1, f, acc => by
    rw [List.ofFn_succ, List.flatten_cons, byteBits_eq (f 0)]
    simp only [List.cons_append, List.nil_append]
    rw [bytes?.go, ofNat_bits, go_ofFn n]
    congr 2
    rw [Array.ofFn_succ', ByteArray.data_push, ← Array.append_assoc]
    rfl

theorem bitsOf_eq (b : ByteArray) :
    bitsOf b = (List.ofFn fun i : Fin b.size => byteBits b[i]).flatten := by
  unfold bitsOf
  rw [List.ofFn_mul']
  congr 1
  refine congrArg _ (funext fun i => ?_)
  unfold byteBits Verity.bitsOfBytes
  refine congrArg _ (funext fun j => ?_)
  simp only [show (8 * i.val + j.val) / 8 = i.val by omega, show (8 * i.val + j.val) % 8 = j.val by omega]
  rfl

/-- **`bytes?` reads back what `bitsOf` writes.** -/
theorem bytes?_bitsOf (b : ByteArray) : bytes? (bitsOf b) = some b := by
  rw [bitsOf_eq]
  unfold bytes?
  rw [go_ofFn]
  congr 1
  refine ByteArray.ext ?_
  simp only [ByteArray.emptyWithCapacity]
  refine Array.ext (by simp; rfl) fun i h1 h2 => ?_
  simp [Array.getElem_append]
  rfl

/-! ## Frames -/

theorem be_size (n x : Nat) : (be n x).size = n := by simp [be, ← ByteArray.size_data]

theorem foldl_frame (xs : List ByteArray) (acc : ByteArray) :
    xs.foldl (fun acc x => acc ++ be 8 x.size ++ x) acc = acc ++ frame xs := by
  induction xs generalizing acc with
  | nil => simp [frame, ByteArray.append_empty]
  | cons x xs ih =>
    simp only [List.foldl_cons, frame] at ih ⊢
    rw [ih, ih (ByteArray.empty ++ be 8 x.size ++ x), ByteArray.empty_append]
    simp only [ByteArray.append_assoc]

theorem frame_nil : frame [] = .empty := rfl

theorem frame_cons (x : ByteArray) (xs : List ByteArray) : frame (x :: xs) = be 8 x.size ++ x ++ frame xs := by
  have h := foldl_frame xs (ByteArray.empty ++ be 8 x.size ++ x)
  rw [ByteArray.empty_append] at h
  exact h

theorem frame_size (xs : List ByteArray) : 8 * xs.length ≤ (frame xs).size := by
  induction xs with
  | nil => simp [frame_nil]
  | cons x xs ih => rw [frame_cons]; simp only [ByteArray.size_append, be_size, List.length_cons]; omega

/-- The eight bytes `be 8 n` read back as a number, the first most significant. -/
theorem be_read {n : Nat} (h : n < 2 ^ 64) : (be 8 n).foldl (fun n x => n * 256 + x.toNat) 0 = n := by
  rw [Properties.NetworkRecords.Bytes.foldl_eq]
  simp [be, Array.range_succ, Nat.shiftRight_eq_div_pow]
  omega

theorem frames?_go (b : ByteArray) : ∀ (xs : List ByteArray) (pre : ByteArray) (fuel : Nat),
    b = pre ++ frame xs → (∀ x ∈ xs, x.size < 2 ^ 64) → xs.length < fuel →
      frames?.go b fuel pre.size = some xs
  | [], pre, fuel, hb, _, hf => by
    obtain ⟨fuel, rfl⟩ : ∃ k, fuel = k + 1 := ⟨fuel - 1, by simp at hf; omega⟩
    rw [frames?.go]
    simp [hb, frame_nil, ByteArray.append_empty]
  | x :: xs, pre, fuel, hb, hs, hf => by
    obtain ⟨fuel, rfl⟩ : ∃ k, fuel = k + 1 := ⟨fuel - 1, by simp at hf; omega⟩
    have hsz : b.size = pre.size + 8 + x.size + (frame xs).size := by
      rw [hb, frame_cons]; simp only [ByteArray.size_append, be_size]; omega
    have e1 : b.extract pre.size (pre.size + 8) = be 8 x.size := by
      have h := @ByteArray.extract_append_size_add' pre (be 8 x.size ++ x ++ frame xs) 0 8 pre.size rfl
      rw [Nat.add_zero] at h
      rw [hb, frame_cons, h, ByteArray.append_assoc, ByteArray.extract_append_eq_left (be_size 8 x.size).symm]
    have e2 : b.extract (pre.size + 8) (pre.size + 8 + x.size) = x := by
      have : b = (pre ++ be 8 x.size) ++ (x ++ frame xs) := by
        rw [hb, frame_cons]; simp only [ByteArray.append_assoc]
      have h := @ByteArray.extract_append_size_add' (pre ++ be 8 x.size) (x ++ frame xs) 0 x.size (pre.size + 8)
        (by simp [be_size])
      rw [Nat.add_zero] at h
      rw [this, h, ByteArray.extract_append_eq_left rfl]
    have hx := hs x List.mem_cons_self
    have hn : (b.extract pre.size (pre.size + 8)).foldl (fun n x => n * 256 + x.toNat) 0 = x.size := by
      rw [e1]; exact be_read hx
    have ih := frames?_go b xs (pre ++ be 8 x.size ++ x) fuel
      (by rw [hb, frame_cons]; simp only [ByteArray.append_assoc])
      (fun y hy => hs y (List.mem_cons_of_mem _ hy)) (by simp at hf; omega)
    rw [show (pre ++ be 8 x.size ++ x).size = pre.size + 8 + x.size by simp [be_size]] at ih
    rw [frames?.go]
    simp only [show pre.size ≠ b.size by omega, ite_false, show pre.size + 8 ≤ b.size by omega, ite_true]
    rw [hn]
    simp only [show pre.size + 8 + x.size ≤ b.size by omega, ite_true, e2, ih, Option.map_some]

/-- **`frames?` reads back what `frame` writes**, each string shorter than `2^64` bytes. -/
theorem frames?_frame (xs : List ByteArray) (h : ∀ x ∈ xs, x.size < 2 ^ 64) : frames? (frame xs) = some xs := by
  have := frame_size xs
  exact frames?_go (frame xs) xs .empty _ (by rw [ByteArray.empty_append]) h (by omega)

/-! ## The boundary -/

theorem coins_frame (xs : List ByteArray) (h : ∀ x ∈ xs, x.size < 2 ^ 64) :
    Boundary.bytes.coins (bitsOf (frame xs)) = some xs := by
  simp only [Boundary.bytes, bytes?_bitsOf, frames?_frame xs h, Option.bind_eq_bind, Option.bind_some]

theorem openings_frame (xs : List ByteArray) (h : ∀ x ∈ xs, x.size < 2 ^ 64) :
    Boundary.bytes.openings (bitsOf (frame xs)) = some xs := coins_frame xs h

theorem mapM_frames? : ∀ (xss : List (List ByteArray)), (∀ xs ∈ xss, ∀ x ∈ xs, x.size < 2 ^ 64) →
    (xss.map frame).mapM frames? = some xss
  | [], _ => rfl
  | xs :: xss, h => by
    rw [List.map_cons, List.mapM_cons, frames?_frame xs (h xs List.mem_cons_self),
      mapM_frames? xss fun ys hy => h ys (List.mem_cons_of_mem _ hy)]
    rfl

theorem roots_frame (xss : List (List ByteArray)) (h : ∀ xs ∈ xss, ∀ x ∈ xs, x.size < 2 ^ 64)
    (h' : ∀ xs ∈ xss, (frame xs).size < 2 ^ 64) :
    Boundary.bytes.roots (bitsOf (frame (xss.map frame))) = some xss := by
  have hf : frames? (frame (xss.map frame)) = some (xss.map frame) :=
    frames?_frame _ fun y hy => by obtain ⟨xs, hxs, rfl⟩ := List.mem_map.1 hy; exact h' xs hxs
  simp only [Boundary.bytes, bytes?_bitsOf, hf, mapM_frames? xss h, Option.bind_eq_bind, Option.bind_some]

end Verity.Constructions.Poub.InGraph
