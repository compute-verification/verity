module

public import verity.runtime.Circuit
public import verity.circuits.Serialization
public import constructions.Common.WordBits
public import Proofs.Constructions.FlockTyped.WordPacking

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity.Circuit Common.Word64
open _root_.Flock (F128)

namespace Coordinates
def slices (n width : Nat) (mask : UInt64) : Vector (Code Pair Limb) (2*n) :=
  Vector.ofFn fun i =>
    let p := slice (decide (n ≤ i.val)) (width * (if i.val < n then i.val else i.val - n)) mask
    (Program.deserialize p.serialize).getD p

def extract {n : Nat} (ps : Vector (Code Pair Limb) n) (x : F128) (i : Fin n) :=
  Program.evaluate (@eval) (· != 0) ps[i.val] (Sum.elim (fun _ => x.lo) (fun _ => x.hi)) 0

private theorem extract_eq (n width : Nat) (mask : UInt64) (x : F128) (i : Fin (2*n)) :
    extract (slices n width mask) x i =
      if i.val < n then (x.lo >>> (width * i.val).toUInt64) &&& mask
      else (x.hi >>> (width * (i.val - n)).toUInt64) &&& mask := by
  simp only [extract, slices, Vector.getElem_ofFn, Program.deserialize_serialize,
    Option.getD_some, ← Program.run_eq_evaluate]
  have h := slice_eq (decide (n ≤ i.val)) (width * (if i.val < n then i.val else i.val - n))
    mask x.lo x.hi
  unfold run at h
  erw [h]
  by_cases lt : i.val < n
  · simp [lt, Nat.not_le.mpr lt]
  · simp [lt, Nat.le_of_not_lt lt]

def bitPrograms := slices 64 1 1
def bytePrograms := slices 8 8 255

def fieldBit (x : F128) (i : Fin 128) := extract bitPrograms x i == 1

theorem fieldBit_eq (x : F128) (i : Fin 128) : fieldBit x i = x.bit i.val := by
  unfold fieldBit bitPrograms
  rw [extract_eq, F128.bit, Nat.one_mul, Nat.one_mul]
  split <;> rfl

theorem fieldByte_eq (x : F128) (i : Fin 16) :
    (extract bytePrograms x i).toNat = x.byte i.val := by
  unfold bytePrograms
  rw [extract_eq, F128.byte]
  split <;> rfl

end Coordinates
open Coordinates

def circuitPacking : Packing F128 where
  bit := fieldBit
  byte x i := ⟨(extract bytePrograms x i).toNat, by rw [fieldByte_eq]; exact x.byte_lt i.val⟩
  byte_bit x j k := by
    change (extract bytePrograms x j).toNat.testBit k.val = _
    rw [fieldByte_eq, fieldBit_eq]
    exact x.testBit_byte j.isLt k.isLt
  basis := packing.basis

theorem circuitPacking_eq : circuitPacking = packing := by
  unfold circuitPacking packing
  congr 1
  · exact funext fun x => funext (fieldBit_eq x)
  · exact funext fun x => funext fun i => Fin.ext (fieldByte_eq x i)

end Constructions.FlockTyped.Deployed
