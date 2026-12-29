import Proofs.Constructions.PearlPlus.Matmul
import Definitions.Pouw.PearlC.Sm120
import constructions.Common.Response

/-! Arithmetic regression cases independent of the protocol's minimum workload sizes. -/

set_option autoImplicit false
namespace Constructions.Matmul
open Common Pouw.Fp8Atom Pouw.PearlC
open PouwVerifier.PearlPlus.Rule (yOf H200_Y)

namespace INT
-- Three terms, d = 2. The second response includes the shorter last block.
#guard
  let A : Matrix ℤ 1 3 := fun _ i => #v[1,2,3][i]
  let B : Matrix ℤ 3 1 := fun i _ => #v[4,5,6][i]
  let E : Matrix ℤ 1 1 × Matrix ℤ 1 3 := (fun _ _ => 1, fun _ _ => 1)
  let F : Matrix ℤ 3 1 × Matrix ℤ 1 1 := (fun _ _ => 1, fun _ _ => 1)
  let (Y, T) := noisyMatmul 2 E F A B
  Y 0 0 == 32 && (List.ofFn fun t => T t 0 0) == [28,56]

end INT

private def hopper : FP8.GroupSum := ⟨hopperE4m3K32, by decide⟩
private def ada : FP8.GroupSum := ⟨adaE4m3K32, by decide⟩
private def blackwell : FP8.GroupSum := ⟨sm120E4m3, by decide⟩

-- An omitted half-step, an extra group and an empty group are each invalid.
example (a : FP8.GroupSum) :
    a.val.groups ≠ [16] ∧ a.val.groups ≠ [32, 16] ∧ a.val.groups ≠ [32, 0] := by
  obtain ⟨sum, pos⟩ := a.property
  exact ⟨fun h => by simp [h] at sum, fun h => by simp [h] at sum, fun h => by simp [h] at pos⟩

-- The products are 256 × 256, −256 × 256 and 1 × 1 at indices 0, 1 and 16.
-- Ada cancels the large pair before the second group adds 1.
private def x (i : Fin 32) : Code :=
  match i.val with
  | 0 => 0x78
  | 1 => 0xf8
  | 16 => 0x38
  | _ => 0
private def y (i : Fin 32) : Code := if i.val = 1 then 0x78 else x i

#guard FP8.dot hopper x y == some 0
#guard FP8.dot ada x y == some 0x3f800000
#guard FP8.dot blackwell x y == some 0x3f800000

-- The same 64-term dot product on each format, using nonzero noise.
private def X : Matrix ℚ 1 64 := fun _ _ => 1
private def Z8 : Noise 1 1 64 32 :=
  ⟨fun _ _ => 0x38, fun _ _ => 0x38, fun _ _ => 0x38, fun _ _ => 0x38⟩
private def Z4 : Lines4 1 1 64 :=
  ⟨fun _ _ => 2, fun _ _ => 2, fun _ _ => 2, fun _ _ => 2⟩

-- Check both FP32 words, the BF16 output and the deployed C-then-U byte order.
open PouwVerifier.PearlPlus.Words in
#guard
  let result := FP8.noisyMatmul hopper Z8 X (flip X)
  let (Y, T) := result |> mapResponse checkedWords
  let (C, U) := result.2
  let bytes := le32s #[1225785344, 1225015296]
  (U 0 0, Y 0 0, C 0 0) == (some 1225015296, some 0x4287, some 1225785344) &&
    T.map leaf == some (Flock.HmRow.segDigest 64 bytes)

#guard
  let (Y,C,U) := FP4.noisyMatmul yOf Z4 X (flip X)
  (U 0 0, Y 0 0, C 0 0) == (some 1288839168, some 0x4274, some 1292894208)

-- Neither missing word can silently become a zero in the digest.
#guard (checkedWords (m := 1) (n := 1) (fun _ _ => some 0, fun _ _ => none)).isNone
#guard (checkedWords (m := 1) (n := 1) (fun _ _ => none, fun _ _ => some 0)).isNone

-- The four H200 captures for the verifier's conversion and two failures.
#guard H200_Y.all (fun (u,a,b,y) => yOf u a b == some y)
#guard yOf 0x3f800000 0 0x3f800000 == none
#guard yOf 0x7f7fffff 0x3f800000 0x3f800000 == none

-- A missing block, a partial instruction and a truncated tail all fail.
private def E : FP4.Block := ⟨List.replicate 16 1, 56, by simp⟩
#guard FP4.dot 64 (fun _ => none) (fun _ => some E) == none
#guard FP4.dot 48 (fun _ => some E) (fun _ => some E) == none
#guard FP4.dot 65 (fun _ => some E) (fun _ => some E) == none
#guard FP8.dot (k := 33) hopper (fun _ => 0) (fun _ => 0) == none

-- The concrete constructors derive exactly the factors in the protocol definitions.
section
variable {Q R : Type} (H : Q → R) (W : Workload) (unit : Nat) (challenge : List Nat)
  (A : Codes) (rootA : List Nat → Nat → Codes → List Nat) (rootB : Nat → List Nat)

example (base : PearlCSem Q R (List Nat)) :
    let sh := W.layout.shape unit
    let B := W.fixed (W.layout.fixedId unit)
    let factors := (sha512Sem base id rootB).noise H challenge W unit A
    FP8.forcedMatmul hopper rootB W unit challenge A =
      FP8.noisyMatmul hopper factors (wordsVal sh.m sh.k A) (flip (wordsVal sh.n sh.k B)) := rfl

example (base : Fp4Sem Q R (List Nat)) :
    let sh := W.layout.shape unit
    let B := W.fixed (W.layout.fixedId unit)
    let factors := (sha512Fp4Sem base id rootA rootB).lines H challenge W unit A
    FP4.forcedMatmul yOf rootA rootB W unit challenge A =
      FP4.noisyMatmul yOf factors (wordsVal sh.m sh.k A) (flip (wordsVal sh.n sh.k B)) := rfl

end
end Constructions.Matmul
