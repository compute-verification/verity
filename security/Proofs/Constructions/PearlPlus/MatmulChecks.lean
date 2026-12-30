module

public import Proofs.Constructions.PearlPlus.MatmulVerifier
public import Definitions.Pouw.PearlC.Sm120
public import constructions.Common.Response
public import constructions.Common.Exchange
meta import Proofs.Constructions.PearlPlus.MatmulVerifier
meta import Definitions.Pouw.PearlC.Sm120
meta import constructions.Common.Response

/-! Arithmetic regression cases independent of the protocol's minimum workload sizes. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Constructions.Matmul
open Common Pouw.Fp8Atom Pouw.PearlC
open PouwVerifier.PearlPlus.Rule (yOf H200_Y)

-- Resolve the declared instance here. Only the activation varies in this protocol.
section
variable {Q R S D : Type} (oracle : Q → R) (W : Pouw.Workload) (u : Nat)
    (commit : Pouw.Mat → D) (issue : S → D → S) (A : Pouw.Mat) (r : S)

example (P : Pouw.D1.Params Q R S) :
    let sh := W.layout.shape u
    let w := W.layout.fixedId u
    let compute := fun c a => d1 P oracle u w c (m := sh.m) (k := sh.k) (n := sh.n) ⟨a⟩ ⟨W.fixed w⟩
    (runExchange commit issue compute A r).2.map Prod.fst =
      some (INT.restrict sh.m sh.n (P.refOut oracle (issue r (commit A)) W u A)) := by
  intro sh w compute
  rw [runExchange_result, Option.map_some]
  exact congrArg some (d1_reference P oracle (issue r (commit A)) W u A).1

example (P : Pouw.NCP.Params Q R S) :
    let sh := W.layout.shape u
    let w := W.layout.fixedId u
    let compute := fun c a => ncp P oracle u w c (m := sh.m) (k := sh.k) (n := sh.n) ⟨a⟩ ⟨W.fixed w⟩
    (runExchange commit issue compute A r).2.map Prod.snd =
      some (fun t : Fin (Pouw.D1.nSegments P.d (3 * sh.k)) =>
        INT.restrict sh.m sh.n (P.YU 128 oracle (issue r (commit A)) W u A t)) := by
  intro sh w compute
  rw [runExchange_result, Option.map_some]
  exact congrArg some (funext (ncp_reference P oracle (issue r (commit A)) W u A).2)
end

-- Hold the activation, weight and challenge fixed. D1 may vary the weight
-- noise by instance. Route U reuses it until the weight ID changes.
#guard
  let A : Operand ℤ 1 1 := ⟨fun _ _ => 2⟩
  let B : Operand ℤ 1 1 := ⟨fun _ _ => 3⟩
  let p : Pouw.D1.Params Nat Nat Nat :=
    { r := 1, d := 1, qAct := fun _ _ _ _ => [], qWt := fun _ i w => [i+w]
      expAct := fun _ _ _ => (fun _ _ => 0, fun _ _ => 0)
      expWt := fun _ xs => (fun _ _ => Int.ofNat (xs.headD 0), fun _ _ => 1)
      Wref := fun _ _ => 0 }
  let q : Pouw.NCP.Params Nat Nat Nat :=
    { d := 1, qAct := p.qAct, qWt := fun _ w => [w], expAct := fun _ _ _ _ => 0
      expWt := p.expWt, Wref := p.Wref }
  let first i := d1 p id i 7 0 A B
  let second i w := ncp q id i w 0 A B
  let values {d : Nat} (z : Matrix ℤ 1 1 × (Fin d → Matrix ℤ 1 1)) :=
    (z.1 0 0, List.ofFn fun t => z.2 t 0 0)
  values (first 0) == (6, [20]) && values (first 1) == (6, [22]) &&
    values (second 0 7) == (6, [148, -372, 6]) && values (second 0 7) == values (second 1 7) &&
    values (second 0 8) == (6, [278, -372, 6])

section
variable {D : Type} {m k n : Nat} (instanceId : Nat) (rootB : List Nat)
    (A : Operand Nat m k) (B : Operand Nat k n)
    (commit : Operand Nat m k → D) (issue : List Nat → D → List Nat) (r : List Nat)

example (params : FP8.GroupSum) :
    let forcedMatmul := pearlFP8 params instanceId rootB
    let compute := fun c x => forcedMatmul c x B |> mapResponse checkedWords
    (runExchange commit issue compute A r).2.bind Prod.snd =
      checkedWords (forcedMatmul (issue r (commit A)) A B).2 := by
  intro forcedMatmul compute
  rw [runExchange_result]
  rfl

example (params : FP4.Params) :
    let replies := fun p => (runExchange commit issue (fun c a => pearlFP4 p instanceId rootB c a B) A r).2.map Prod.snd
    replies params = replies {params with unscale := yOf} := by
  intro replies
  unfold replies
  rw [runExchange_result, runExchange_result, Option.map_some, Option.map_some]
  exact congrArg some (pearlFP4_response_eq params yOf instanceId rootB (issue r (commit A)) A B)
end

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

open FP8 (hopper)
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

-- Recompute a non-square tile with reversed columns and a repeated row.
-- Check both word arrays against the full product, then the little-endian BF16
-- values [[384,127.5], [193,64.5], [384,127.5]].
open Pouw.PearlPlus.Bridge PouwVerifier.PearlPlus Verity.Constructions.PearlPlus in
#guard
  let check : Except String Bool := do
    let challenge := ByteArray.mk ((Array.range 32).map Nat.toUInt8)
    let root := ByteArray.mk (Array.replicate 32 1)
    let k := 128
    let A : Codes := fun i _ => if i == 0 then 0x3f800000 else 0x40000000
    let B : Codes := fun j _ => if j == 0 then 0x3f000000 else 0x3fc00000
    let noise ← Words.fixedNoise challenge root k
    let run (rows cols : List Nat) := Prove.product challenge root noise 0 k
      rows (rows.map (rowBytesOf A k)) cols (cols.map (rowBytesOf B k))
    let full ← run [0, 1] [0, 1]
    let rows := [1, 0, 1]
    let cols := [1, 0]
    let part ← run rows cols
    let cut := Prove.Product.tile full rows cols
    let y ← Prove.Product.y part rows.length
    return cut.c == part.2.c && cut.u == part.2.u &&
      y.data == #[192, 67, 255, 66, 65, 67, 129, 66, 192, 67, 255, 66]
  check.toOption == some true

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

end Constructions.Matmul
