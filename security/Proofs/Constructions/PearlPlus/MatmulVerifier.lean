module

public import Proofs.Constructions.PearlPlus.Matmul
public import Proofs.Constructions.PearlPlus.Prove.Product
public import Proofs.Pouw.PearlPlus.Assembly

/-! The verifier recomputes a tile from the original row indices. Compare its
two word arrays and its final conversion directly with the full multiplication. -/

@[expose] public section

set_option autoImplicit false
namespace Constructions.Matmul
open Common Pouw.PearlC Pouw.PearlC.RowCircuit Pouw.PearlPlus.Bridge
open PouwVerifier.PearlPlus
open Verity.Constructions.PearlPlus

private theorem mapM_ofFn {α β : Type} [Inhabited β] {m : Nat}
    {a : Fin m → α} {f : α → Option β} {b : Array β}
    (size : b.size = m) (cells : ∀ i, f (a i) = some b[i.val]!) :
    (Array.ofFn a).mapM f = some b := by
  rw [Array.mapM_eq_mapM_toList, Array.toList_ofFn, SemSim.ofFn_mapM cells,
    Option.map_eq_map, Option.map_some, List.toArray_ofFn]
  congr 1
  refine Array.ext (by rw [Array.size_ofFn, size]) fun i _ hi => ?_
  rw [Array.getElem_ofFn, getElem!_pos b i hi]

/-- Packing a pair of matrices preserves every word, including the sign of zero. -/
theorem checkedWords_eq {m n : Nat} {C U : Matrix (Option Nat) m n} {ch : Words.Checked}
    (hc : ch.c.size = m) (hu : ch.u.size = m)
    (width : ∀ i : Fin m, ch.c[i.val]!.size = n ∧ ch.u[i.val]!.size = n)
    (cells : ∀ (i : Fin m) (j : Fin n), C i j = some (ch.c[i.val]!)[j.val]! ∧
      U i j = some (ch.u[i.val]!)[j.val]!) :
    checkedWords (C, U) = some ch := by
  have read {X : Matrix (Option Nat) m n} {Y : Array (Array Nat)}
      (h : Y.size = m) (w : ∀ i : Fin m, Y[i.val]!.size = n)
      (e : ∀ (i : Fin m) (j : Fin n), X i j = some (Y[i.val]!)[j.val]!) :
      (Array.ofFn X).mapM (fun row => (Array.ofFn row).mapM id) = some Y :=
    mapM_ofFn h fun i => mapM_ofFn (w i) (e i)
  unfold checkedWords
  dsimp only
  rw [read (X := C) hc (fun i => (width i).1) (fun i j => (cells i j).1),
      read (X := U) hu (fun i => (width i).2) (fun i j => (cells i j).2)]
  rfl

namespace FP8

/-- Recompute any ordered selection of rows and columns, including repeats.
Both matrices agree bit for bit. The useful BF16 conversion agrees even if
it fails. The preconditions apply only to the selected inputs. -/
theorem checkedTile {W : Workload} {u : Nat} {A : Codes}
    {challenge : List Nat} {rootB : Nat → List Nat} {salt root : ByteArray}
    {rows cols : List Nat} {wn : Words.FixedNoise} {ops : Words.Ops} {ch : Words.Checked}
    (hc : bytesNat salt = challenge) (hr : bytesNat root = rootB (W.layout.fixedId u))
    (hk : (W.layout.shape u).k ≤ 2 ^ 16)
    (ha : ∀ i ∈ rows, ∀ l < (W.layout.shape u).k, A i l < 2 ^ 32)
    (hb : ∀ j ∈ cols, ∀ l < (W.layout.shape u).k, W.fixed (W.layout.fixedId u) j l < 2 ^ 32)
    (hrows : ∀ i ∈ rows, i < (W.layout.shape u).m ∧ WholeCircuit.Row8OK coreOps (W.layout.shape u).k (A i))
    (hcols : ∀ j ∈ cols, j < (W.layout.shape u).n ∧ WholeCircuit.Row8OK coreOps (W.layout.shape u).k
      (W.fixed (W.layout.fixedId u) j))
    (hnoise : Words.fixedNoise salt root (W.layout.shape u).k = .ok wn)
    (hprod : Prove.product salt root wn u (W.layout.shape u).k
      rows (rows.map (rowBytesOf A (W.layout.shape u).k))
      cols (cols.map (rowBytesOf (W.fixed (W.layout.fixedId u)) (W.layout.shape u).k)) = .ok (ops, ch)) :
    let I (x : Fin rows.length) : Fin (W.layout.shape u).m := ⟨rows[x.val]!, (hrows _ (SemSim.get!_mem x.isLt)).1⟩
    let J (y : Fin cols.length) : Fin (W.layout.shape u).n := ⟨cols[y.val]!, (hcols _ (SemSim.get!_mem y.isLt)).1⟩
    let (Y, C, U) := forcedMatmul hopper rootB W u challenge A
    checkedWords (tile I J C, tile I J U) = some ch ∧
    ∀ x y, Y (I x) (J y) = Rule.yOf (ch.u[x.val]!)[y.val]! ops.a.alpha[x.val]! ops.b.alpha[y.val]! := by
  intro I J
  unfold Prove.product at hprod
  obtain ⟨o, henc, hprod⟩ := WordsSim.bind_ok hprod
  obtain ⟨c, hcheck, hprod⟩ := WordsSim.bind_ok hprod
  obtain ⟨ho, hch⟩ := Prod.mk.inj (WordsSim.pure_ok hprod)
  subst o c
  let sh := W.layout.shape u
  let B := W.fixed (W.layout.fixedId u)
  let z := NoiseSha512.unitNoise challenge (rootB (W.layout.fixedId u)) sh u A
  let a := addNoise hopper z.EA z.FA (wordsVal sh.m sh.k A)
  let b := addNoise hopper z.EB z.FB (wordsVal sh.n sh.k B)
  let result := forcedMatmul hopper rootB W u challenge A
  have cells (x : Fin rows.length) (y : Fin cols.length) :
      result.2.1 (I x) (J y) = some (ch.c[x.val]!)[y.val]! ∧
      result.2.2 (I x) (J y) = some (ch.u[x.val]!)[y.val]! ∧
      result.1 (I x) (J y) = Rule.yOf (ch.u[x.val]!)[y.val]! ops.a.alpha[x.val]! ops.b.alpha[y.val]! := by
    obtain ⟨hi, hA⟩ := hrows _ (SemSim.get!_mem x.isLt)
    obtain ⟨hj, hB⟩ := hcols _ (SemSim.get!_mem y.isLt)
    obtain ⟨hk32, α, β, C, U⟩ := SemSim.tileWords peelARow peelBRow hc hr hk ha hb hnoise henc hcheck
      x.isLt hi hA y.isLt hj hB
    have corrected : result.2.2 (I x) (J y) = some (ch.u[x.val]!)[y.val]! :=
      (congrFun (congrFun (removeNoise_eq hopper hk32 a b) (I x)) (J y)).trans U
    refine ⟨?_, corrected, ?_⟩
    · change dot hopper (a.codes (I x)) (b.codes (J y)) = _
      rw [dot, ite_eq_left hk32]
      exact C
    · change (result.2.2 (I x) (J y)).bind (fun w => Rule.yOf w (a.scale (I x)) (b.scale (J y))) = _
      rw [corrected, α, β]
      rfl
  obtain ⟨hA, hB, hP⟩ := Pouw.PearlPlus.Assembly.encode_shape (List.length_map _) (List.length_map _) henc
  obtain ⟨hC, hU, widths⟩ := Pouw.PearlPlus.Assembly.checked_shape hcheck
  refine ⟨checkedWords_eq (hC.trans hA) (hU.trans hA) (fun x => ?_)
    (fun x y => ⟨(cells x y).1, (cells x y).2.1⟩), fun x y => (cells x y).2.2⟩
  obtain ⟨c, v⟩ := widths x.val (x.isLt.trans_eq hA.symm)
  exact ⟨c.trans hB, v.trans hP⟩

end FP8
end Constructions.Matmul
