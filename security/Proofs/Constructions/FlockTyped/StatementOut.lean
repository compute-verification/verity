module

public import Proofs.Constructions.FlockTyped.DeployedConstraints
public import verity.protocols.Encoding

/-! **Constraints as a deployed statement** (`stmtOut`): one block with no range, every row a pair of Δ, the regions
written as bytes. The constraints it stands for are the given ones (`constraintsOf_stmtOut`), so what `verifyBytes_iff`
says of a deployed statement can be read at a circuit statement's constraints. No circuit file sets this statement up:
the deployed setup lays a block out in ranges, and refuses blocks this one allows. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity FlockSoundness FlockSoundness.Refine
open _root_.Flock (Stmt PT_LOCAL)

/-! ## The rows, as Δ -/

/-- Rows as Δ's pairs (row, column), each row's columns last first, the order `deltaRows` reads back. -/
def deltaOf {n : ℕ} (rows : Fin n → List (Fin n)) : Array (ℕ × ℕ) :=
  ((List.finRange n).flatMap fun i => (rows i).reverse.map fun c => (i.val, c.val)).toArray

theorem getD_deltaRows (l : List (ℕ × ℕ)) : ∀ (a : Array (List ℕ)) (i : ℕ), i < a.size →
    (l.foldl (fun rows ic => rows.modify ic.1 (ic.2 :: ·)) a).getD i [] =
      ((l.filter (·.1 = i)).map (·.2)).reverse ++ a.getD i [] := by
  induction l with
  | nil => intro a i _; simp
  | cons p l ih =>
    intro a i hi
    rw [List.foldl_cons, ih _ i (by simpa using hi)]
    by_cases h : p.1 = i
    · subst h; simp [Array.getD, hi, Array.getElem_modify]
    · simp [Array.getD, hi, h, Array.getElem_modify]

theorem deltaRows_deltaOf {n : ℕ} (rows : Fin n → List (Fin n)) (i : Fin n) :
    (deltaRows n (deltaOf rows)).getD i.val [] = (rows i).map Fin.val := by
  unfold deltaRows deltaOf
  rw [getD_deltaRows _ _ _ (by simp)]
  have pick : ∀ L : List (Fin n), L.Nodup →
      ((L.flatMap fun j => (rows j).reverse.map fun c => (j.val, c.val)).filter (·.1 = i.val)) =
        if i ∈ L then (rows i).reverse.map fun c => (i.val, c.val) else [] := by
    intro L distinct
    induction L with
    | nil => simp
    | cons j L ih =>
      rw [List.nodup_cons] at distinct
      rw [List.flatMap_cons, List.filter_append, ih distinct.2]
      by_cases h : j = i
      · subst h; simp [distinct.1, List.filter_map, Function.comp_def]
      · have h' : j.val ≠ i.val := fun e => h (Fin.ext e)
        simp [Ne.symm h, h', List.filter_map, Function.comp_def]
  rw [List.toList_toArray, pick _ (List.nodup_finRange n)]
  simp [Function.comp_def]

theorem place_values {N : ℕ} (l : List (Fin N)) : place ⟨N, rfl⟩ 0 (l.map Fin.val) [] = l := by
  induction l with
  | nil => rfl
  | cons c l ih => simp [place, ih]

/-! ## The regions, as bytes -/

/-- A typed region as a deployed one: its bits as bytes, each byte's least significant first. -/
def regionOut {kLog blocksLog : ℕ} (R : Region kLog blocksLog) : _root_.Flock.Region where
  name := ""
  free := (R.free.map Fin.val).toArray
  mask := R.fixed
  fixed := R.fixed
  bytes o := if h : o < 2 ^ blocksLog then Bits.toBytes (R.bits ⟨o, h⟩) else .empty

theorem regionOut_wf {kLog blocksLog : ℕ} (R : Region kLog blocksLog) : RegionWF kLog (regionOut R) where
  free_lt b hb := by
    obtain ⟨j, -, rfl⟩ := List.mem_map.mp (by simpa only [regionOut, List.toList_toArray] using hb)
    exact j.isLt
  nodup := by
    simpa only [regionOut, List.toList_toArray] using R.distinct.map Fin.val_injective
  free_size := by simpa [regionOut, PT_LOCAL] using R.few

theorem region_ext {kLog blocksLog : ℕ} {R T : Region kLog blocksLog} (free : R.free = T.free)
    (fixed : R.fixed = T.fixed) (bits : ∀ o i j, i.val = j.val → R.bits o i = T.bits o j) : R = T := by
  cases R; cases T
  cases free; cases fixed
  congr 1
  funext o i
  exact bits o i i rfl

theorem shifted_bit (v : BitVec 8) (r : Fin 8) :
    ((UInt8.ofBitVec v >>> r.val.toUInt8) % 2 == 1) = v.getLsbD r.val := by
  revert v r; decide +kernel

/-- A bit of a byte string, as `region` reads it. -/
theorem toBytes_bit {n : ℕ} (f : Bits n) (i : Fin n) :
    (((Bits.toBytes f).get! (i.val / 8) >>> (i.val % 8).toUInt8) % 2 == 1) = f i := by
  have inside : i.val / 8 < (n + 7) / 8 := by omega
  have read : (Bits.toBytes f).get! (i.val / 8) = (Bits.toBytes f).data[i.val / 8]'(by simpa [Bits.toBytes]) := by
    simp [ByteArray.get!, Bits.toBytes, inside]
  rw [read]
  simp only [Bits.toBytes, Array.getElem_ofFn]
  rw [shifted_bit _ ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩, BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE]
  have low : i.val % 8 < 8 := Nat.mod_lt _ (by decide)
  have whole : i.val / 8 * 8 + i.val % 8 = i.val := Nat.div_add_mod' _ _
  simp only [List.getD_eq_getElem?_getD, List.getElem?_ofFn, low, ↓reduceDIte, Option.getD_some, whole, i.isLt]

theorem region_regionOut {kLog blocksLog : ℕ} (R : Region kLog blocksLog) :
    region kLog blocksLog (regionOut R) (regionOut_wf R) = R := by
  refine region_ext (List.map_injective_iff.mpr Fin.val_injective ?_) (Nat.and_self _) fun o i j e => ?_
  · refine (free_map _ _).trans ?_
    simp [regionOut]
  · simp only [region, regionOut, o.isLt, ↓reduceDIte, e]
    exact toBytes_bit _ j

/-! ## The statement -/

/-- **Constraints as a deployed statement** that no circuit file sets up: no range, every row in Δ, one instance's
    layout left empty; under hm96 with SHA-512, retaining its rounds. -/
def stmtOut (S : Constraints) : Stmt :=
  { (default : Stmt) with
    tags := { (default : _root_.Flock.Tags) with retainRounds := true, hm96Rows := true }
    c := { (default : _root_.Flock.Circuit) with kLog := S.kLog }
    nbl := S.blocksLog
    m := S.kLog + S.blocksLog
    mPts := PT_LOCAL + S.blocksLog
    pin := S.pin.val
    regions := (S.regions.map regionOut).toArray
    da := deltaOf S.rowsA
    db := deltaOf S.rowsB
    sigma := ⟨#[0]⟩
    merkle := .hm96Sha512 }

theorem stmtOut_ranges (S : Constraints) : (stmtOut S).c.ranges.toList = [] := rfl

theorem stmtOut_wf (S : Constraints) : StmtWF (stmtOut S) ∧ RegionsWF (stmtOut S) :=
  ⟨⟨S.six, Nat.le_add_right _ _, S.pin.isLt, fun r hr => by simp [stmtOut_ranges] at hr⟩,
    ⟨rfl, rfl, fun reg hr => by
      obtain ⟨R, -, rfl⟩ := List.mem_map.mp (by simpa only [stmtOut, List.toList_toArray] using hr)
      exact regionOut_wf R⟩⟩

theorem row_stmtOut (S : Constraints) (rows : Fin (2 ^ S.kLog) → List (Fin (2 ^ S.kLog)))
    (row : _root_.Flock.Kind → ℕ → List ℕ) (i : Fin (2 ^ S.kLog)) :
    statementRow S.kLog (sideOf (stmtOut S) row (deltaOf rows)) i = rows i := by
  change place ⟨2 ^ S.kLog, rfl⟩ 0 ((deltaRows (2 ^ S.kLog) (deltaOf rows)).getD i.val []) [] = rows i
  rw [deltaRows_deltaOf, place_values]

theorem regions_regionOut {kLog blocksLog b : ℕ} (e : b = blocksLog) (l : List (Region kLog blocksLog))
    (h : ∀ reg ∈ l.map regionOut, RegionWF kLog reg) : HEq ((l.map regionOut).pmap (region kLog b) h) l := by
  subst e
  refine heq_of_eq ?_
  induction l with
  | nil => rfl
  | cons R l ih => exact congrArg₂ List.cons (region_regionOut R) (ih _)

/-- Constraints whose rows and regions are S's are S; b is S's blocks, computed another way. -/
theorem constraints_ext {S : Constraints} {b : ℕ} (e : b = S.blocksLog)
    {A B : Fin (2 ^ S.kLog) → List (Fin (2 ^ S.kLog))} {regions : List (Region S.kLog b)} (hA : A = S.rowsA)
    (hB : B = S.rowsB) (hr : HEq regions S.regions) : (⟨S.kLog, b, S.six, A, B, S.pin, regions⟩ : Constraints) = S := by
  subst e hA hB; cases hr; rfl

/-- **The constraints `stmtOut` stands for are the ones it was written from.** No hypothesis. -/
theorem constraintsOf_stmtOut (S : Constraints) : constraintsOf (stmtOut S) (stmtOut_wf S).1 (stmtOut_wf S).2 = S :=
  constraints_ext (S := S) (Nat.add_sub_cancel_left ..) (funext fun i => row_stmtOut S S.rowsA _ i)
    (funext fun i => row_stmtOut S S.rowsB _ i)
    (regions_regionOut (Nat.add_sub_cancel_left ..) S.regions _)

end Constructions.FlockTyped.Deployed
