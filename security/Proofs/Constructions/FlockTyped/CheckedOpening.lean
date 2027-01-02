module
public import Proofs.Constructions.FlockTyped.OracleReads
public import Proofs.Constructions.FlockTyped.DeployedOpeningPaths
public import Proofs.Constructions.FlockTyped.FrameSizes
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Rounds
variable {E D : Type} (low : E → Nat)

private theorem sizes (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    let sch := schedule S.m
    let rs := IOP.requests low sch c
    rs.map Prod.fst = sch ∧ ∀ x ∈ rs, x.2.length = x.1.queries := by
  intro sch rs
  have pos : 0 < sch.length := by
    rw [show sch = schedule S.m from rfl,length_schedule]
    have := levelsAt_ge S.m
    omega
  unfold rs
  rw [IOP.requests_by_level low sch c pos fit.2.1]
  constructor
  · simp [Function.comp_def,List.map_map]
  intro x hx
  obtain ⟨⟨lv,i⟩,mem,rfl⟩ := List.mem_map.mp hx
  obtain ⟨j,hj,eq⟩ := List.mem_iff_getElem.mp mem
  simp only [List.length_zipIdx] at hj
  simp only [List.getElem_zipIdx,Nat.zero_add,Prod.mk.injEq] at eq
  obtain ⟨rfl,rfl⟩ := eq
  have len : c.folds.length = sch.length - 1 := fit.2.1
  have n : ((c.folds.map (·.query)).getD j c.query).queries.length = sch[j].queries := by
    by_cases h : j < c.folds.length
    · have e := (fit.2.2.1 j h).2.2.2.1
      change (c.folds[j]).query.queries.length = (sch.getD j noLevel).queries at e
      simpa [List.getD_eq_getElem?_getD,h,hj] using e
    · have e : c.query.queries.length = (sch.getD (sch.length-1) noLevel).queries := fit.2.2.2.2.1
      rw [← show j = sch.length-1 by omega] at e
      simp only [List.getD_eq_getElem?_getD,List.getElem?_map,List.getElem?_eq_none (Nat.le_of_not_lt h),
        Option.map_none,Option.getD_none]
      simpa [List.getD_eq_getElem?_getD,hj] using e
  have slots : (sch[j].strata.flatMap fun k => (List.range (2 ^ k)).map fun s => (k,s)).length =
      sch[j].queries := by
    rw [List.length_flatMap]
    simpa [Level.strata] using Deployed.strataOf_sum sch[j].d sch[j].queries sch[j].queries le_rfl
  simp only [positions,List.length_map,List.length_zip,slots,n,Nat.min_self]

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] [DecidableEq D]
    (coin : Codec E) (bits : Nat) (width : ∀ x, (coin.encode x).length = bits)
    (digest : Codec D) (db : Nat) (dw : ∀ x, (digest.encode x).length = db)
    (packing : Packing E) (ω : Nat → E) (node : D → D → D) (leaf : List Word → List Bool → D)
    (salt : Nat)
include width dw

/-- A passing opening fixes all cap lengths, lane counts, row widths,
salt lengths and path depths. The table contents can be arbitrary. -/
theorem checked_opening (S : Constraints) (cap : List D) (b : Batched E E S)
    (r : OpeningResponse D E) (c : OpeningCoins E) (o : Openings D) (fit : c.Fit S)
    (pass : (checkOpening ω packing.pack low node leaf salt S cap b r c o).2 = true) :
    cap.length = 2^(levelAt S.m 0).cap ∧
    ((Format.opening coin bits digest db S.m).write r).map List.length = openingBits bits db S.m ∧
    ((Format.queries digest db).write o).length = answersBits db salt (schedule S.m) := by
  rw [checkOpening_levels packing] at pass
  simp only [Bool.and_eq_true] at pass
  obtain ⟨⟨shape,paths⟩,first⟩ := pass
  obtain ⟨hf,hc,ho,hl⟩ := checkFrom_shapes ω low packing.pack _ _ _ _ _ _ _ _ _ _ shape
  have pos : 0 < (schedule S.m).length := by rw [length_schedule]; have := levelsAt_ge S.m; omega
  unfold levelsOf at paths
  rw [checkFrom_levels,IOP.checked_requests low _ _ _ _ pos hf hc] at paths
  obtain ⟨order,dim⟩ := sizes low S c fit
  have len := congrArg List.length order
  rw [List.length_map] at len
  obtain ⟨caps,ans⟩ := answersBits_eq digest db dw node leaf salt (cap :: r.folds.map (·.cap))
    _ o (by rw [List.length_cons,List.length_map,hf,len]; omega) (by omega) dim paths
  rw [order] at ans
  have cs : (cap :: r.folds.map (·.cap)).map List.length =
      (schedule S.m).map (fun lv => 2^lv.cap) := by
    rw [← order,List.map_map]
    exact caps
  have wide (i : Nat) (hi : i < levelsAt S.m) :
      (cap :: r.folds.map (·.cap))[i]?.map List.length = some (2^(levelAt S.m i).cap) := by
    have h := congrArg (fun xs => xs[i]?) cs
    rw [← List.getElem?_map]
    simpa [schedule,hi] using h
  have root := wide 0 (by have := levelsAt_ge S.m; omega)
  simp only [List.getElem?_cons_zero,Option.map_some,Option.some.injEq] at root
  refine ⟨root,openingBits_eq digest db dw coin bits width _ _ (by rwa [length_schedule] at hf)
    hl ?_ ?_ ?_,ans⟩
  · unfold checkFrom at shape
    dsimp only at shape
    simp only [Bool.and_eq_true,beq_iff_eq] at shape
    exact shape.1.1.2
  · intro i hi
    have tall : i < levelsAt S.m := by rw [length_schedule] at hf; omega
    unfold lanesAt
    rw [← schedule_getD _ _ tall]
    cases i with
    | zero =>
      have mem : (r.folds[0],0) ∈ r.folds.zipIdx.take 1 := by
        apply List.mem_iff_getElem.mpr
        exact ⟨0,by simp [hi],by simp⟩
      simpa [Fold.Sends] using List.all_eq_true.mp first _ mem
    | succ i => exact checkFrom_sends ω low packing.pack _ _ _ _ _ _ _ _ _ _ shape _ (by omega) hi
  · intro i hi
    rw [length_schedule] at hf
    have h := wide (i+1) (by omega)
    simpa [hi] using h

end Constructions.FlockTyped.Frame
