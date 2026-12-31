module

public import security.Proofs.Accounting.Compute.Sampling
public import evidence.Examples.Rounds.Declaration
public import security.Proofs.Finite

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Rounds.Examples.Declaration
open Verity

-- The only prover messages are the declaration and one reply per repetition.
private def replay (g : RoundList Input) (d : Message) (t u : Option Message)
    (a c : Bits 2) (b e : Bits 3) : Option Message :=
  let history := g.interact (m := Except String) fun i r xs =>
    if r.party == "P" then pure (if i == 0 then some d else if i == 2 then t else u)
    else r.respond (fun {_ _} req => match req with
      | .witness | .blind _ => pure none
      | .first extra => pure (some (List.ofFn (if extra then c else a)))
      | .second extra => pure (some (List.ofFn (if extra then e else b)))) xs
  history.toOption.bind fun h => h.back?.join

set_option maxHeartbeats 3000000 in
/-- Fix the declaration before sampling. A verdict of one in the padded
    run is exactly a one in the selected member plus canonical padding.
    Replies may be arbitrary, malformed or absent. -/
theorem padded_iff (d : Message) (t u : Option Message) (a c : Bits 2) (b e : Bits 3) :
    replay padded d t u a c b e = some [true] ↔
      replay (inner d) d t u a c b e = some [true] ∧ (again d = true ∨ u = some filler) := by
  unfold inner
  cases t with
  | none =>
    have missing : replay padded d none u a c b e = none := by with_unfolding_all rfl
    rw [missing]
    cases u <;> cases h : again d <;> change none = some [true] ↔ none = some [true] ∧ _ <;> simp
  | some t =>
    cases u with
    | none =>
      have missing : replay padded d (some t) none a c b e = none := by with_unfolding_all rfl
      rw [missing]
      cases h : again d
      · change none = some [true] ↔ _
        simp
      · change none = some [true] ↔ none = some [true] ∧ _
        simp
    | some u =>
      let first := [d,List.ofFn a,t,List.ofFn b]
      let second := [d,List.ofFn c,u,List.ofFn e]
      let extra := [again d] == [true]
      let widths := (d.length == 12 && true) && ((t.length == 7 && true) &&
        ((u.length == 7 && (extra || u == filler)) && true))
      let last := if extra then [verify false second] else [verify false first]
      have actual : replay padded d (some t) (some u) a c b e =
          some [widths && ([policy d && [verify false first] == [true] && last == [true]] == [true])] :=
        by with_unfolding_all rfl
      rw [actual]
      have decl : policy d → d.length = 12 := by simp [policy]; grind
      have one : verify false first → t.length = 7 := by simp [verify,first]; grind
      have two : verify false second → u.length = 7 := by simp [verify,second]; grind
      cases h : again d
      · change _ ↔ some [policy d && !again d && verify false first] = some [true] ∧ _
        have pad : filler.length = 7 := rfl
        simp [widths,last,extra,h]
        grind
      · change _ ↔ some [policy d && again d && verify false first && verify false second] =
          some [true] ∧ _
        simp [widths,last,extra,h]
        grind

/-- Each history fixes a declaration before sampling. Count a positive
    verdict with at least two incorrect chains as a failure. Given the
    one-repetition bounds, including after every successful first transcript,
    the policy bounds failures by 896 out of 1024 across all histories. -/
theorem uniform {H : Type} (histories : List H) (d : H → Message)
    (first : H → Nat → Prop) (failure : H → Nat × Nat → Prop)
    (requires : ∀ h p, failure h p → policy (d h) = true ∧ first h p.1)
    (before : ∀ h, policy (d h) = true → hits (List.range 32) (first h) ≤ maxUndetected (d h))
    (after : ∀ h r, first h r → again (d h) = true →
        hits (List.range 32) (fun s => failure h (r,s)) ≤ maxUndetected (d h)) :
    hits (histories.flatMap fun h =>
      ((List.range 32).flatMap fun r => (List.range 32).map (Prod.mk r)).map (Prod.mk h))
      (fun x => failure x.1 x.2) ≤ histories.length * 896 := by
  refine hits.sequential histories _ (fun h => policy (d h) = true) _
    List.countP_le_length (fun w yes => (requires _ _ yes).1) ?_
  intro h ok
  have initial := before h ok
  have prior := fun w yes => (requires h w yes).2
  by_cases extra : again (d h) = true
  · refine Nat.le_trans (hits.sequential _ _ _ _ initial prior (fun r hr => after h r hr extra)) ?_
    exact of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2
  · have small : maxUndetected (d h) ≤ 28 := by simpa [again,threshold,ErrorRate.allowance] using extra
    refine Nat.le_trans (hits.sequential _ _ _ _ initial prior (l := 32) ?_)
      (Nat.mul_le_mul_right 32 small)
    intro r _
    exact Nat.le_trans List.countP_le_length (Nat.le_of_eq List.length_range)

open Security

-- The same comparison runs in the verifier. Even an arbitrary reply
-- chosen after seeing the chain must disagree at some adjacent pair.
theorem change (n : Nat) (positive : 0 < n) (t : Message) :
    ∃ k : Fin n, atIndex n t true k.val ≠ atIndex n t true (k.val+1) := by
  apply Classical.byContradiction
  intro none
  have h (k : Fin n) : atIndex n t true k.val = atIndex n t true (k.val+1) :=
    Classical.byContradiction fun ne => none ⟨k,ne⟩
  have same (j : Nat) (hj : j ≤ n) : atIndex n t true j = some false := by
    induction j with
    | zero => simp [atIndex]
    | succ j ih => exact (h ⟨j,hj⟩).symm.trans (ih (by omega))
  have impossible := same n (Nat.le_refl n)
  simp [atIndex, Nat.ne_of_gt positive] at impossible

private theorem checked (s : SPOT.Table Nat Nat Nat) (d : Message)
    (positive : ∀ i, 0 < s.children i) (reply : Nat → Message) :
    hits s.pairs (fun w => checkChildren s d (reply w.1) w = true) ≤ s.undetected (output d) := by
  let bad := fun a i (k : Fin (s.children i)) =>
    let f := atIndex (s.children i) (reply a) (output d i)
    f k.val ≠ f (k.val+1)
  have forced : ∀ a ∈ s.first, ∀ i ∈ s.stageOne a, output d i = true → ∃ k, bad a i k := by
    intro a _ i _ mark
    unfold bad
    rw [mark]
    exact change _ (positive i) _
  refine Nat.le_trans (hits.mono _ ?_) (undetected_bound s (output d) bad forced)
  intro w yes i hi ne
  exact ne (eq_of_beq (Bool.and_eq_true_iff.mp (List.all_eq_true.mp yes i hi)).2)

/-- Fresh challenges, the same declared outputs. The second reply may
    depend on the entire first sample and the new first-stage challenge. -/
theorem joint (s u : SPOT.Table Nat Nat Nat) (d : Message)
    (hs : ∀ i, 0 < s.children i) (hu : ∀ i, 0 < u.children i)
    (first : Nat → Message) (second : Nat × Nat → Nat → Message) :
    hits (s.pairs.flatMap fun w => u.pairs.map (Prod.mk w)) (fun p =>
      checkChildren s d (first p.1.1) p.1 = true ∧
      checkChildren u d (second p.1 p.2.1) p.2 = true) ≤
        s.undetected (output d) * u.undetected (output d) := by
  refine hits.sequential _ _ _ _ (checked s d hs first) (fun _ h => h.1) ?_
  intro w _
  exact Nat.le_trans (hits.mono _ (fun _ h => h.2)) (checked u d hu (second w))

-- Once an incorrect output is fixed, an incorrect gate must occur
-- somewhere. Check the coverage of each possible position.
private theorem cost (d : Message) (a : Nat) (adjacent : Bool) :
    (if adjacent then 2 else 1) ≤ SPOT.Table.minDetections (design adjacent d) a := by
  let count := fun (e : Fin 4) =>
    (((List.finRange (2^e.val)).map fun k =>
      (List.range 8).countP fun r => (select adjacent e r).contains k).min?).getD 0
  have all : ∀ e : Fin 4, (if adjacent then 2 else 1) ≤ count e := by
    unfold count
    cases adjacent <;> decide
  simpa only [count,SPOT.Table.minDetections,SPOT.Table.detectionCounts,design,
    List.flatMap_cons,List.flatMap_nil,List.append_nil] using! all (power d a)

private theorem upper (d : Message) (adjacent : Bool) :
    Compute.maxUndetected (design adjacent d) 3 ≤ (if adjacent then 28 else 30) := by
  let counts := ((List.range 4).map (SPOT.Table.minDetections (design adjacent d)))
  have perm := List.mergeSort_perm counts (fun a b => decide (a ≤ b))
  have size : counts.mergeSort.length = 4 := perm.length_eq.trans (by simp [counts])
  have low (x) (hx : x ∈ counts.mergeSort) : (if adjacent then 2 else 1) ≤ x := by
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp (perm.mem_iff.mp hx)
    exact cost d i adjacent
  unfold Compute.maxUndetected
  rw [Compute.sortedCounts_eq]
  change 32 - (counts.mergeSort.take 2).sum ≤ _
  generalize counts.mergeSort = xs at size low ⊢
  match xs with
  | [] | [_] => simp at size
  | a :: b :: rest =>
    have la := low a (by simp)
    have lb := low b (by simp)
    cases adjacent <;> simp_all <;> omega

theorem adjacentCoverage (d : Message) :
    Coverage (design true d).design (design true d).first (design true d).second
      (fun M => ((Compute.Batch.ofTable (design true d)).survivors M).length < threshold.minSurvivors) threshold.error := by
  apply Compute.coverage_of_check (design true d) threshold
  unfold Compute.checkCoverage
  rw [Bool.and_eq_true_iff,decide_eq_true_eq]
  refine ⟨?_,?_,by decide,?_,?_⟩
  · simp [design,threshold,ErrorRate.valid,Nat.two_pow_pos]
    exact decide_eq_true List.nodup_range
  · simp [design]
  · simp [design,threshold]
  · simpa [design,threshold,ErrorRate.allowance] using upper d true

theorem singleCoverage (d : Message) :
    Coverage (design false d).design (design false d).first (design false d).second
      (fun M => ((Compute.Batch.ofTable (design false d)).survivors M).length < threshold.minSurvivors)
      ⟨maxUndetected d,32⟩ := by
  apply Compute.coverage_of_check (design false d) {threshold with error := ⟨maxUndetected d,32⟩}
  refine Bool.and_eq_true_iff.mpr ⟨?_,decide_eq_true ⟨?_,?_,?_,?_⟩⟩
  · have small : maxUndetected d < 32 := Nat.lt_of_le_of_lt (upper d false) (by change 30 < 32; decide)
    simp [design,ErrorRate.valid,small,Nat.two_pow_pos]
    exact decide_eq_true List.nodup_range
  · simp [design]
  · simp [threshold]
  · simp [design,threshold]
  · change maxUndetected d ≤ 32 * maxUndetected d / 32
    omega

-- Four chains of length eight. The last two outputs are incorrect.
-- Changing at gate 0 in one reply and gate 1 in the other makes the
-- two tests detect exactly the same challenge.
theorem adjacent_requires_reuse :
    let d : Message := List.replicate 8 true ++ [false,false,true,true]
    let s := design false d
    let reply := fun i k => (List.range 7).map fun j => output d i && k ≤ j
    let same := s.pairs.countP fun (i,r) => checkChildren (design true d) d (reply i 0) (i,r)
    let separate := s.pairs.countP fun (i,r) =>
      checkChildren s d (reply i 0) (i,r) && checkChildren s d (reply i 1) (i,(r+1)%8)
    let late := s.pairs.countP fun (i,r) =>
      checkChildren (design true d) d (reply i ((r+2)%8)) (i,r)
    same = 28 ∧ separate = 30 ∧ late = 32 := by decide

end Rounds.Examples.Declaration
