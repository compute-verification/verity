import security.Proofs.Transfer.Cover
import security.Proofs.Transfer.Density

/-! Recover small patterns despite errors that move between draws.
On a frequent event, all patterns on a few coordinates remain
reasonably frequent after discarding a small set of coordinates.
Separately discard outputs that often have the wrong value. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Classical
variable {W V : Type} {ws : List W} {u : W → V → Bool}

variable {J : Type} {E : W → Prop} {e rate k : Nat}

/-- If at most e answers are wrong on each draw in E, at most rate*e
    positions are wrong on more than a 1/rate fraction of E. -/
theorem reliable (ids : List J) (nd : ids.Nodup) (wrong : W → J → Bool)
    (few : ∀ w, E w → ids.countP (wrong w) ≤ e) (rate : Nat) (positive : 0 < hits ws E) :
    ∃ l : List J, l.Nodup ∧ l ⊆ ids ∧ ids.length ≤ l.length+rate*e ∧
      ∀ j ∈ l, rate * hits ws (fun w => E w ∧ wrong w j) ≤ hits ws E := by
  let fail (p : W × J) := E p.1 ∧ wrong p.1 p.2 = true
  let keep (j) := decide (rate * hits ws (fun w => fail (w,j)) ≤ hits ws E)
  let bad := ids.filter fun j => ¬keep j
  have upper := bound_rows ws bad fail E 1 e (by
    intro w _
    by_cases hw : E w
    · rw [ite_eq_left hw,Nat.one_mul]
      apply Nat.le_trans _ (few w hw)
      rw [hits.count bad (wrong w) (fun _ => by simp [fail,hw])]
      exact List.Sublist.countP_le (List.filter_sublist)
    · simp [fail,hw,hits])
  have lower (l : List J) (sub : l ⊆ bad) :
      l.length * hits ws E ≤ rate * hits (pairs l ws) (fun p => fail p.swap) := by
    rw [count_rows]
    induction l with
    | nil => simp
    | cons i l ih =>
      rw [List.length_cons,List.map_cons,List.sum_cons,Nat.succ_mul,Nat.mul_add,Nat.add_comm]
      have ne := (List.mem_filter.mp (sub (List.mem_cons_self ..))).2
      have le : hits ws E ≤ rate * hits ws (fun w => fail (w,i)) :=
        Nat.le_of_not_ge (by simpa [keep] using ne)
      exact Nat.add_le_add le (ih (fun _ h => sub (List.mem_cons_of_mem _ h)))
  rw [Nat.one_mul,swap] at upper
  have le : bad.length ≤ rate*e := by
    have h := Nat.le_trans (lower bad (fun _ h => h)) (Nat.mul_le_mul_left _ upper)
    rw [Nat.mul_comm (hits ws E),← Nat.mul_assoc] at h
    exact Nat.le_of_mul_le_mul_right h positive
  have eq : ids.length = (ids.filter keep).length + bad.length := by
    simpa only [List.countP_eq_length_filter] using List.length_eq_countP_add_countP keep (l := ids)
  exact ⟨ids.filter keep,nd.filter _,fun _ h => (List.mem_filter.mp h).1,by omega,
    fun _ h => of_decide_eq_true (List.mem_filter.mp h).2⟩

/-- An event of conditional probability above 1/rate can be witnessed
    while simultaneously checking k answers, each unreliable on at most
    a 1/(k*rate) fraction. -/
theorem clean_test (wrong : W → J → Bool) (js : List J) (size : js.length = k) (pos : 0 < k)
    (reliable : ∀ j ∈ js, k*rate * hits ws (fun w => E w ∧ wrong w j) ≤ hits ws E)
    (test : W → Prop) (often : hits ws E < rate * hits ws (fun w => E w ∧ test w)) :
    ∃ w, E w ∧ test w ∧ ∀ j ∈ js, wrong w j ≠ true := by
  apply byContradiction
  intro no
  have h := count_by_cover (h := 1) (den := k*rate) (num := hits ws E)
    js (fun w => E w ∧ test w) (fun j w => E w ∧ wrong w j = true) (by
      intro w hw
      apply byContradiction
      intro absent
      exact no ⟨w,hw.1,hw.2,fun j hj fail => absent (hits_of_witness hj ⟨hw.1,fail⟩)⟩) reliable
  rw [Nat.one_mul,size,Nat.mul_assoc] at h
  exact Nat.not_le_of_gt (Nat.mul_lt_mul_of_pos_left often pos) h


/-- Find local witnesses to simultaneous correctness of j outputs on
    prescribed values of at most k coordinates. The number of discarded
    coordinates depends on the event probability. The number of other
    discarded outputs depends on the error allowance. -/
theorem clean_patterns {d j : Nat}
    (flip : V → W → W) (law : ∀ v, (ws.map (flip v)).Perm ws)
    (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i)
    (ids : List J) (nd : ids.Nodup) (wrong : W → J → Bool)
    (few : ∀ w, E w → ids.countP (wrong w) ≤ e) (pos : 0 < j)
    (large : ((2^k-1)*rate)^(d+1) * ws.length < (2^k*(rate-1))^(d+1) * hits ws E) :
    ∃ (s : List V) (keep : List J) (F : W → Prop), s.length ≤ k*d ∧ keep.Nodup ∧
      keep ⊆ ids ∧ ids.length ≤ keep.length + j*rate*e ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧
      ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ s) →
      ∀ js : List J, js.length = j → js ⊆ keep → ∀ r : V → Bool,
      ∃ w, F w ∧ (∀ v ∈ l, u w v = r v) ∧ ∀ i ∈ js, wrong w i ≠ true := by
  obtain ⟨s,zs,F,len,sub,fixed,count,rich⟩ := frequent_slice flip law change
    (k := k) (a := 1) (b := rate) (d := d) large
  obtain ⟨keep,uniq,stay,num,ok⟩ :=
    reliable ids nd wrong (fun w hw => few w (sub w hw)) (j*rate) count
  refine ⟨s,keep,F,len,uniq,stay,num,sub,fixed,?_⟩
  intro l size live js n safe r
  have often := rich l size live r
  rw [Nat.one_mul] at often
  exact clean_test wrong js n pos (fun i hi => ok i (safe hi)) _ often

end Verity.Transfer
