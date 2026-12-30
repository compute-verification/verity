module

public import security.Proofs.Transfer.Survivors

/-! An inspection lower bound. Fix a correct report. On each tape record
    the cells read on that report, allowing adaptive choices. An error
    set avoiding those reads leaves the outcome unchanged. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Inspections
open Verity SPOT Classical

variable {B R : Type} {n k q a b : Nat}

/-- Any procedure detecting every k-cell error with failure probability
    at most a/b must inspect at least enough cells for the hypergeometric
    probability to be at most a/b. Counts repeated reads too. -/
theorem necessary {ids : List B} (nd : ids.Nodup)
    {rs : List R} (pos : 0 < rs.length) (reads : R → List B)
    (limit : ∀ r ∈ rs, (reads r).length ≤ q)
    (pass : List B → R → Prop)
    (same : ∀ S ∈ subsets k ids, ∀ r ∈ rs, (∀ i ∈ S, i ∉ reads r) → pass S r)
    (risk : ∀ S ∈ subsets k ids, b * hits rs (pass S) ≤ a * rs.length) :
    b * choose (ids.length-q) k ≤ a * choose ids.length k := by
  let E (p : List B × R) := pass p.1 p.2
  have above := bound_rows (subsets k ids) rs E (fun _ => True) b (a * rs.length)
    (fun S h => by rw [ite_eq_left trivial]; exact risk _ h)
  rw [swap] at above
  have length : hits (subsets k ids) (fun _ => True) = choose ids.length k := by
    simp [hits,subsets_length]
  rw [length] at above
  have each (r) (hr : r ∈ rs) :
      choose (ids.length-q) k ≤ hits (subsets k ids) (fun S => pass S r) := by
    let used (i : B) := decide (i ∈ reads r)
    let good (i : B) := decide (¬used i = true)
    have cnt : ids.countP used ≤ q := by
      rw [List.countP_eq_length_filter]
      refine Nat.le_trans ((nd.sublist List.filter_sublist).length_le_of_subset
        (l₂ := reads r) ?_) (limit _ hr)
      exact fun i h => of_decide_eq_true (List.mem_filter.mp h).2
    have eq : ids.length = ids.countP used + ids.countP good :=
      List.length_eq_countP_add_countP used
    have more := choose_mono (show ids.length-q ≤ ids.countP good by omega) k
    rw [← subsets_count k ids good] at more
    refine Nat.le_trans more ?_
    unfold hits
    apply List.countP_mono_left
    intro S h ok
    exact decide_eq_true (same S h r hr fun i hi => by
      simpa [good,used] using List.all_eq_true.mp ok i hi)
  have below : rs.length * choose (ids.length-q) k ≤
      hits (pairs rs (subsets k ids)) (fun p => E p.swap) := by
    rw [count_rows]
    suffices ∀ l : List R, l ⊆ rs → l.length * choose (ids.length-q) k ≤
        (l.map fun r => hits (subsets k ids) (fun S => pass S r)).sum from
      this rs (List.Subset.refl _)
    intro l
    induction l with
    | nil => simp
    | cons r l ih =>
      intro sub
      rw [List.length_cons,Nat.succ_mul,List.map_cons,List.sum_cons,Nat.add_comm]
      exact Nat.add_le_add (each _ (sub (by simp))) (ih (List.cons_subset.mp sub |>.2))
  apply Nat.le_of_mul_le_mul_right _ pos
  refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_trans (Nat.mul_le_mul_left b below)
    (Nat.le_trans above (Nat.le_of_eq ?_))) <;> ac_rfl

/-- Lower bound the probability of avoiding k cells in q draws without
    replacement by (r/(r+1))^q, using the smallest pool throughout. -/
theorem avoidance {r : Nat} (room : (r+1)*k ≤ n) (q : Nat) :
    r^q * choose (n+q) k ≤ (r+1)^q * choose n k := by
  induction q with
  | zero => simp
  | succ q ih =>
    rw [← Nat.add_assoc,Nat.pow_succ',Nat.pow_succ',Nat.mul_assoc,Nat.mul_assoc]
    refine Nat.le_trans ?_ (Nat.mul_le_mul_left _ ih)
    have h : r*(n+q+1) ≤ (r+1)*(n+q+1-k) := by
      rw [Nat.mul_sub,Nat.succ_mul]
      omega
    apply Nat.le_of_mul_le_mul_left (c := n+q+1) _ (by omega)
    calc
      _ = r^q*(r*(n+q+1)*choose (n+q+1) k) := by ac_rfl
      _ ≤ r^q*((r+1)*(n+q+1-k)*choose (n+q+1) k) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ h)
      _ = _ := by rw [Nat.mul_assoc (r+1),next_choose]; ac_rfl

theorem too_few {r h c : Nat}
    (room : (r+1)*k ≤ n-c*h) (le : c*h ≤ n)
    (step : (r+1)^c < 2*r^c) (sec : 0 < h) :
    choose n k < 2^h * choose (n-c*h) k := by
  have ratio := avoidance room (c*h)
  rw [Nat.sub_add_cancel le] at ratio
  have less : (r+1)^(c*h) < 2^h*r^(c*h) := by
    rw [Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
    exact Nat.pow_lt_pow_left step (Nat.ne_of_gt sec)
  have pos := choose_pos (Nat.le_trans (Nat.le_mul_of_pos_left k (Nat.succ_pos r)) room)
  apply Nat.lt_of_mul_lt_mul_left (a := r^(c*h))
  exact Nat.lt_of_lt_of_eq (Nat.lt_of_le_of_lt ratio
    (Nat.mul_lt_mul_of_pos_right less pos)) (by ac_rfl)

/-- Matching upper bound by independent sampling with replacement.
    Use the actual avoidance probability on a batch of c draws. -/
theorem independent {r h c : Nat} (pos : 0 < r)
    (room : n ≤ r*k) (step : 2*(r-1)^c ≤ r^c) :
    (n-k)^(c*h) * 2^h ≤ n^(c*h) := by
  rw [Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
  apply Nat.pow_le_pow_left
  have rate : r*(n-k) ≤ (r-1)*n := by
    rw [Nat.mul_sub,Nat.sub_mul,Nat.one_mul]
    omega
  apply Nat.le_of_mul_le_mul_left (c := r^c) _ (Nat.pow_pos pos)
  calc
    _ = 2*(r*(n-k))^c := by rw [Nat.mul_pow]; ac_rfl
    _ ≤ 2*((r-1)*n)^c := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left rate _)
    _ ≤ _ := by rw [Nat.mul_pow,← Nat.mul_assoc]; exact Nat.mul_le_mul_right _ step

/-- A uniform q-subset, with exact checks, achieves the necessary
    bound simultaneously for every k-subset of errors. -/
theorem optimal {ids : List B} (nd : ids.Nodup)
    (S : List B) (mem : S ∈ subsets k ids) :
    choose ids.length k * hits (subsets q ids) (fun T => ∀ i ∈ T, i ∉ S) =
      choose (ids.length-q) k * (subsets q ids).length := by
  have exact_count (s t : Nat) (U : List B) (h : U ∈ subsets s ids) :
      hits (subsets t ids) (fun T => ∀ i ∈ T, i ∉ U) = choose (ids.length-s) t := by
    obtain ⟨u,l,sub⟩ := subsets_spec nd h
    let used (i : B) := decide (i ∈ U)
    let good (i : B) := decide (¬used i = true)
    have p : (ids.filter used).Perm U := by
      apply (List.perm_ext_iff_of_nodup (nd.sublist List.filter_sublist) u).mpr
      intro i
      simp [used]
      exact fun hi => sub hi
    have c : ids.countP used = s := by rw [List.countP_eq_length_filter,p.length_eq,l]
    have eq : ids.length = ids.countP used + ids.countP good :=
      List.length_eq_countP_add_countP used
    rw [hits.count _ (fun T => T.all good) (by simp [List.all_eq_true,good,used]),
      subsets_count,show ids.countP good = ids.length-s by omega]
  let E (z : List B × List B) := ∀ i ∈ z.2, i ∉ z.1
  have both (s t : Nat) :
      hits (pairs (subsets s ids) (subsets t ids)) E =
        choose ids.length s * choose (ids.length-s) t := by
    rw [count_rows]
    have rows : ((subsets s ids).map fun U => hits (subsets t ids) (fun T => E (U,T))) =
        (subsets s ids).map (fun _ => choose (ids.length-s) t) :=
      List.map_congr_left (fun U h => exact_count s t U h)
    rw [rows,List.map_const',List.sum_replicate_nat,subsets_length]
  have flip : (fun z => E z.swap) = E := by
    funext z
    exact propext ⟨fun h i hi hi' => h i hi' hi,fun h i hi hi' => h i hi' hi⟩
  rw [exact_count k q S mem,← both k q,swap,flip,both,subsets_length,Nat.mul_comm]

theorem coverage {r h c e : Nat} (ids : List B) (pos : 0 < ids.length)
    (base : 0 < r) (sec : 0 < h)
    (room : ids.length ≤ r*(e+1)) (step : 2*(r-1)^c ≤ r^c) :
    Security.Coverage (allChildren (fun _ : B => 1)) (draws ids (c*h)) [()]
      (fun M => e < ids.countP M) ⟨1,2^h⟩ := by
  apply replacement _ _ pos _ _
  · exact decide_eq_true (Nat.one_lt_two_pow (Nat.ne_of_gt sec))
  intro M bad
  change (ids.length - ids.countP M)^(c*h) * 2^h ≤ ids.length^(c*h) * 1
  rw [Nat.mul_one]
  exact independent base (Nat.le_trans room (Nat.mul_le_mul_left _ bad)) step

end Verity.Transfer.Inspections
