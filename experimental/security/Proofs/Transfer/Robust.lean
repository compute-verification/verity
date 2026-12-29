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

namespace Robust
private def mass (ws : List W) (f : W → Nat) := (ws.map f).sum

private theorem add (l : List W) (f g : W → Nat) :
    mass l (fun w => f w + g w) = mass l f + mass l g := by
  induction l with
  | nil => rfl
  | cons w l ih =>
    simp only [mass,List.map_cons,List.sum_cons] at ih ⊢
    omega

variable (flip : V → W → W) (law : ∀ v, (ws.map (flip v)).Perm ws)
  (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i)

include change law in
private theorem half (v : V) (b : Bool) (f : W → Nat) (inv : ∀ w, f (flip v w) = f w) :
    mass ws f = 2 * mass ws (fun w => if u w v = b then f w else 0) := by
  let g : W → Nat := fun w => if u w v = b then f w else 0
  have perm : mass ws (g ∘ flip v) = mass ws g := by
    simpa [mass,List.map_map] using ((law v).map g).sum_nat
  have eq : f = fun w => g w + (g ∘ flip v) w := by
    funext w
    simp only [g,Function.comp_apply,change,inv]
    cases u w v <;> cases b <;> simp
  exact (congrArg (mass ws) eq).trans ((add _ _ _).trans (by rw [perm,Nat.two_mul]))

private def pattern (u : W → V → Bool) (l : List V) (r : V → Bool) (w : W) :=
  ∀ v ∈ l, u w v = r v

include change law in
/-- Even after weighting by the previously inspected coordinates, each
    pattern on up to k fresh coordinates has mass at least 2^(-k). -/
private theorem pattern_mass (l : List V) (r : V → Bool) (f : W → Nat)
    (inv : ∀ v ∈ l, ∀ w, f (flip v w) = f w) :
    mass ws f ≤ 2^l.length * mass ws (fun w => if pattern u l r w then f w else 0) := by
  induction l with
  | nil => simp [pattern]
  | cons v l ih =>
    have h := ih fun i hi => inv i (List.mem_cons_of_mem _ hi)
    rw [List.length_cons,Nat.pow_succ,Nat.mul_assoc]
    refine Nat.le_trans h (Nat.mul_le_mul_left _ ?_)
    let g (w) := if pattern u l r w then f w else 0
    by_cases dup : v ∈ l
    · have eq (w) : pattern u (v::l) r w ↔ pattern u l r w := by
        simp only [pattern,List.forall_mem_cons]
        exact ⟨And.right,fun a => ⟨a v dup,a⟩⟩
      simp only [eq]
      omega
    have vg (w) : g (flip v w) = g w := by
      have eq : pattern u l r (flip v w) ↔ pattern u l r w := by
        apply forall_congr'
        intro i
        apply forall_congr'
        intro hi
        rw [change,ite_eq_right (fun h : i = v => dup (h ▸ hi))]
      simp only [g,eq,inv v (by simp)]
    refine Nat.le_of_eq ((half flip law change v (r v) g vg).trans ?_)
    congr 2
    funext w
    have eq : pattern u (v::l) r w ↔ u w v = r v ∧ pattern u l r w := by
      simp [pattern]
    by_cases yes : u w v = r v <;> simp [g,eq,yes]


private noncomputable def step (u : W → V → Bool) (l : List V) (r : V → Bool) (f : W → Nat) (w : W) :=
  if pattern u l r w then f w else 2*f w

include change law in
private theorem discount {k : Nat} (l : List V) (len : l.length ≤ k) (r : V → Bool)
    (f : W → Nat) (inv : ∀ v ∈ l, ∀ w, f (flip v w) = f w) :
    2^k * mass ws (step u l r f) ≤ (2^(k+1)-1) * mass ws f := by
  have eq : mass ws (step u l r f) + mass ws (fun w => if pattern u l r w then f w else 0) =
      2 * mass ws f := by
    rw [Nat.two_mul,← add,← add]
    apply congrArg (mass ws)
    funext w
    unfold step
    split <;> omega
  have a := Nat.le_trans (pattern_mass flip law change l r f inv)
    (Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide : 0 < 2) len))
  have b := congrArg (2^k * ·) eq
  rw [Nat.mul_add,← Nat.mul_assoc,Nat.mul_comm _ 2] at b
  rw [Nat.pow_succ,Nat.mul_comm (2^k) 2,Nat.sub_mul,Nat.one_mul]
  omega


private theorem indicator (p : W → Prop) :
    mass ws (fun w => if p w then 1 else 0) = hits ws p := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    simp only [mass,List.map_cons,List.sum_cons,hits,List.countP_cons,decide_eq_true_eq] at ih ⊢
    omega

include law change in
private theorem accumulate (E : W → Prop) (k d rate : Nat)
    (no : ∀ s : List V, s.length ≤ k*d → ∃ l : List V, l.length ≤ k ∧
      (∀ v ∈ l, v ∉ s) ∧ ∃ r : V → Bool,
      rate * hits ws (fun w => E w ∧ pattern u l r w) ≤ hits ws E)
    (n : Nat) (limit : n ≤ d+1) :
    ∃ (s : List V) (f cost : W → Nat), s.length ≤ k*n ∧
      (∀ v, v ∉ s → ∀ w, f (flip v w) = f w) ∧
      (2^k)^n * mass ws f ≤ (2^(k+1)-1)^n * ws.length ∧
      rate * mass ws cost ≤ n * hits ws E ∧
      ∀ w, E w → 2^n ≤ f w * 2^(cost w) := by
  induction n with
  | zero =>
    refine ⟨[],fun _ => 1,fun _ => 0,by simp,fun _ _ _ => rfl,?_,?_,fun _ _ => by simp⟩ <;>
      simp [mass,List.map_const',List.sum_replicate_nat]
  | succ n ih =>
    obtain ⟨s,f,c,sz,inv,upper,total,lower⟩ := ih (by omega)
    obtain ⟨l,len,fresh,r,hole⟩ := no s (Nat.le_trans sz (Nat.mul_le_mul_left _ (by omega)))
    let test w := E w ∧ pattern u l r w
    refine ⟨s++l,step u l r f,fun w => c w + @ite Nat (test w) (Classical.propDecidable _) 1 0,
      by rw [List.length_append,Nat.mul_succ]; omega,?_,?_,?_,?_⟩
    · intro v free w
      simp only [List.mem_append,not_or] at free
      have eq : pattern u l r (flip v w) ↔ pattern u l r w := by
        apply forall_congr'
        intro i
        apply forall_congr'
        intro hi
        rw [change,ite_eq_right (fun h : i = v => free.2 (h ▸ hi))]
      simp only [step,eq,inv _ free.1]
    · have up := discount flip law change l len r f (fun v h => inv _ (fresh v h))
      rw [Nat.pow_succ,Nat.pow_succ,Nat.mul_assoc]
      refine Nat.le_trans (Nat.mul_le_mul_left _ up) ?_
      rw [Nat.mul_left_comm,Nat.mul_comm _ (2^(k+1)-1),Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ upper
    · rw [add ws c,indicator test,Nat.mul_add,Nat.succ_mul]
      exact Nat.add_le_add total hole
    · intro w hw
      rw [Nat.pow_succ,Nat.mul_comm]
      apply Nat.le_trans (Nat.mul_le_mul_left _ (lower w hw))
      by_cases yes : pattern u l r w
      · simp only [test,hw,true_and,yes,ite_true,step,Nat.pow_succ]
        exact Nat.le_of_eq (by ac_rfl)
      · simp [test,hw,yes,step,Nat.mul_assoc]

/-- Integer tangent bound for the exponential. If n tests hold at most
    a times on average, the average weight is at least 2^(n-a). -/
private theorem tangent {z t n : Nat} (h : 2^n ≤ z * 2^t) (a : Nat) :
    (a+1) * 2^n ≤ z * 2^a + t*2^n := by
  by_cases le : t ≤ a
  · have up := Nat.mul_le_mul (show a-t+1 ≤ 2^(a-t) from Nat.lt_two_pow_self) h
    rw [Nat.mul_comm _ (z*_ ),Nat.mul_assoc z,← Nat.pow_add,Nat.add_sub_of_le le] at up
    conv => lhs; rw [show a+1 = (a-t+1)+t by omega,Nat.add_mul]
    exact Nat.add_le_add_right up _
  · exact Nat.le_trans (Nat.mul_le_mul_right _ (by omega : a+1 ≤ t)) (Nat.le_add_left _ _)

private theorem charge {a n : Nat} (l : List W) (E : W → Prop) (f cost : W → Nat)
    (h : ∀ w, E w → 2^n ≤ f w * 2^(cost w)) :
    (a+1) * 2^n * hits l E ≤ mass l f * 2^a + mass l cost * 2^n := by
  induction l with
  | nil => simp [hits,mass]
  | cons w l ih =>
    simp only [hits,List.countP_cons,decide_eq_true_eq,Nat.mul_add,mass,List.map_cons,
      List.sum_cons,Nat.add_mul] at ih ⊢
    split
    · rename_i ok
      rw [Nat.mul_one]
      have t := tangent (h w ok) a
      rw [Nat.succ_mul] at t
      omega
    · omega

end Robust

open Robust

/-- At most k*d coordinates must be dropped for every pattern on k
    others to occur with conditional probability greater than 1/rate.
    The entire event E can depend on all coordinates. -/
theorem frequent_patterns {E : W → Prop} {k d a rate : Nat}
    (flip : V → W → W) (law : ∀ v, (ws.map (flip v)).Perm ws)
    (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i)
    (enough : d+1 ≤ rate*a)
    (large : 2^a * (2^(k+1)-1)^(d+1) * ws.length < (2^(k+1))^(d+1) * hits ws E) :
    ∃ s : List V, s.length ≤ k*d ∧ ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ s) →
      ∀ r : V → Bool, hits ws E < rate * hits ws (fun w => E w ∧ ∀ v ∈ l, u w v = r v) := by
  apply byContradiction
  intro none
  obtain ⟨s,f,c,_,_,upper,total,lower⟩ := accumulate flip law change E k d rate (by
    intro s sz
    apply byContradiction
    intro no
    exact none ⟨s,sz,fun l len fresh r => Nat.lt_of_not_ge
      (fun h => no ⟨l,len,fresh,r,h⟩)⟩) (d+1) (Nat.le_refl _)
  have avg := Nat.le_trans total (Nat.mul_le_mul_right _ enough)
  rw [Nat.mul_assoc] at avg
  have pos : 0 < rate := Nat.pos_of_ne_zero (fun h => by rw [h,Nat.zero_mul] at enough; omega)
  have avg' := Nat.mul_le_mul_right (2^(d+1)) (Nat.le_of_mul_le_mul_left avg pos)
  have cnt := charge (a := a) ws E f c lower
  rw [Nat.succ_mul,Nat.add_mul,Nat.mul_right_comm a] at cnt
  have count : 2^(d+1) * hits ws E ≤ mass ws f * 2^a := by omega
  apply Nat.not_le_of_gt large
  rw [Nat.pow_succ 2 k,Nat.mul_pow,Nat.mul_assoc ((2^k)^(d+1))]
  refine Nat.le_trans (Nat.mul_le_mul_left _ count) ?_
  rw [← Nat.mul_assoc,Nat.mul_comm _ (2^a),Nat.mul_assoc (2^a)]
  exact Nat.mul_le_mul_left _ upper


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

end Verity.Transfer
