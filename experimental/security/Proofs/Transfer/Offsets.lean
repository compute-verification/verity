module

public import security.Proofs.Transfer.Finite

/-! Inspect 2^k positions using k+1 uniform positions as a seed.
    Start at a uniform position. Repeatedly append a translation of
    everything so far by a fresh uniform offset. Translations must
    permute the population in either argument. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.Offsets
open Verity Classical
open List (sumBy)
variable {I : Type}

def samples (ids : List I) (shift : I → I → I) : Nat → List (List I)
  | 0 => ids.map (fun x => [x])
  | k+1 => (pairs (samples ids shift k) ids).map
      fun p => p.1 ++ p.1.map (shift p.2)

variable {ids : List I} {shift : I → I → I} {k : Nat}

theorem length (ids : List I) (shift : I → I → I) (k : Nat) :
    (samples ids shift k).length = ids.length^(k+1) := by
  induction k with
  | zero => simp [samples]
  | succ k ih => rw [samples,List.length_map,pairs_length,ih,← Nat.pow_succ]

theorem size {xs : List I} (m : xs ∈ samples ids shift k) : xs.length = 2^k := by
  induction k generalizing xs with
  | zero =>
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp m
    rfl
  | succ k ih =>
    obtain ⟨⟨xs,u⟩,h,rfl⟩ := List.mem_map.mp m
    have l := ih (pairs_mem.mp h).1
    simp [l,Nat.pow_succ,Nat.mul_two]

private theorem translated (a : ∀ x, (ids.map (fun u => shift u x)).Perm ids)
    (p : I → Bool) (xs : List I) :
    sumBy ids (fun u => (xs.map (shift u)).countP p) = xs.length * ids.countP p := by
  induction xs with
  | nil => simp [sumBy,List.map_const',List.sum_replicate_nat]
  | cons x xs ih =>
    have h : sumBy ids (fun u => if p (shift u x) then 1 else 0) = ids.countP p := by
      rw [← (a x).countP_eq p,List.countP_map]
      exact List.sumBy_indicator ids (p ∘ fun u => shift u x)
    simp only [List.map_cons,List.countP_cons]
    rw [List.sumBy_add,ih,h,List.length_cons,Nat.succ_mul]

private theorem first_step (a : ∀ x, (ids.map (fun u => shift u x)).Perm ids)
    (p : I → Bool) (k : Nat) :
    let xs := samples ids shift k
    sumBy (samples ids shift (k+1)) (fun x => x.countP p) =
      ids.length * sumBy xs (fun x => x.countP p) + xs.length * (2^k * ids.countP p) := by
  intro xs
  rw [samples,List.sumBy_map,pairs,List.sumBy_flatMap]
  simp only [List.sumBy_map,List.countP_append,List.sumBy_add,translated a,List.sumBy_const ids]
  rw [List.sumBy_mul, ← List.sumBy_const xs (2^k * ids.countP p)]
  congr 1
  apply List.sumBy_congr
  intro x h
  rw [size h]

private def moment (p : I → Bool) (xs : List (List I)) (d : Nat) :=
  sumBy xs (fun x => (x.countP p)^d)

private theorem initial (ids : List I) (shift : I → I → I) (p : I → Bool)
    (d : Nat) (hd : 0 < d) : moment p (samples ids shift 0) d = ids.countP p := by
  induction ids with
  | nil => rfl
  | cons i is ih =>
    simp only [moment,sumBy,samples,List.map_cons,List.sum_cons,List.countP_cons,
      List.countP_nil] at ih ⊢
    rw [ih]
    cases p i <;> simp [Nat.zero_pow hd,Nat.add_comm]

private theorem first (a : ∀ x, (ids.map (fun u => shift u x)).Perm ids)
    (p : I → Bool) (k : Nat) :
    let xs := samples ids shift k
    ids.length * moment p xs 1 = xs.length * (2^k * ids.countP p) := by
  induction k with
  | zero => simp only [initial _ _ _ 1 (by decide),length,Nat.zero_add,Nat.pow_zero,Nat.one_mul,Nat.pow_one]
  | succ k ih =>
    simp only [moment,Nat.pow_one] at ih ⊢
    rw [first_step a p k,ih,show (samples ids shift (k+1)).length =
      (samples ids shift k).length * ids.length by rw [length,length,← Nat.pow_succ],
      Nat.pow_succ 2 k,← Nat.two_mul]
    ac_rfl

private theorem cross (a : ∀ x, (ids.map (fun u => shift u x)).Perm ids)
    (p : I → Bool) (k : Nat) :
    let xs := samples ids shift k
    sumBy xs (fun x => sumBy ids (fun u =>
      (x.countP p + (x.map (shift u)).countP p)^2)) =
      ids.length * moment p xs 2 + (2*(2^k * ids.countP p))*moment p xs 1 +
      sumBy ids (fun u => moment (p ∘ shift u) xs 2) := by
  intro xs
  have sq (x y : Nat) : (x+y)^2 = x^2 + (2*x)*y + y^2 := by
    simp only [Nat.pow_two,Nat.add_mul,Nat.mul_add,Nat.mul_comm y x,Nat.two_mul]
    omega
  simp only [sq,List.sumBy_add,List.sumBy_mul,translated a,List.sumBy_const ids]
  have eq : sumBy xs (fun x => 2 * x.countP p * (x.length * ids.countP p)) =
      2 * (2^k * ids.countP p) * moment p xs 1 := by
    unfold moment
    rw [← List.sumBy_mul]
    apply List.sumBy_congr
    intro x h
    rw [size h,Nat.pow_one]
    ac_rfl
  rw [eq,List.sumBy_comm xs ids (fun x u => ((x.map (shift u)).countP p)^2)]
  simp only [List.countP_map,moment]


private theorem step {N M t P Q R : Nat}
    (mean : N * P = M * t) (sq : N^2 * Q ≤ M*t*(N+t))
    (tail : N^2 * R ≤ N * (M*t*(N+t))) :
    N^2 * (N*Q+2*t*P+R) ≤ M*N*(2*t)*(N+2*t) := by
  rw [Nat.mul_add,Nat.mul_add,Nat.mul_left_comm (N^2) N Q]
  have mid : N^2 * (2*t*P) = 2*N*t*(M*t) := by
    rw [← mean,Nat.pow_two]
    ac_rfl
  rw [mid]
  apply Nat.le_trans (Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul_left _ sq)
    (Nat.le_refl _)) tail)
  rw [Nat.mul_add (M*N*(2*t)), Nat.mul_add (M*t),Nat.mul_add N]
  have a : M*N*(2*t)*N = 2*(N*(M*t*N)) := by ac_rfl
  have b : M*N*(2*t)*(2*t) = 2*(2*(N*(M*t*t))) := by ac_rfl
  have c : 2*N*t*(M*t) = 2*(N*(M*t*t)) := by ac_rfl
  rw [a,b,c]
  omega

private theorem second (a : ∀ x, (ids.map (fun u => shift u x)).Perm ids)
    (b : ∀ u, (ids.map (shift u)).Perm ids)
    (p : I → Bool) (k : Nat) :
    let xs := samples ids shift k
    let t := 2^k * ids.countP p
    ids.length^2 * moment p xs 2 ≤ xs.length*t*(ids.length+t) := by
  induction k generalizing p with
  | zero =>
    simp only [initial _ _ _ 2 (by decide),length,Nat.zero_add,Nat.pow_one,
      Nat.pow_zero,Nat.one_mul,Nat.pow_two]
    rw [Nat.mul_add (ids.length * ids.countP p)]
    apply Nat.le_trans (Nat.le_of_eq (show ids.length * ids.length * ids.countP p =
      ids.length * ids.countP p * ids.length by ac_rfl)) (Nat.le_add_right _ _)
  | succ k ih =>
    let xs := samples ids shift k
    let t := 2^k * ids.countP p
    have extra : ids.length^2 * sumBy ids (fun u => moment (p ∘ shift u) xs 2) ≤
        ids.length * (xs.length*t*(ids.length+t)) := by
      rw [← List.sumBy_mul]
      apply Nat.le_trans (List.sumBy_mono ids _ (fun _ => xs.length*t*(ids.length+t)) ?_)
      · exact Nat.le_of_eq (List.sumBy_const _ _)
      intro u _
      have eq : ids.countP (p ∘ shift u) = ids.countP p := by
        rw [← List.countP_map,(b u).countP_eq]
      simpa only [eq] using ih (p ∘ shift u)
    have formula : moment p (samples ids shift (k+1)) 2 =
        ids.length * moment p xs 2 + (2*t)*moment p xs 1 +
        sumBy ids (fun u => moment (p ∘ shift u) xs 2) := by
      rw [← cross a p k]
      unfold moment
      rw [samples,List.sumBy_map,pairs,List.sumBy_flatMap]
      simp only [List.sumBy_map,List.countP_append]
    have len : (samples ids shift (k+1)).length = xs.length*ids.length :=
      by simp only [xs,length,← Nat.pow_succ]
    dsimp only
    rw [formula,len,show 2^(k+1) = 2*2^k from Nat.pow_succ',Nat.mul_assoc 2 (2^k)]
    exact step (first a p k) (ih p) extra


private theorem square (x y : Nat) : 2*x*y ≤ x^2+y^2 := by
  have aux (u v : Nat) : 2*u*(u+v) ≤ u^2+(u+v)^2 := by
    simp only [Nat.pow_two,Nat.mul_add,Nat.add_mul,Nat.mul_comm v u,Nat.two_mul]
    omega
  rcases Nat.le_total x y with h|h
  · obtain ⟨v,rfl⟩ := Nat.exists_eq_add_of_le h
    exact aux x v
  obtain ⟨v,rfl⟩ := Nat.exists_eq_add_of_le h
  rw [Nat.mul_right_comm,Nat.add_comm _ (y^2)]
  exact aux y v

private theorem miss (xs : List (List I)) (p : I → Bool) (N s : Nat) :
    (2*s*N) * moment p xs 1 + s^2 * hits xs (fun x => x.countP p = 0) ≤
      s^2 * xs.length + N^2 * moment p xs 2 := by
  induction xs with
  | nil => simp [moment,sumBy,hits]
  | cons l xs ih =>
    have one := square s (N*l.countP p)
    rw [Nat.mul_pow,← Nat.mul_assoc] at one
    simp only [moment,sumBy,List.map_cons,List.sum_cons,hits,List.countP_cons,decide_eq_true_eq,
      List.length_cons,Nat.mul_add,Nat.pow_one,Nat.mul_succ] at ih ⊢
    split
    · next eq => simp only [eq,Nat.mul_one,Nat.mul_zero] at one ⊢; omega
    · simp only [Nat.mul_zero,Nat.add_zero]; omega

/-- At least half the samples encounter a bad position whenever
    their expected count is at least one. -/
theorem coverage (a : ∀ x, (ids.map (fun u => shift u x)).Perm ids)
    (b : ∀ u, (ids.map (shift u)).Perm ids)
    (p : I → Bool) (pos : 0 < ids.length) (many : ids.length ≤ 2^k * ids.countP p) :
    2 * hits (samples ids shift k) (fun xs => ∀ i ∈ xs, p i ≠ true) ≤
      (samples ids shift k).length := by
  let xs := samples ids shift k
  let N := ids.length
  let t := 2^k * ids.countP p
  let M := xs.length
  let s := N+t
  let m := hits xs (fun x => x.countP p = 0)
  have one : N * moment p xs 1 = M * t := first a p k
  have two : N^2 * moment p xs 2 ≤ M*t*s := second a b p k
  have h := miss xs p N s
  rw [Nat.mul_assoc (2*s),one] at h
  have rate : 2*s*(M*t) + s^2*m ≤ s^2*M + M*t*s :=
    Nat.le_trans h (Nat.add_le_add (Nat.le_refl _) two)
  have cancel : s*m ≤ N*M := by
    have goal : s * (2*(M*t) + s*m) ≤ s * (s*M + M*t) := by
      rw [Nat.mul_add s,Nat.mul_add s (s*M),Nat.mul_left_comm s 2,← Nat.mul_assoc 2 s,
        ← Nat.mul_assoc s s m,← Nat.mul_assoc s s M,Nat.mul_comm s (M*t)]
      simpa only [Nat.pow_two] using rate
    have cut := Nat.le_of_mul_le_mul_left goal (show 0 < s from Nat.add_pos_left pos _)
    rw [show s*M = N*M + M*t by unfold s; rw [Nat.add_mul,Nat.mul_comm t]] at cut
    omega
  have le : 2*m ≤ M := by
    apply Nat.le_of_mul_le_mul_left _ pos
    rw [← Nat.mul_assoc,Nat.mul_two]
    exact Nat.le_trans (Nat.mul_le_mul_right m (Nat.add_le_add_left many N)) cancel
  have eq (x : List I) : (∀ i ∈ x, p i ≠ true) ↔ x.countP p = 0 := by
    rw [List.countP_eq_zero]
  simpa only [eq] using le

end Verity.Transfer.Offsets
