module

public import security.Proofs.Protocols.SPOT

/-! Uniform sampling without replacement. Lists in this proof describe
    the distribution. The verifier never enumerates the subsets. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.SPOT
variable {X A R B : Type} {n : B → Nat}

/-- All choices of k positions in increasing order. -/
def subsets : Nat → List X → List (List X)
  | 0, _ => [[]]
  | _+1, [] => []
  | k+1, x::xs => ((subsets k xs).map (x :: ·)) ++ subsets (k+1) xs

/-- Binomial coefficient, in the same order as the two branches above. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _+1 => 0
  | m+1, k+1 => choose m k + choose m (k+1)

theorem subsets_length (k : Nat) (xs : List X) : (subsets k xs).length = choose xs.length k := by
  induction xs generalizing k with
  | nil => cases k <;> simp [subsets,choose]
  | cons x xs ih => cases k <;> simp [subsets,choose,ih]

/-- A subset passes iff each of its members passes. -/
theorem subsets_count (k : Nat) (xs : List X) (good : X → Bool) :
    (subsets k xs).countP (·.all good) = choose (xs.countP good) k := by
  induction xs generalizing k with
  | nil => cases k <;> simp [subsets,choose]
  | cons x xs ih =>
    cases k with
    | zero => simp [subsets,choose]
    | succ k =>
      cases h : good x <;> simp [subsets,h,Function.comp_def,ih,choose]

theorem choose_mono {x y : Nat} (le : x ≤ y) (k : Nat) :
    choose x k ≤ choose y k := by
  induction le with
  | refl => exact Nat.le_refl _
  | step _ ih =>
    apply Nat.le_trans ih
    cases k with
    | zero => simp [choose]
    | succ k => simp [choose]

/-- Inside a proof one can reason directly about a selected collection
    of k distinct positions, without enumerating the other subsets. -/
theorem subsets_spec {xs l : List X} {k : Nat} (nd : xs.Nodup)
    (mem : l ∈ subsets k xs) : l.Nodup ∧ l.length = k ∧ l ⊆ xs := by
  induction xs generalizing k l with
  | nil =>
    cases k <;> simp [subsets] at mem
    subst l
    simp
  | cons x xs ih =>
    cases k with
    | zero =>
      simp [subsets] at mem
      subst l
      simp
    | succ k =>
      obtain ⟨outside,uniq⟩ := List.nodup_cons.mp nd
      rw [subsets,List.mem_append,List.mem_map] at mem
      rcases mem with ⟨s,hs,rfl⟩|h
      · obtain ⟨nd,len,sub⟩ := ih uniq hs
        exact ⟨List.nodup_cons.mpr ⟨fun hx => outside (sub hx),nd⟩,by simp [len],
          List.cons_subset_cons _ sub⟩
      · obtain ⟨nd,len,sub⟩ := ih uniq h
        exact ⟨nd,len,fun _ hx => List.mem_cons_of_mem _ (sub hx)⟩

def pool (n : B → Nat) (bs : List B) : List (SPOT.Partition.Child n) :=
  bs.flatMap fun b => (List.finRange (n b)).map (Sigma.mk b)

/-- At least one unavailable choice per incorrect selected parent.
    The witness can be different for each first challenge. -/
private theorem remaining (bs : List B) (M : B → Bool) (good : SPOT.Partition.Child n → Bool)
    (forced : ∀ b ∈ bs, M b = true → ∃ k, good ⟨b,k⟩ = false) :
    (pool n bs).countP good + bs.countP M ≤ (pool n bs).length := by
  induction bs with
  | nil => simp [pool]
  | cons b bs ih =>
    specialize ih (fun i h => forced i (by simp [h]))
    let row := (List.finRange (n b)).map (fun k => (⟨b,k⟩ : SPOT.Partition.Child n))
    have upper : row.countP good ≤ row.length := List.countP_le_length
    have split : pool n (b::bs) = row ++ pool n bs := by simp [row,pool]
    rw [split,List.countP_append,List.length_append,List.countP_cons]
    split
    · rename_i h
      obtain ⟨k,hk⟩ := forced b (by simp) h
      have lt : row.countP good ≠ row.length := fun eq =>
        Bool.noConfusion (hk.symm.trans (List.countP_eq_length.mp eq ⟨b,k⟩
          (List.mem_map.mpr ⟨k,List.mem_finRange _,rfl⟩)))
      omega
    · omega

/-- Conditional on success, every k-subset has the same number of
    preimages. Entries that refuse stay in the original denominator. -/
def UniformSubset (s : SamplingDesign A R n) (a : A) (rs : List R) (k : Nat) :=
  ∃ copies : Nat, (rs.filterMap (s.stageTwo a)).Perm
    ((subsets k (pool n (s.stageOne a))).flatMap (List.replicate copies))

private theorem copies_count (c : Nat) (xs : List X) (f : X → Bool) :
    (xs.flatMap (List.replicate c)).countP f = xs.countP f * c := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    cases h : f x <;> simp [List.countP_replicate,h,ih,Nat.add_mul,Nat.add_comm]

open Security in
theorem UniformSubset.bound {s : SamplingDesign A R n} {a : A} {rs : List R} {k : Nat}
    (law : UniformSubset s a rs k)
    (M : B → Bool) (bad : (b : B) → Fin (n b) → Prop)
    (forced : ∀ b ∈ s.stageOne a, M b = true → ∃ j, bad b j) :
    let N := (pool n (s.stageOne a)).length
    hits rs (fun r => Selected s (a,r) (fun b j => ¬bad b j)) * choose N k ≤
      choose (N - (s.stageOne a).countP M) k * rs.length := by
  classical
  intro N
  obtain ⟨c,perm⟩ := law
  let good := fun i : SPOT.Partition.Child n => decide (¬bad i.1 i.2)
  have left : hits rs (fun r => Selected s (a,r) (fun b j => ¬bad b j)) =
      (rs.filterMap (s.stageTwo a)).countP (·.all good) := by
    rw [List.countP_filterMap]
    refine hits.count _ _ ?_
    intro r
    simp only [Selected]
    cases s.stageTwo a r <;> simp [List.all_eq_true,good]
  have size : c * choose N k ≤ rs.length := by
    have h := perm.length_eq
    simp only [List.length_flatMap,List.length_replicate,
      List.map_const',List.sum_replicate_nat,subsets_length] at h
    rw [Nat.mul_comm,← h]
    exact List.length_filterMap_le _ _
  have good_count := remaining (s.stageOne a) M good fun b hb h => by
    obtain ⟨j,bad⟩ := forced b hb h
    exact ⟨j,by simp [good,bad]⟩
  rw [left,perm.countP_eq,copies_count,subsets_count,Nat.mul_assoc]
  exact Nat.mul_le_mul (choose_mono (by omega) _) size

/-- Omit each parent once. Omitting an incorrect parent leaves one fewer
    incorrect parent in the pool. The bound depends only on their count. -/
theorem omit_count {B : Type} [DecidableEq B] (xs : List B) (M : B → Bool) (N k : Nat) :
    (xs.map fun a => choose (N - (xs.erase a).countP M) k).sum =
      (xs.length - xs.countP M) * choose (N - xs.countP M) k +
        xs.countP M * choose (N + 1 - xs.countP M) k := by
  let f := fun a => if M a then choose (N + 1 - xs.countP M) k else choose (N - xs.countP M) k
  have eq : (xs.map fun a => choose (N - (xs.erase a).countP M) k) = xs.map f := by
    apply List.map_congr_left
    intro a ha
    have e := (List.perm_cons_erase ha).countP_eq M
    rw [List.countP_cons] at e
    unfold f
    split <;> congr 1 <;> split at e <;> first | contradiction | omega
  rw [eq]
  suffices ∀ l : List B, (l.map f).sum =
      (l.length - l.countP M) * choose (N - xs.countP M) k +
        l.countP M * choose (N + 1 - xs.countP M) k from this xs
  intro l
  induction l with
  | nil => simp
  | cons x l ih =>
    have upper : l.countP M ≤ l.length := List.countP_le_length
    cases e : M x <;> simp only [List.map_cons,List.sum_cons,ih,List.countP_cons,
      List.length_cons,f,e,Nat.add_zero,Bool.false_eq_true,↓reduceIte,Nat.succ_sub_succ,Nat.succ_mul]
    · rw [show l.length + 1 - l.countP M = l.length - l.countP M + 1 by omega, Nat.succ_mul]
      omega
    · omega

end Verity.SPOT

namespace Verity.Security
open SPOT
variable {A R B : Type} {n : B → Nat} {s : SamplingDesign A R n}
  {first : List A} {second : List R} {condition : (B → Bool) → Prop} {ε : ErrorRate}

/-- For each first challenge, lose at least one child per incorrect
    selected parent. Sum the resulting counts before rounding the bound. -/
theorem Coverage.withoutReplacement (N k : Nat) (valid : ε.valid = true)
    (positive : 0 < first.length * second.length) (possible : 0 < choose N k)
    (size : ∀ a ∈ first, (pool n (s.stageOne a)).length = N)
    (law : ∀ a ∈ first, UniformSubset s a second k)
    (risk : ∀ M, condition M →
      (first.map fun a => choose (N - (s.stageOne a).countP M) k).sum * ε.denominator ≤
        first.length * choose N k * ε.numerator) :
    Coverage s first second condition ε := by
  let pairs := fun l : List A => l.flatMap fun a => second.map (Prod.mk a)
  have len : (pairs first).length = first.length * second.length := by
    simp [pairs,List.length_flatMap,List.map_const',List.sum_replicate_nat]
  refine ⟨valid,len.symm ▸ positive,?_⟩
  intro M meets bad forced
  let ok := fun w : A × R => Selected s w (fun b j => ¬bad w.1 b j)
  let ways := fun a => choose (N - (s.stageOne a).countP M) k
  have sum (l : List A) (sub : ∀ a ∈ l, a ∈ first) :
      hits (pairs l) ok * choose N k ≤ (l.map ways).sum * second.length := by
    induction l with
    | nil => simp [hits,pairs]
    | cons a l ih =>
      have mem := sub a (by simp)
      have h := (law a mem).bound M (bad a) (forced a mem)
      simp only [size a mem] at h
      simp only [pairs,hits,List.flatMap_cons,List.countP_append,List.countP_map,List.map_cons,
        List.sum_cons,Nat.add_mul]
      exact Nat.add_le_add h (ih fun i hi => sub i (by simp [hi]))
  change hits (pairs first) ok ≤ ε.allowance (pairs first).length
  rw [len,ErrorRate.allowance,Nat.le_div_iff_mul_le (Nat.lt_of_le_of_lt (Nat.zero_le _)
    (show ε.numerator < ε.denominator from of_decide_eq_true valid))]
  apply Nat.le_of_mul_le_mul_right _ possible
  calc
    _ = hits (pairs first) ok * choose N k * ε.denominator := by ac_rfl
    _ ≤ (first.map ways).sum * second.length * ε.denominator :=
      Nat.mul_le_mul_right _ (sum first fun _ h => h)
    _ = (first.map ways).sum * ε.denominator * second.length := by ac_rfl
    _ ≤ first.length * choose N k * ε.numerator * second.length :=
      Nat.mul_le_mul_right _ (risk M meets)
    _ = _ := by ac_rfl
end Verity.Security
