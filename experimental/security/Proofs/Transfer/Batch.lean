import security.Proofs.Transfer.Sampling
import security.Proofs.Transfer.ShortMasks

/-! A batch of sampled rows, one parity answer. Both masks are fresh
    and independent. The answer must be the parity of the report
    chosen before the sample. No binding of a message is assumed here. -/
set_option autoImplicit false
namespace Verity.Transfer.Batch
open Verity Classical SPOT ShortMasks
variable {W I J : Type} {r e h n : Nat}

/-- XOR of the selected bits in a vector. -/
def dot (js : List J) (mask v : J → Bool) :=
  parity mask (js.filter v)

private theorem equal (js : List J) (x y z : J → Bool) :
    (dot js z x ^^ dot js z y) = dot js z (fun j => x j ^^ y j) := by
  induction js with
  | nil => rfl
  | cons a l ih =>
    unfold dot at ih ⊢
    cases hx : x a <;> cases hy : y a <;>
      simp [hx,hy,parity,← ih] <;>
      cases z a <;> cases parity z (l.filter x) <;> cases parity z (l.filter y) <;> rfl

theorem half {zs : List (J → Bool)} (bits : Uniform zs)
    (js : List J) (nd : js.Nodup) (full : ∀ j, j ∈ js)
    (x y : J → Bool) (diff : x ≠ y) :
    2 * hits zs (fun z => dot js z x = dot js z y) = zs.length := by
  let d := fun i => x i ^^ y i
  have ne : js.filter d ≠ [] := by
    intro h
    apply diff
    funext i
    have no := List.filter_eq_nil_iff.mp h i (full i)
    unfold d at no
    simpa using no
  rw [hits.count zs (fun z => !(dot js z d)) (by
    intro z
    unfold d
    rw [← equal]
    cases dot js z x <;> cases dot js z y <;> decide)]
  exact fair_row bits _ (nd.filter _) ne

/-- On a fraction of rows an inner check might accept always.
    On other rows use the pointwise bound. -/
private theorem average (xs : List I) (ys : List J) (same : I → Prop)
    (check : I × J → Prop) (a : Nat)
    (bound : ∀ x ∈ xs, ¬same x →
      (a+1)*hits ys (fun y => check (x,y)) ≤ a*ys.length) :
    (a+1)*hits (pairs xs ys) check ≤ (a*xs.length + hits xs same)*ys.length := by
  rw [count_rows]
  induction xs with
  | nil => simp [hits]
  | cons x xs ih =>
    have tail := ih (fun i hi => bound i (List.mem_cons_of_mem _ hi))
    have first := bound x (List.mem_cons_self ..)
    have size : hits ys (fun y => check (x,y)) ≤ ys.length := List.countP_le_length
    by_cases h : same x
    · have all := Nat.mul_le_mul_left (a+1) size
      rw [List.map_cons,List.sum_cons,Nat.mul_add]
      apply Nat.le_trans (Nat.add_le_add all tail)
      simp only [hits,List.countP_cons,decide_eq_true_eq,h,ite_true,List.length_cons,Nat.mul_succ,
        Nat.add_mul,Nat.one_mul] at *
      omega
    · have hb := first h
      rw [List.map_cons,List.sum_cons,Nat.mul_add]
      apply Nat.le_trans (Nat.add_le_add hb tail)
      simp only [hits,List.countP_cons,decide_eq_true_eq,h,ite_false,List.length_cons,Nat.mul_succ,
        Nat.add_mul,Nat.zero_mul] at *
      omega

abbrev Masks (I J : Type) := (I → Bool) × (J → Bool)

/-- An entry participates when both its row bit and its column bit
    are set. Independent masks on both axes give one answer bit. -/
def parity2 (is : List I) (js : List J) (M : I → J → Bool) (z : Masks I J) :=
  dot js z.2 (fun j => dot is z.1 (fun i => M i j))

theorem matrix {as : List (I → Bool)} {bs : List (J → Bool)}
    (a : Uniform as) (b : Uniform bs)
    (is : List I) (ni : is.Nodup) (fi : ∀ i, i ∈ is)
    (js : List J) (nj : js.Nodup) (fj : ∀ j, j ∈ js)
    (M N : I → J → Bool) (diff : M ≠ N) :
    4 * hits (pairs as bs) (fun z => parity2 is js M z = parity2 is js N z) ≤
      3 * (pairs as bs).length := by
  let col := fun (P : I → J → Bool) z j => dot is z (fun i => P i j)
  let same := fun z => col M z = col N z
  have one : 2 * hits as same ≤ as.length := by
    obtain ⟨j,hj⟩ : ∃ j, (fun i => M i j) ≠ fun i => N i j := by
      apply byContradiction
      intro h
      exact diff (funext fun i => funext fun j =>
        congrFun (not_not.mp (fun e => h ⟨j,e⟩)) i)
    rw [← half a is ni fi _ _ hj]
    exact Nat.mul_le_mul_left 2 (hits.mono _ (fun _ h => congrFun h j))
  have two := average as bs same (fun z => parity2 is js M z = parity2 is js N z) 1
    (fun z _ ne => by
      simpa [col,parity2] using Nat.le_of_eq (half b js nj fj (col M z) (col N z) ne))
  have le := Nat.mul_le_mul_right bs.length one
  rw [pairs_length]
  rw [Nat.add_mul (1 * as.length),Nat.one_mul] at two
  rw [Nat.mul_assoc] at le
  omega

abbrev Query (I J : Type) (r : Nat) := List I × Masks (Fin r) J

def queries (ids : List I) (as : List (Bits r)) (bs : List (J → Bool)) :=
  pairs (draws ids r) (pairs as bs)

def slice (M : I × J → Bool) (xs : List I) (i : Fin r) (j : J) :=
  match xs[i.val]? with
  | some x => M (x,j)
  | none => false

def answer (js : List J) (M : I × J → Bool) (z : Query I J r) :=
  parity2 (List.finRange r) js (slice M z.1) z.2

private theorem one {as : List (Bits r)} {bs : List (J → Bool)}
    (a : Uniform as) (b : Uniform bs)
    (ids : List I) (pos : 0 < ids.length)
    (js : List J) (nj : js.Nodup) (fj : ∀ j, j ∈ js)
    (M N : I × J → Bool)
    (wrong : I → Bool) (detect : ∀ i, wrong i = true → ∃ j, M (i,j) ≠ N (i,j))
    (many : ids.length ≤ r * ids.countP wrong) :
    8 * hits (queries ids as bs) (fun z => answer js M z = answer js N z) ≤
      7 * (queries ids as bs).length := by
  let clean i := decide (¬wrong i = true)
  let same (xs : List I) := ∀ i ∈ xs, wrong i ≠ true
  have ct : 2 * hits (draws ids r) same ≤ (draws ids r).length := by
    have eq : ids.length = ids.countP wrong + ids.countP clean :=
      List.length_eq_countP_add_countP wrong
    have valid : 0 < r := Nat.pos_of_ne_zero fun h => by rw [h,Nat.zero_mul] at many; omega
    have miss := repeated_bound (N := ids.length) (a := ids.countP clean)
      valid (by rwa [show ids.length - ids.countP clean = ids.countP wrong by omega])
      List.countP_le_length 1
    rw [hits.count _ (fun l => l.all clean) (fun l => by simp [same,clean,List.all_eq_true]),
      draws_length,draws_count,Nat.mul_comm]
    simpa only [Nat.mul_one,Nat.pow_one] using miss
  let test := fun z : Query I J r => answer js M z = answer js N z
  have le := average (draws ids r) (pairs as bs) same test 3 (by
    intro xs mem no
    have size (k) (l : List I) (h : l ∈ draws ids k) : l.length = k := by
      induction k generalizing l with
      | zero => simp [draws] at h; simp [h]
      | succ k ih =>
        obtain ⟨x,_,m⟩ := List.mem_flatMap.mp h
        obtain ⟨t,ht,rfl⟩ := List.mem_map.mp m
        simp [ih t ht]
    refine matrix a b _ (List.nodup_finRange _) List.mem_finRange js nj fj
      (slice M xs) (slice N xs) ?_
    intro eq
    apply no
    intro i hi bad
    obtain ⟨j,ne⟩ := detect i bad
    obtain ⟨u,rfl⟩ := List.get_of_mem hi
    have lt := size r xs mem
    have h := congrFun (congrFun eq (u.cast lt)) j
    apply ne
    simpa [slice,u.isLt] using h)
  have scaled := Nat.mul_le_mul_right (pairs as bs).length ct
  rw [Nat.mul_assoc] at scaled
  unfold queries
  rw [pairs_length]
  rw [Nat.add_mul (3 * (draws ids r).length),Nat.mul_assoc 3] at le
  change 8 * hits (pairs (draws ids r) (pairs as bs)) test ≤ _
  omega

/-- Repeat independent one-bit checks. Each query reads r rows
    with replacement and uses r + js.length independent mask bits. -/
theorem audit {as : List (Bits r)} {bs : List (J → Bool)} {ws : List W}
    (a : Uniform as) (b : Uniform bs)
    (ids : List I) (pos : 0 < ids.length)
    (js : List J) (nj : js.Nodup) (fj : ∀ j, j ∈ js)
    (M N : W → I × J → Bool)
    (wrong : W → I → Bool) (detect : ∀ w i, wrong w i = true → ∃ j, M w (i,j) ≠ N w (i,j))
    (enough : ids.length ≤ r*(e+1)) (repeatCount : 7^n * 2^h ≤ 8^n) :
    AcceptedOutside ws (draws (queries ids as bs) n)
      (fun w zs => ∀ z ∈ zs, answer js (M w) z = answer js (N w) z)
      (fun _ => id) (fun _ w => ¬e < ids.countP (wrong w)) 1 (2^h) := by
  let qs := queries ids as bs
  let pass w (z : Query I J r) := answer js (M w) z = answer js (N w) z
  let event (p : W × List (Query I J r)) :=
    (∀ z ∈ p.2, pass p.1 z) ∧ ¬¬e < ids.countP (wrong p.1)
  have row (w) : 2^h * hits (draws qs n) (fun zs => event (w,zs)) ≤ (draws qs n).length := by
    by_cases bad : e < ids.countP (wrong w)
    · let agree := fun z => decide (pass w z)
      have bound : 8 * qs.countP agree ≤ 7 * qs.length := by
        have le := one a b ids pos js nj fj (M w) (N w) (wrong w) (detect w)
          (Nat.le_trans enough (Nat.mul_le_mul_left r bad))
        rwa [hits.count _ agree (fun _ => by simp [agree,pass])] at le
      rw [hits.count _ (fun zs => zs.all agree) (by simp [event,agree,bad,List.all_eq_true]),
        draws_count,draws_length]
      apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (a := 8) (n := n) (by decide))
      rw [Nat.mul_left_comm,← Nat.mul_pow]
      apply Nat.le_trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left bound _))
      rw [Nat.mul_pow,← Nat.mul_assoc,Nat.mul_comm (2^h)]
      exact Nat.mul_le_mul_right _ repeatCount
    · simp [hits,event,bad]
  have all := bound_rows ws (draws qs n) event (fun _ => True) (2^h) (draws qs n).length
    (fun w _ => by rw [ite_true]; exact row w)
  rw [show hits ws (fun _ => True) = ws.length by simp [hits]] at all
  unfold AcceptedOutside
  rw [Nat.one_mul,pairs_length]
  exact all

end Verity.Transfer.Batch
