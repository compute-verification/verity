module

public import security.Proofs.Training.Labels
public import security.Proofs.Causality

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Learn a binary linear rule from labels on the 2d standard basis
   vectors. Test on the diagonal (q,q), disjoint from every basis input. -/
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {d : Nat}

abbrev Data (d : Nat) := Bits d × Bits d

def weights (w : Data d) : Bits d := fun i => w.1 i ^^ w.2 i

def predict : {n : Nat} → Bits n → Bits n → Bool
  | 0, _, _ => false
  | _+1, w, q => (w 0 && q 0) ^^ predict (w ∘ Fin.succ) (q ∘ Fin.succ)

/-- The latent rule on arbitrary features. The two halves of w are
    exactly its labels on the standard basis. -/
def label (w : Data d) (x y : Bits d) := predict w.1 x ^^ predict w.2 y

theorem diagonal (w : Data d) (q : Bits d) :
    label w q q = predict (weights w) q := by
  induction d with
  | zero => rfl
  | succ d ih =>
    have h := ih (w.1 ∘ Fin.succ, w.2 ∘ Fin.succ) (q ∘ Fin.succ)
    unfold label weights at *
    simp only [predict,Function.comp_apply] at *
    erw [← h]
    have shuffle (a b c e : Bool) : (a ^^ b ^^ (c ^^ e)) = (a ^^ c ^^ (b ^^ e)) := by
      cases a <;> cases b <;> cases c <;> cases e <;> rfl
    cases q 0 <;> simp only [Bool.and_false, Bool.and_true, Bool.false_xor]
    exact shuffle _ _ _ _

def mistakes (w : Data d) (f : Bits d → Bool) :=
  (vectors d).countP fun q => label w q q != f q

/-- Strictly less than one quarter error on fresh diagonal inputs.
    A predictor is any fixed function of the information retained. -/
def learned (w : Data d) (f : Bits d → Bool) := 4 * mistakes w f < 2^d

private def flip (i : Fin d) (q : Bits d) : Bits d :=
  fun j => if j = i then !q j else q j

private theorem toggle (u q : Bits d) (i : Fin d) :
    predict u (flip i q) = (predict u q ^^ u i) := by
  induction d with
  | zero => exact Fin.elim0 i
  | succ d ih =>
    cases i using Fin.cases with
    | zero =>
      have h : flip (0 : Fin (d+1)) q ∘ Fin.succ = q ∘ Fin.succ := by
        funext j; simp [flip,Fin.succ_ne_zero]
      simp only [predict,h]
      have f : flip (0 : Fin (d+1)) q 0 = !q 0 := by simp [flip]
      rw [f]
      cases u 0 <;> cases q 0 <;> cases predict (u ∘ Fin.succ) (q ∘ Fin.succ) <;> rfl
    | succ i =>
      have h : flip i.succ q ∘ Fin.succ = flip i (q ∘ Fin.succ) := by
        funext j; simp [flip]
      have f : flip i.succ q 0 = q 0 := by simp [flip,Ne.symm (Fin.succ_ne_zero i)]
      simp only [predict,h,f,ih,Function.comp_apply,Bool.xor_assoc]

private theorem half (u v : Bits d) (ne : u ≠ v) :
    2 * (vectors d).countP (fun q => predict u q != predict v q) = 2^d := by
  have existsIndex : ∃ i, u i ≠ v i := Classical.byContradiction fun h =>
    ne (funext fun i => Classical.byContradiction fun bad => h ⟨i,bad⟩)
  obtain ⟨i,diff⟩ := existsIndex
  have twice (q : Bits d) : flip i (flip i q) = q := by
    funext j; by_cases e : j = i <;> simp [flip,e]
  have unique : ((vectors d).map (flip i)).Nodup := by
    apply List.pairwise_map.mpr
    exact (distinct d).imp fun neq eq => neq (by
      simpa only [twice] using congrArg (flip i) eq)
  have perm : ((vectors d).map (flip i)).Perm (vectors d) := by
    apply (List.perm_ext_iff_of_nodup unique (distinct d)).mpr
    exact fun q => ⟨fun _ => complete q,fun _ => List.mem_map.mpr ⟨_,complete _,twice q⟩⟩
  let p := fun q => predict u q != predict v q
  have complement (q) : p (flip i q) = !p q := by
    unfold p
    rw [toggle,toggle]
    cases hu : u i <;> cases hv : v i <;> simp [hu,hv] at diff
    all_goals cases predict u q <;> cases predict v q <;> rfl
  have count (l : List (Bits d)) :
      l.countP (p ∘ flip i) + l.countP p = l.length := by
    induction l with
    | nil => rfl
    | cons q l ih =>
      simp only [List.countP_cons,Function.comp_apply,complement,List.length_cons]
      cases p q <;> simp <;> omega
  have same := perm.countP_eq p
  rw [List.countP_map] at same
  have h := count (vectors d)
  rw [same,size] at h
  exact (Nat.two_mul _).trans h

/-- No classifier, linear or otherwise, can reach the target for two
    different rules. The strict inequality matters at the midpoint. -/
theorem identifies {u v : Data d} {f : Bits d → Bool}
    (one : learned u f) (two : learned v f) : weights u = weights v := by
  apply Classical.byContradiction
  intro ne
  have dist := half _ _ ne
  have triangle (l : List (Bits d)) :
      l.countP (fun q => predict (weights u) q != predict (weights v) q) ≤
        l.countP (fun q => label u q q != f q) + l.countP (fun q => label v q q != f q) := by
    induction l with
    | nil => exact Nat.le_refl _
    | cons q l ih =>
      simp only [List.countP_cons,diagonal] at *
      cases predict (weights u) q <;> cases predict (weights v) q <;> cases f q <;> simp <;> omega
  have le := triangle (vectors d)
  unfold learned mistakes at one two
  simp only [diagonal] at le one two
  omega

theorem exact_fit (w : Data d) : learned w (predict (weights w)) := by
  have empty (l : List (Bits d)) :
      l.countP (fun q => label w q q != predict (weights w) q) = 0 := by
    induction l with
    | nil => rfl
    | cons q l ih => simp only [List.countP_cons,diagonal] at *; simp
  simp only [learned,mistakes,empty,Nat.mul_zero]
  exact Nat.pow_pos (by decide)

/-- Any linear predictor meeting the target has the required weights. -/
theorem linear {w : Data d} {z : Bits d} (ok : learned w (predict z)) :
    weights w = z := by
  let b : Data d := (z,fun _ => false)
  have eq : weights b = z := by funext i; simp [weights,b]
  have fit := exact_fit b
  rw [eq] at fit
  exact (identifies ok fit).trans eq

def basis (i : Fin d) : Bits d := fun j => decide (j = i)

private theorem zero (u : Bits d) : predict u (fun _ => false) = false := by
  induction d with
  | zero => rfl
  | succ d ih => rw [predict,Bool.and_false,Bool.false_xor]; exact ih (u ∘ Fin.succ)

private theorem coordinate (u : Bits d) (i : Fin d) : predict u (basis i) = u i := by
  induction d with
  | zero => exact Fin.elim0 i
  | succ d ih =>
    cases i using Fin.cases with
    | zero =>
      have h : basis (0 : Fin (d+1)) ∘ Fin.succ = fun _ => false := by
        funext j; simp [basis, Fin.succ_ne_zero]
      rw [predict,h,zero]
      simp [basis]
    | succ i =>
      have h : basis i.succ ∘ Fin.succ = basis i := by funext j; simp [basis]
      have e : basis i.succ 0 = false := by simp [basis,Ne.symm (Fin.succ_ne_zero i)]
      rw [predict,h,e,ih]
      simp

theorem training_labels (w : Data d) (i : Fin d) :
    label w (basis i) (fun _ => false) = w.1 i ∧
    label w (fun _ => false) (basis i) = w.2 i := by
  simp only [label,coordinate,zero,Bool.false_xor,Bool.xor_false,and_self]

def worlds (d : Nat) := product (vectors d) (vectors d)

theorem population (d : Nat) : (worlds d).length = 2^d * 2^d := by
  rw [worlds,product_size,size]

theorem unique (d : Nat) : (worlds d).Nodup := product_unique (distinct d) (distinct d)

def side (left : Bool) (w : Data d) := if left then w.1 else w.2

theorem recover {u v : Data d} {left : Bool}
    (h : side left u = side left v) (e : weights u = weights v) : u = v := by
  have cancel (x y z : Bool) (eq : (x ^^ y) = (x ^^ z)) : y = z := by
    cases x <;> cases y <;> cases z <;> first | rfl | contradiction
  cases left with
  | true =>
    change u.1 = v.1 at h
    refine Prod.ext h (funext fun i => cancel (v.1 i) _ _ ?_)
    simpa only [weights,h] using congrFun e i
  | false =>
    change u.2 = v.2 at h
    refine Prod.ext (funext fun i => cancel (v.2 i) _ _ ?_) h
    rw [Bool.xor_comm (v.2 i),Bool.xor_comm (v.2 i)]
    simpa only [weights,h] using congrFun e i

/-- Any model, even one that postpones all computation until prediction.
    Count success jointly with the resource event on the original population. -/
theorem information {A : Type} {E : Data d → Prop} {seen : Data d → A} {N : Nat}
    (cap : possibilities E seen N) (model : A → Bits d → Bool) :
    hits (worlds d) (fun w => E w ∧ learned w (model (seen w))) ≤ 2^d * N := by
  apply ((bits E (side true)).pair cap).restrict (fun _ h => h.1) |>.count _ (unique d)
  intro u v hu hv h
  obtain ⟨one,same⟩ := Prod.mk.inj h
  exact recover one (identifies (by rw [same] at hu; exact hu.2) hv.2)

end Verity.Learning
