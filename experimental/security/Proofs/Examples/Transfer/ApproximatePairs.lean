module

public import security.Proofs.Examples.Transfer.PairTask
public import security.Proofs.Transfer.Sources
public import security.Proofs.Transfer.Robust

/-! An approximate vector of binary products. Three input bits can
    force either direction of disagreement between two distinct
    products. Use both directions before discarding unreliable bits. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.PairTask
open Verity Program Classical
variable {V J I : Type} {ws : List (V → Bool)} {s : List V}
  {F : (V → Bool) → Prop} {d maxDegree r f : Nat}

private theorem opposite {A B : (V → Bool) → Bool}
    (left : hits ws F < r * hits ws (fun x => F x ∧ A x = false ∧ B x = true))
    (right : hits ws F < r * hits ws (fun x => F x ∧ B x = false ∧ A x = true)) :
    2 * hits ws F < r * hits ws (fun x => F x ∧ A x ≠ B x) := by
  have split (xs) : hits xs (fun x => F x ∧ A x ≠ B x) =
      hits xs (fun x => F x ∧ A x = false ∧ B x = true) +
      hits xs (fun x => F x ∧ B x = false ∧ A x = true) := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [hits,List.countP_cons,decide_eq_true_eq] at ih ⊢
      by_cases h : F x <;> cases a : A x <;> cases b : B x <;>
        simp [h] at ih ⊢ <;> omega
  rw [split,Nat.mul_add,Nat.two_mul]
  exact Nat.add_lt_add left right

variable (left right : J → V)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (live : J → Prop)
    (safe : ∀ i, live i → left i ∉ s ∧ right i ∉ s)
    (often : ∀ l : List V, l.length ≤ 3 → (∀ v ∈ l, v ∉ s) → ∀ a : V → Bool,
      hits ws F < r * hits ws (fun x => F x ∧ ∀ v ∈ l, x v = a v))

include safe distinct often in
private theorem directed (i j) (hi : live i) (hj : live j) (ne : i ≠ j) :
    hits ws F < r * hits ws (fun x => F x ∧ values left right x i = false ∧
      values left right x j = true) := by
  obtain ⟨v,endpoint,a,b⟩ : ∃ v, (v = left j ∨ v = right j) ∧
      v ≠ left i ∧ v ≠ right i := by
    apply byContradiction
    intro no
    refine ne (distinct i j ?_ ?_).symm
    · exact or_iff_not_imp_left.mpr fun p => byContradiction fun q => no ⟨_,.inl rfl,p,q⟩
    · exact or_iff_not_imp_left.mpr fun p => byContradiction fun q => no ⟨_,.inr rfl,p,q⟩
  have ok : v ∉ s := endpoint.elim (fun e => e.symm ▸ (safe j hj).1)
    (fun e => e.symm ▸ (safe j hj).2)
  have h := often [left i,right i,v] (by simp)
    (by simp [(safe i hi).1,(safe i hi).2,ok]) (fun t => decide (v ≠ t))
  apply Nat.lt_of_lt_of_le h (Nat.mul_le_mul_left _ (hits.mono _ ?_))
  intro x hx
  have l := hx.2 (left i) (by simp)
  have p := hx.2 (right i) (by simp)
  have z : x v = false := by simpa using hx.2 v (by simp)
  refine ⟨hx.1,by simp [values,l,p,a,b],?_⟩
  rcases endpoint with rfl|rfl <;> simp [values,z]

include distinct in
theorem approximate_sources {X : (V → Bool) → I → Bool}
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ i v, left i = v ∨ right i = v → i ∈ incident v)
    (ids : List J) (nd : ids.Nodup)
    (raw : ∀ p, (∃ b, ∀ x, X x p = b) ∨ ∃ v, ∀ x, X x p = x v)
    (law : PatternBound ws id (3*(d+1)) 1)
    {C : CircuitDescription BitOp} (feed : C.Gate → I) (pin : J → C.Gate)
    (high : (7*r)^(d+1)*ws.length < (8*(r-1))^(d+1)*hits ws (fun x =>
      ids.countP (fun i => decide (trace C feed X x (pin i) ≠ values left right x i)) ≤ f)) :
    ids.length ≤ (used C pin).length + 3*d*maxDegree + r*f := by
  let T := values left right
  let y x i := trace C feed X x (pin i)
  let wrong x i := decide (y x i ≠ T x i)
  let E x := ids.countP (wrong x) ≤ f
  obtain ⟨s,F,len,sub,fixed,pos,rich⟩ := frequent_slice (k := 3) (a := 1) (b := r)
    (E := E) law (by rw [Nat.one_mul]; exact high)
  simp only [id_eq,Nat.one_mul] at rich
  obtain ⟨good,uniq,inIds,count,ok⟩ :=
    reliable ids nd wrong (e := f) (fun x h => sub x h) r pos
  obtain ⟨l,once,remain,num,away⟩ := Parents.remove_incident good uniq s incident degree
  have live (i) (hi : i ∈ l) : left i ∉ s ∧ right i ∉ s :=
    ⟨fun h => away i hi _ h (covers _ _ (.inl rfl)),fun h => away i hi _ h (covers _ _ (.inr rfl))⟩
  have rate i (hi : i ∈ l) : r * hits ws (fun x => F x ∧ y x i ≠ T x i) ≤ hits ws F := by
    simpa [wrong] using ok i (remain hi)
  suffices cost : l.length ≤ (used C pin).length by
    have := Nat.mul_le_mul_right maxDegree len
    omega
  refine count_sources (C := C) (feed := feed) (X := X) (T := y)
    (E := fun _ => True) (F := fun _ => True)
    (fun _ _ => rfl) (fun _ => id) _ once ?_ ?_
  · intro i hi j hj eq
    apply byContradiction
    intro ne
    have one := directed left right distinct (· ∈ l) live rich i j hi hj ne
    have two := directed left right distinct (· ∈ l) live rich j i hj hi (Ne.symm ne)
    have diff := opposite (A := fun x => T x i) (B := fun x => T x j) one two
    have le := hits.split ws (a := fun x => F x ∧ T x i ≠ T x j)
        (b := fun x => F x ∧ y x i ≠ T x i) (c := fun x => F x ∧ y x j ≠ T x j) (by
      intro x hx
      by_cases h : y x i = T x i
      · exact .inr ⟨hx.1,fun h' => hx.2 (h.symm.trans ((eq x trivial).trans h'))⟩
      exact .inl ⟨hx.1,h⟩)
    apply Nat.not_le_of_gt diff
    apply Nat.le_trans (Nat.mul_le_mul_left _ le)
    rw [Nat.mul_add,Nat.two_mul]
    exact Nat.add_le_add (rate i hi) (rate j hj)
  intro i hi p eq
  have clash b (same : ∀ x, F x → X x p = b) : False := by
    have lo := rich [left i,right i] (by simp)
      (by simp [(live i hi).1,(live i hi).2]) (fun _ => b)
    apply Nat.not_le_of_gt lo
    apply Nat.le_trans _ (rate i hi)
    apply Nat.mul_le_mul_left
    apply hits.mono
    intro x hx
    exact ⟨hx.1,by simp [eq x trivial,same x hx.1,T,values,hx.2 _ (by simp : left i ∈ [left i,right i]),
      hx.2 _ (by simp : right i ∈ [left i,right i])]⟩
  rcases raw p with ⟨b,h⟩|⟨v,h⟩
  · exact clash b (fun x _ => h x)
  by_cases inside : v ∈ s
  · obtain ⟨w,_,hw⟩ := List.countP_pos_iff.mp pos
    exact clash (w v) (fun x hx => (h x).trans (fixed v inside x w hx (of_decide_eq_true hw)))
  have lo := rich [left i,right i,v] (by simp)
    (by simp [(live i hi).1,(live i hi).2,inside]) (fun _ => true)
  apply Nat.not_le_of_gt lo
  apply Nat.le_trans _ (rate i hi)
  apply Nat.mul_le_mul_left
  apply hits.mono
  intro x hx
  have a := hx.2 (left i) (by simp)
  have b := hx.2 (right i) (by simp)
  have c := hx.2 v (by simp)
  exact ⟨hx.1,by simp [eq x trivial,h,T,values,a,b,c]⟩

end Verity.Transfer.PairTask
