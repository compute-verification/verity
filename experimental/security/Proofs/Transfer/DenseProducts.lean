module

public import security.Proofs.Transfer.Density
public import security.Proofs.Transfer.Products
public import security.Proofs.Transfer.Structural

/-! Recover information from agreement on a large family. A smaller
    family suffices to identify which gates must be present. All private
    outputs are still recovered on the original family of matches. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program InputComplexity Classical
variable {W V I J A D : Type} {X : W → I → Bool} {T : W → J → Bool}
    {ws : List W} {E : W → Prop} {d maxDegree : Nat}

/-- Remove edges incident to the fixed vertices. Repetition in the
    deletion list only weakens the bound. -/
theorem remove_incident (js : List J) (nd : js.Nodup) (s : List V)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree) :
    ∃ l : List J, l.Nodup ∧ l ⊆ js ∧ js.length ≤ l.length+s.length*maxDegree ∧
      ∀ j ∈ l, ∀ v ∈ s, j ∉ incident v := by
  induction s generalizing js with
  | nil => exact ⟨js,nd,fun _ h => h,by simp,by simp⟩
  | cons v s ih =>
    let cut := js.filter (fun j => decide (j ∈ incident v))
    let keep := js.filter (fun j => decide (j ∉ incident v))
    have sub : cut ⊆ incident v := fun _ h => of_decide_eq_true (List.mem_filter.mp h).2
    have bound := Nat.le_trans ((show cut.Nodup from nd.filter _).length_le_of_subset sub) (degree v)
    have split : cut.length + keep.length = js.length := by
      unfold cut keep
      clear bound sub
      induction js with
      | nil => rfl
      | cons j js prev =>
        have h := prev (List.nodup_cons.mp nd).2
        by_cases e : j ∈ incident v <;> simp [e] at h ⊢ <;> omega
    obtain ⟨l,uniq,stay,ct,rest⟩ := ih keep (nd.filter _)
    refine ⟨l,uniq,fun _ h => (List.mem_filter.mp (stay h)).1,?_,?_⟩
    · rw [List.length_cons,Nat.succ_mul]
      omega
    intro j hj a ha
    rcases List.mem_cons.mp ha with rfl|ha
    · exact of_decide_eq_true (List.mem_filter.mp (stay hj)).2
    · exact rest j hj a ha

/-- A simple graph of binary products. On a family of mass above
    (31/32)^(d+1), at most 5*d*maxDegree edges need be discarded, where maxDegree is
    maximum degree. Each raw port depends on at most one vertex bit on E. -/
theorem dense_products (u : W → V → Bool) (flip : V → W → W)
    (law : ∀ v, (ws.map (flip v)).Perm ws)
    (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i)
    (left right : J → V) (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (product : ∀ w, E w → ∀ i, T w i = (u w (left i) && u w (right i)))
    (raw : ∀ _i : J, ∀ k, ∃ v, ∀ w z, E w → E z → u w v = u z v → X w k = X z k)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (js : List J) (nd : js.Nodup)
    (large : 31^(d+1) * ws.length < 32^(d+1) * hits ws E) :
    ∃ (l : List J) (F : W → Prop), l.Nodup ∧ l ⊆ js ∧ js.length ≤ l.length+5*d*maxDegree ∧
      (∀ w, F w → E w) ∧ Probes X (fun w (j : {j // j ∈ l}) => T w j.val) F := by
  obtain ⟨s,F,len,sub,fixed,rich⟩ :=
    dense_slice (u := u) (k := 5) (d := d) flip law change large
  obtain ⟨l,uniq,stay,count,live⟩ := remove_incident js nd s incident degree
  refine ⟨l,F,uniq,stay,Nat.le_trans count (Nat.add_le_add_left (Nat.mul_le_mul_right _ len) _),sub,?_⟩
  let L (j : {j // j ∈ l}) : {v // v ∉ s} :=
    ⟨left j.val,fun h => live j.val j.property _ h (covers _ _ (.inl rfl))⟩
  let R (j : {j // j ∈ l}) : {v // v ∉ s} :=
    ⟨right j.val,fun h => live j.val j.property _ h (covers _ _ (.inr rfl))⟩
  apply product_probes (fun w (v : {v // v ∉ s}) => u w v.val) L R
  · exact fun i e => apart i.val (congrArg Subtype.val e)
  · intro i j a b
    exact Subtype.ext (distinct i.val j.val
      (a.imp (congrArg Subtype.val) (congrArg Subtype.val))
      (b.imp (congrArg Subtype.val) (congrArg Subtype.val)))
  · exact fun w h i => product w (sub w h) i.val
  · intro i a
    obtain ⟨v,dep⟩ := raw i.val a
    by_cases mem : v ∈ s
    · exact ⟨L i,fun w z h k _ => dep w z (sub w h) (sub z k) (fixed v mem w z h k)⟩
    · exact ⟨⟨v,mem⟩,fun w z h k => dep w z (sub w h) (sub z k)⟩
  · intro a b c e f r
    obtain ⟨w,ok,h⟩ := rich [a,b,c,e,f] (by simp) r
    exact ⟨w,ok,h a (by simp),h b (by simp),h c (by simp),h e (by simp),h f (by simp)⟩

end Verity.Transfer.Parents
