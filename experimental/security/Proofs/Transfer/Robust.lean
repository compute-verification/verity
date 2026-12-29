import security.Proofs.Transfer.Density

/-! Recover small patterns despite errors that move between draws.
If a desired pattern has no clean witness, every occurrence in E
uses up at least one error. Try patterns on disjoint coordinates.
A weighted count bounds how often this can happen. -/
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

private noncomputable def spent (s err : List V) := err.countP fun v => decide (v ∈ s)

private theorem more (s l err : List V) :
    spent s err ≤ spent (s++l) err ∧
    ((∃ v ∈ l, v ∉ s ∧ v ∈ err) → spent s err < spent (s++l) err) := by
  induction err with
  | nil => simp [spent]
  | cons v err ih =>
    simp only [spent,List.countP_cons,decide_eq_true_eq,List.mem_append] at ih ⊢
    constructor
    · split <;> split <;> grind
    · rintro ⟨i,m,no,yes⟩
      rcases List.mem_cons.mp yes with rfl|mem
      · simp only [m,no,or_true,ite_false,ite_true]; omega
      · have h := ih.2 ⟨i,m,no,mem⟩
        split <;> split <;> grind


private def clean (u : W → V → Bool) (E : W → Prop) (err : W → List V)
    (k : Nat) (s : List V) :=
  ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ s) → ∀ r : V → Bool,
    ∃ w, E w ∧ pattern u l r w ∧ ∀ v ∈ l, v ∉ err w

include law change in
private theorem accumulate (E : W → Prop) (err : W → List V) (k d : Nat)
    (no : ∀ s : List V, s.length ≤ k*d → ¬clean u E err k s)
    (n : Nat) (limit : n ≤ d+1) :
    ∃ (s : List V) (f : W → Nat), s.length ≤ k*n ∧
      (∀ v, v ∉ s → ∀ w, f (flip v w) = f w) ∧
      (2^k)^n * mass ws f ≤ (2^(k+1)-1)^n * ws.length ∧
      ∀ w, E w → 2^n ≤ f w * 2^(spent s (err w)) := by
  induction n with
  | zero =>
    refine ⟨[],fun _ => 1,by simp,fun _ _ _ => rfl,?_,?_⟩
    · simp [mass,List.map_const',List.sum_replicate_nat]
    · intro w _
      simp only [Nat.pow_zero,Nat.one_mul]
      exact Nat.pow_pos (by decide)
  | succ n ih =>
    obtain ⟨s,f,sz,inv,upper,lower⟩ := ih (by omega)
    have missing : ∃ l : List V, l.length ≤ k ∧ (∀ v ∈ l, v ∉ s) ∧ ∃ r : V → Bool,
        ¬∃ w, E w ∧ pattern u l r w ∧ ∀ v ∈ l, v ∉ err w := by
      apply byContradiction
      intro none
      apply no s (Nat.le_trans sz (Nat.mul_le_mul_left _ (by omega)))
      exact fun l len fresh r => byContradiction (fun h => none ⟨l,len,fresh,r,h⟩)
    obtain ⟨l,len,fresh,r,hole⟩ := missing
    refine ⟨s++l,step u l r f,by rw [List.length_append,Nat.mul_succ]; omega,?_,?_,?_⟩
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
    · intro w hw
      have m := more s l (err w)
      rw [Nat.pow_succ,Nat.mul_comm]
      apply Nat.le_trans (Nat.mul_le_mul_left _ (lower w hw))
      unfold step
      split
      · rename_i matchBits
        have touch : ∃ v ∈ l, v ∉ s ∧ v ∈ err w := by
          apply byContradiction
          intro none
          exact hole ⟨w,hw,matchBits,fun v hv h => none ⟨v,hv,fresh v hv,h⟩⟩
        rw [Nat.mul_left_comm,Nat.mul_comm 2,← Nat.pow_succ]
        exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) (m.2 touch))
      · rw [← Nat.mul_assoc]
        exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) m.1)


private theorem charge {a b : Nat} (l : List W) (E : W → Prop) (f : W → Nat)
    (h : ∀ w, E w → a ≤ f w * b) : a * hits l E ≤ mass l f * b := by
  induction l with
  | nil => simp [hits,mass]
  | cons w l ih =>
    simp only [hits,List.countP_cons,decide_eq_true_eq,Nat.mul_add,mass,List.map_cons,
      List.sum_cons,Nat.add_mul] at ih ⊢
    split
    · rename_i ok; have := h w ok; omega
    · omega

end Robust

open Robust

/-- At most e coordinates are marked on each draw of E. Except for at
    most k*d coordinates, every local prescription has a witness in E
    on which none of its coordinates is marked. No common clean draw
    is required and the marks need not be independent of the values. -/
theorem robust_patterns {E : W → Prop} {k d e : Nat}
    (flip : V → W → W) (law : ∀ v, (ws.map (flip v)).Perm ws)
    (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i)
    (err : W → List V) (few : ∀ w, E w → (err w).length ≤ e)
    (large : 2^e * (2^(k+1)-1)^(d+1) * ws.length < (2^(k+1))^(d+1) * hits ws E) :
    ∃ s : List V, s.length ≤ k*d ∧ ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ s) →
      ∀ r : V → Bool, ∃ w, E w ∧ (∀ v ∈ l, u w v = r v) ∧ ∀ v ∈ l, v ∉ err w := by
  apply byContradiction
  intro none
  obtain ⟨s,f,_,_,upper,lower⟩ := accumulate flip law change E err k d
    (fun s len yes => none ⟨s,len,yes⟩) (d+1) (Nat.le_refl _)
  have count := charge (a := 2^(d+1)) (b := 2^e) ws E f (by
    intro w hw
    apply Nat.le_trans (lower w hw)
    exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide)
      (Nat.le_trans (show spent s (err w) ≤ (err w).length from List.countP_le_length) (few w hw))))
  apply Nat.not_le_of_gt large
  rw [Nat.pow_succ 2 k,Nat.mul_pow,Nat.mul_assoc ((2^k)^(d+1))]
  refine Nat.le_trans (Nat.mul_le_mul_left _ count) ?_
  rw [← Nat.mul_assoc,Nat.mul_comm _ (2^e),Nat.mul_assoc (2^e)]
  exact Nat.mul_le_mul_left _ upper

end Verity.Transfer
