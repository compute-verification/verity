import security.Proofs.Transfer.Finite

/-! A large event contains a slice realizing all patterns on small sets
of the remaining coordinates. The event can depend on every input bit.
The slice witnesses structural tests. We never condition security on it. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Classical
variable {W V : Type} {ws : List W} {u : W → V → Bool}

/-- The map fixes the listed bits and leaves the others unchanged. -/
private def Fixes (u : W → V → Bool) (l : List V) (f : W → W) :=
  (∀ v ∈ l, ∀ w z, u (f w) v = u (f z) v) ∧
  (∀ v, v ∉ l → ∀ w, u (f w) v = u w v)

private theorem combine {l r : List V} {f g : W → W}
    (a : Fixes u l f) (b : Fixes u r g) : Fixes u (l ++ r) (f ∘ g) := by
  constructor
  · intro v mem w z
    by_cases h : v ∈ l
    · exact a.1 v h _ _
    rw [Function.comp_apply,Function.comp_apply,a.2 v h,a.2 v h]
    exact b.1 v ((List.mem_append.mp mem).resolve_left h) w z
  · intro v h w
    simp only [List.mem_append,not_or] at h
    exact (a.2 v h.1 _).trans (b.2 v h.2 w)

private theorem grow {m n a b : Nat} (le : m ≤ n) (pos : 0 < m)
    (h : m*a ≤ (m-1)*b) : n*a ≤ (n-1)*b := by
  have ab := Nat.le_of_mul_le_mul_left (Nat.le_trans h
    (Nat.mul_le_mul_right b (Nat.sub_le m 1))) pos
  have e : n-1 = (m-1)+(n-m) := by omega
  conv => lhs; rw [show n = m+(n-m) by omega]
  rw [e,Nat.add_mul,Nat.add_mul]
  exact Nat.add_le_add h (Nat.mul_le_mul_left _ ab)

variable (flip : V → W → W) (law : ∀ v, (ws.map (flip v)).Perm ws)
    (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i)

include law in
private theorem halve (E : W → Prop) (v : V) (b : Bool) :
    2 * hits ws E = hits ws (fun w => E (if u w v = b then w else flip v w)) +
        hits ws (fun w => E (if u w v = b then flip v w else w)) := by
  have eq (l : List W) : hits l E + hits l (E ∘ flip v) =
      hits l (fun w => E (if u w v = b then w else flip v w)) +
      hits l (fun w => E (if u w v = b then flip v w else w)) := by
    induction l with
    | nil => rfl
    | cons w l ih =>
      simp only [hits,List.countP_cons,Function.comp_apply] at ih ⊢
      by_cases h : u w v = b <;> simp only [h,ite_true,ite_false] <;> omega
  rw [Nat.two_mul]
  exact (congrArg (hits ws E + ·) (permute (law v) E).symm).trans (eq ws)

include change law in
/-- A missing pattern on l gives a density gain of at least 2^|l|/(2^|l|-1).
    Follow its bits in order. At the first disagreement the other bits
    can remain free. -/
private theorem increment (l : List V) (E : W → Prop) (r : V → Bool)
    (hole : ¬ ∃ w, E w ∧ ∀ v ∈ l, u w v = r v) :
    ∃ (s : List V) (f : W → W), s.length ≤ l.length ∧ Fixes u s f ∧
      2^l.length * hits ws E ≤ (2^l.length-1)*hits ws (E ∘ f) := by
  induction l generalizing E with
  | nil =>
    have no (w : W) : ¬E w := fun h => hole ⟨w,h,by simp⟩
    exact ⟨[],id,Nat.le_refl _,by simp [Fixes],by simp [hits,no]⟩
  | cons v l ih =>
    by_cases dup : v ∈ l
    · obtain ⟨s,f,len,pin,h⟩ := ih E (fun ⟨w,h,a⟩ =>
        hole ⟨w,h,fun i m => a i ((List.mem_cons.mp m).elim (fun e => e.symm ▸ dup) id)⟩)
      rw [List.length_cons,Nat.pow_succ]
      exact ⟨s,f,by omega,pin,grow (by omega) (Nat.pow_pos (by decide)) h⟩
    let a (w : W) := if u w v = r v then w else flip v w
    let b (w : W) := if u w v = r v then flip v w else w
    have va (w) : u (a w) v = r v := by
      unfold a
      split
      · assumption
      · rename_i h
        rw [change,ite_eq_left rfl]
        exact (by decide : ∀ x y : Bool, x ≠ y → (!x) = y) _ _ h
    have vb (w) : u (b w) v = !(r v) := by
      unfold b
      split
      · rename_i h; rw [change,ite_eq_left rfl,h]
      · exact (by decide : ∀ x y : Bool, x ≠ y → x = !y) _ _ (by assumption)
    have pa : Fixes u [v] a := by
      refine ⟨by simpa using fun w z => (va w).trans (va z).symm,?_⟩
      intro i ne w
      unfold a
      split <;> first | rfl | rw [change,ite_eq_right (by simpa using ne)]
    have pb : Fixes u [v] b := by
      refine ⟨by simpa using fun w z => (vb w).trans (vb z).symm,?_⟩
      intro i ne w
      unfold b
      split <;> first | rfl | rw [change,ite_eq_right (by simpa using ne)]
    obtain ⟨s,f,len,pin,h⟩ := ih (E ∘ a) (by
      rintro ⟨w,hw,m⟩
      apply hole
      refine ⟨a w,hw,?_⟩
      intro i hi
      rcases List.mem_cons.mp hi with rfl|live
      · exact va _
      · rw [pa.2 i (by simpa using fun eq : i = v => dup (eq ▸ live)),m i live])
    let A := hits ws (E ∘ (a ∘ f))
    let B := hits ws (E ∘ b)
    have main : 2^(v::l).length * hits ws E ≤ (2^(v::l).length-1)*max A B := by
      have pos : 0 < 2^l.length := Nat.pow_pos (by decide)
      rw [List.length_cons,Nat.pow_succ,Nat.mul_assoc,halve flip law E v (r v) (u := u),
        Nat.mul_add,show 2^l.length*2-1 = (2^l.length-1)+2^l.length by omega,Nat.add_mul]
      exact Nat.add_le_add (Nat.le_trans h (Nat.mul_le_mul_left _ (Nat.le_max_left A B)))
        (Nat.mul_le_mul_left _ (Nat.le_max_right A B))
    rcases Nat.le_total A B with le|le
    · rw [Nat.max_eq_right le] at main
      exact ⟨[v],b,by simp,pb,main⟩
    · rw [Nat.max_eq_left le] at main
      exact ⟨[v]++s,a ∘ f,by simpa using len,combine pa pin,main⟩

/-- Every prescription on at most k coordinates is realized in E. -/
def Rich (u : W → V → Bool) (k : Nat) (E : W → Prop) :=
  ∀ l : List V, l.length ≤ k → ∀ r : V → Bool, ∃ w, E w ∧ ∀ v ∈ l, u w v = r v

include change law in
private theorem restrict_bits (k d : Nat) (E : W → Prop)
    (large : (2^k-1)^d * ws.length < (2^k)^d * hits ws E) :
    ∃ (s : List V) (f : W → W), s.length+k ≤ k*d ∧ Fixes u s f ∧ Rich u k (E ∘ f) := by
  induction d generalizing E with
  | zero =>
    have upper : hits ws E ≤ ws.length := List.countP_le_length
    simp only [Nat.pow_zero,Nat.one_mul] at large
    omega
  | succ d ih =>
    rw [Nat.mul_succ]
    by_cases all : Rich u k E
    · exact ⟨[],id,by simp,by simp [Fixes],all⟩
    have missing : ∃ l : List V, l.length ≤ k ∧ ∃ r : V → Bool,
        ¬∃ w, E w ∧ ∀ v ∈ l, u w v = r v :=
      byContradiction fun no => all fun l len r => byContradiction fun hole => no ⟨l,len,r,hole⟩
    obtain ⟨l,len,r,hole⟩ := missing
    obtain ⟨s,f,sz,pin,h⟩ := increment flip law change l E r hole
    have up := grow (Nat.pow_le_pow_right (by decide : 0 < 2) len) (Nat.pow_pos (by decide)) h
    have more : (2^k-1)^d * ws.length < (2^k)^d * hits ws (E ∘ f) := by
      rw [Nat.pow_succ,Nat.pow_succ,Nat.mul_right_comm _ (2^k-1),
        Nat.mul_assoc ((2^k)^d)] at large
      have next := Nat.lt_of_lt_of_le large (Nat.mul_le_mul_left _ up)
      rw [Nat.mul_left_comm ((2^k)^d),Nat.mul_comm (2^k-1) ((2^k)^d * _)] at next
      exact Nat.lt_of_mul_lt_mul_right next
    obtain ⟨t,g,ct,pg,rich⟩ := ih _ more
    exact ⟨s++t,f ∘ g,by rw [List.length_append]; omega,combine pin pg,rich⟩

include change law in
/-- Fix at most k*d bits of a large event to realize every pattern on up
    to k of the others. Only the coordinate flips need to preserve the law. -/
theorem dense_slice {k d : Nat} {E : W → Prop}
    (large : (2^k-1)^(d+1) * ws.length < (2^k)^(d+1) * hits ws E) :
    ∃ (s : List V) (F : W → Prop), s.length ≤ k*d ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧
      Rich (fun w (v : {v // v ∉ s}) => u w v.val) k F := by
  obtain ⟨s,f,ct,pin,rich⟩ := restrict_bits flip law change k (d+1) E large
  refine ⟨s,fun w => E w ∧ ∃ z, f z = w,by rw [Nat.mul_succ] at ct; omega,
    fun w h => h.1,?_,?_⟩
  · rintro i mem _ _ ⟨_,z,rfl⟩ ⟨_,t,rfl⟩
    exact pin.1 i mem z t
  · intro l len r
    let a (v : V) := if h : v ∈ s then false else r ⟨v,h⟩
    obtain ⟨w,yes,values⟩ := rich (l.map Subtype.val) (by simpa using len) a
    refine ⟨f w,⟨yes,w,rfl⟩,?_⟩
    intro v hv
    change u (f w) v.val = r v
    rw [pin.2 _ v.property w,values _ (List.mem_map_of_mem hv)]
    simp [a,v.property]

end Verity.Transfer
