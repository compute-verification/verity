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

/-- Prescribe values on surviving bits using their original indices. -/
theorem Rich.realize {s : List V} {E : W → Prop} {k : Nat}
    (h : Rich (fun w (v : {v // v ∉ s}) => u w v.val) k E)
    (l : List V) (live : ∀ v ∈ l, v ∉ s) (length : l.length ≤ k)
    (r : V → Bool) : ∃ w, E w ∧ ∀ v ∈ l, u w v = r v := by
  let cast (v : {v // v ∈ l}) : {v // v ∉ s} := ⟨v.val,live _ v.property⟩
  obtain ⟨w,ok,yes⟩ := h (l.attach.map cast) (by simpa using length) (r ∘ Subtype.val)
  exact ⟨w,ok,fun v mem => yes (cast ⟨v,mem⟩)
    (List.mem_map_of_mem (List.mem_attach l ⟨v,mem⟩))⟩

/-- Keep one input coordinate at its original value. It can be one of
    the fixed bits or one of the remaining free bits. -/
theorem Rich.preserve {s : List V} {E : W → Prop} {k : Nat}
    (h : Rich (fun w (v : {v // v ∉ s}) => u w v.val) k E)
    (fixed : ∀ v ∈ s, ∀ w z, E w → E z → u w v = u z v)
    (l : List V) (live : ∀ v ∈ l, v ∉ s) (length : l.length < k)
    (v : V) (other : v ∉ l) (w : W) (ok : E w) (r : V → Bool) :
    ∃ z, E z ∧ u z v = u w v ∧ ∀ i ∈ l, u z i = r i := by
  by_cases e : v ∈ s
  · obtain ⟨z,hz,val⟩ := h.realize (u := u) l live (by omega) r
    exact ⟨z,hz,fixed v e z w hz ok,val⟩
  have remain : ∀ i ∈ v::l, i ∉ s := by
    intro i hi
    rcases List.mem_cons.mp hi with rfl | hin
    · exact e
    · exact live _ hin
  obtain ⟨z,hz,val⟩ := h.realize (u := u) (v::l) remain (by rw [List.length_cons]; omega)
    (fun i => if i = v then u w i else r i)
  refine ⟨z,hz,by simpa using val v (by simp),?_⟩
  intro i hi
  have ne : i ≠ v := fun eq => other (eq ▸ hi)
  simpa [ne] using val i (List.mem_cons_of_mem _ hi)

private def Frequent (ws : List W) (u : W → V → Bool) (E : W → Prop) (k a b : Nat) :=
  ∀ l : List V, l.length ≤ k → ∀ r : V → Bool, a * hits ws E <
    b * hits ws (fun w => E w ∧ ∀ v ∈ l, u w v = r v)

include change law in
/-- A rare pattern also gives a density gain. First omit the draws
    realizing it. Apply the missing pattern argument to what remains. -/
private theorem restrict_bits (k d a b : Nat) (E : W → Prop)
    (large : ((2^k-1)*b)^d * ws.length < (2^k*(b-a))^d * hits ws E) :
    ∃ (s : List V) (f : W → W), s.length+k ≤ k*d ∧ Fixes u s f ∧
      0 < hits ws (E ∘ f) ∧ Frequent ws u (E ∘ f) k a b := by
  induction d generalizing E with
  | zero =>
    have upper : hits ws E ≤ ws.length := List.countP_le_length
    simp only [Nat.pow_zero,Nat.one_mul] at large
    omega
  | succ d ih =>
    rw [Nat.mul_succ]
    by_cases all : Frequent ws u E k a b
    · have pos := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) large)
      exact ⟨[],id,by simp,by simp [Fixes],pos,all⟩
    obtain ⟨l,len,r,hole⟩ : ∃ l : List V, l.length ≤ k ∧ ∃ r : V → Bool,
        b * hits ws (fun w => E w ∧ ∀ v ∈ l, u w v = r v) ≤ a * hits ws E :=
      byContradiction fun no => all fun l len r => Nat.lt_of_not_ge fun h => no ⟨l,len,r,h⟩
    let keep w := E w ∧ ¬∀ v ∈ l, u w v = r v
    have split := hits.split ws (a := E) (b := keep)
      (c := fun w => E w ∧ ∀ v ∈ l, u w v = r v)
      (fun w hw => if h : ∀ v ∈ l, u w v = r v then .inr ⟨hw,h⟩ else .inl ⟨hw,h⟩)
    have cost : (b-a)*hits ws E ≤ b*hits ws keep := by
      have e := Nat.mul_le_mul_left b split
      rw [Nat.mul_add] at e
      rw [Nat.sub_mul]
      omega
    obtain ⟨s,f,sz,pin,h⟩ := increment flip law change l keep r
      (fun ⟨_,hw,yes⟩ => hw.2 yes)
    have up := grow (Nat.pow_le_pow_right (by decide : 0 < 2) len) (Nat.pow_pos (by decide)) h
    have eq : 2^k*(b-a)*hits ws E ≤ (2^k-1)*b*hits ws (E ∘ f) := by
      rw [Nat.mul_assoc]
      refine Nat.le_trans (Nat.mul_le_mul_left _ cost) ?_
      rw [Nat.mul_left_comm, Nat.mul_comm (2^k-1) b, Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ (Nat.le_trans up (Nat.mul_le_mul_left _
        (hits.mono ws (fun _ h => h.1))))
    let A := (2^k-1)*b
    let B := 2^k*(b-a)
    have more : A^d * ws.length < B^d * hits ws (E ∘ f) := by
      change A^(d+1) * ws.length < B^(d+1) * hits ws E at large
      rw [Nat.pow_succ,Nat.pow_succ,Nat.mul_right_comm _ A,Nat.mul_assoc (B^d)] at large
      have next := Nat.lt_of_lt_of_le large (Nat.mul_le_mul_left _ eq)
      change A^d * ws.length * A < B^d * (A * hits ws (E ∘ f)) at next
      rw [Nat.mul_left_comm (B^d),Nat.mul_comm A (B^d * _)] at next
      exact Nat.lt_of_mul_lt_mul_right next
    obtain ⟨t,g,ct,pg,rich⟩ := ih _ more
    exact ⟨s++t,f ∘ g,by rw [List.length_append]; omega,combine pin pg,rich⟩

private theorem mapped_hits (ws : List W) (f : W → W) (P Q : W → Prop)
    (eq : ∀ w, P (f w) ↔ Q w) : hits (ws.map f) P = hits ws Q := by
  unfold hits
  rw [List.countP_map]
  exact List.countP_congr fun w _ => by simp [eq]

include change law in
/-- After fixing at most k*d coordinates, each pattern on k others
    has conditional probability greater than a/b on the resulting
    slice. The slice is used only to test the circuit's wiring. -/
theorem frequent_slice {k d a b : Nat} {E : W → Prop}
    (large : ((2^k-1)*b)^(d+1) * ws.length < (2^k*(b-a))^(d+1) * hits ws E) :
    ∃ (s : List V) (zs : List W) (F : W → Prop), s.length ≤ k*d ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧ 0 < hits zs F ∧
      ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ s) → ∀ r : V → Bool,
        a * hits zs F < b * hits zs (fun w => F w ∧ ∀ v ∈ l, u w v = r v) := by
  obtain ⟨s,f,ct,pin,pos,rich⟩ := restrict_bits flip law change k (d+1) a b E large
  let F := fun w => E w ∧ ∃ z, f z = w
  have same (w) : F (f w) ↔ E (f w) := ⟨And.left,fun h => ⟨h,w,rfl⟩⟩
  have eq := mapped_hits ws f F (E ∘ f) same
  refine ⟨s,ws.map f,F,by rw [Nat.mul_succ] at ct; omega,
    fun w h => h.1,?_,by rwa [eq],?_⟩
  · rintro i mem _ _ ⟨_,z,rfl⟩ ⟨_,t,rfl⟩
    exact pin.1 i mem z t
  intro l len live r
  rw [eq,mapped_hits _ _ _ (fun w => E (f w) ∧ ∀ v ∈ l, u w v = r v)]
  · exact rich l len r
  · intro w
    rw [same]
    refine and_congr_right fun _ => ?_
    exact ⟨fun h v m => (pin.2 v (live v m) w).symm.trans (h v m),
      fun h v m => (pin.2 v (live v m) w).trans (h v m)⟩

private theorem witness {E : W → Prop} (h : 0 < hits ws E) : ∃ w, E w := by
  obtain ⟨w,_,yes⟩ := List.countP_pos_iff.mp h
  exact ⟨w,of_decide_eq_true yes⟩

include change law in
/-- Fix at most k*d bits of a large event to realize every pattern on up
    to k of the others. Only the coordinate flips need to preserve the law. -/
theorem dense_slice {k d : Nat} {E : W → Prop}
    (large : (2^k-1)^(d+1) * ws.length < (2^k)^(d+1) * hits ws E) :
    ∃ (s : List V) (F : W → Prop), s.length ≤ k*d ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧
      Rich (fun w (v : {v // v ∉ s}) => u w v.val) k F := by
  obtain ⟨s,f,ct,pin,_,rich⟩ := restrict_bits flip law change k (d+1) 0 1 E (by simpa using large)
  refine ⟨s,fun w => E w ∧ ∃ z, f z = w,by rw [Nat.mul_succ] at ct; omega,
    fun w h => h.1,?_,?_⟩
  · rintro i mem _ _ ⟨_,z,rfl⟩ ⟨_,t,rfl⟩
    exact pin.1 i mem z t
  · intro l len r
    let a (v : V) := if h : v ∈ s then false else r ⟨v,h⟩
    have count := rich (l.map Subtype.val) (by simpa using len) a
    rw [Nat.zero_mul,Nat.one_mul] at count
    obtain ⟨w,yes,values⟩ := witness count
    refine ⟨f w,⟨yes,w,rfl⟩,?_⟩
    intro v hv
    change u (f w) v.val = r v
    rw [pin.2 _ v.property w,values _ (List.mem_map_of_mem hv)]
    simp [a,v.property]

/-- A large matching event has density above the threshold at some
    single task input. This input only serves to test the fixed wiring. -/
theorem large_fiber {A R : Type} {xs : List A} {rs : List R} {E : A × R → Prop}
    {a b num den : Nat} (bp : 0 < b) (tail : den*a ≤ num*b)
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E) :
    ∃ x, a * (rs.map (Prod.mk x)).length <
      b * hits (rs.map (Prod.mk x)) (fun w => E w ∧ w.1 = x) := by
  have high : ∃ x, den * hits rs (fun r => E (x,r)) > num * rs.length := by
    apply byContradiction
    intro no
    have bnd := bound_rows xs rs E (fun _ => True) den (num*rs.length)
      (fun x _ => by rw [ite_true]; exact Nat.le_of_not_gt (fun h => no ⟨x,h⟩))
    apply Nat.not_le_of_gt large
    simpa [hits,Nat.mul_left_comm] using bnd
  obtain ⟨x,h⟩ := high
  refine ⟨x,?_⟩
  have eq : hits (rs.map (Prod.mk x)) (fun w => E w ∧ w.1 = x) = hits rs (fun r => E (x,r)) := by
    simp [hits,List.countP_map,Function.comp_def]
  rw [eq,List.length_map]
  have h' := Nat.mul_lt_mul_of_pos_left h bp
  rw [← Nat.mul_assoc,Nat.mul_comm _ num,Nat.mul_left_comm _ den] at h'
  have less := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right rs.length tail) h'
  rw [Nat.mul_assoc] at less
  exact Nat.lt_of_mul_lt_mul_left less

end Verity.Transfer
