module

public import security.Definitions.Declared
public import security.Proofs.Transfer.Finite

/-! A large event contains a slice realizing all patterns on small sets
of the remaining coordinates. The event can depend on every input bit.
The slice witnesses structural tests. We never condition security on it. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Classical
variable {W V : Type} {ws : List W} {u : W → V → Bool}

/-- Full independence implies the required bound at any depth. -/
theorem PatternBound.of_flips {depth : Nat}
    (flip : V → W → W) (law : ∀ v, (ws.map (flip v)).Perm ws)
    (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i) :
    PatternBound ws u depth 1 := by
  intro l nd
  induction l with
  | nil =>
    intro _ F _
    simpa using (show hits ws F ≤ ws.length from List.countP_le_length)
  | cons v l ih =>
    intro len F fixed
    obtain ⟨free,uniq⟩ := List.nodup_cons.mp nd
    let G w := F w ∨ F (flip v w)
    have disj (w) (a : F w) (b : F (flip v w)) : False := by
      have := fixed v (by simp) w _ a b
      simp [change] at this
    have eq (zs : List W) : hits zs G = hits zs F + hits zs (fun w => F (flip v w)) := by
      induction zs with
      | nil => rfl
      | cons w zs prev =>
        simp only [hits,List.countP_cons,decide_eq_true_eq] at prev ⊢
        by_cases a : F w
        · have ne : ¬F (flip v w) := disj w a
          simp only [G,a,ne,or_false,ite_true,ite_false] at prev ⊢
          omega
        · simp only [G,a,false_or,ite_false] at prev ⊢
          omega
    have same (i) (mem : i ∈ l) (w) (hw : G w) : ∃ z, F z ∧ u w i = u z i := by
      rcases hw with h|h
      · exact ⟨w,h,rfl⟩
      have ne : i ≠ v := fun e => free (e ▸ mem)
      exact ⟨_,h,by simp [change,ne]⟩
    have small := ih uniq (by simp at len; omega) G (by
      intro i hi w z a b
      obtain ⟨_,h,r⟩ := same i hi w a
      obtain ⟨_,j,s⟩ := same i hi z b
      exact r.trans ((fixed i (by simp [hi]) _ _ h j).trans s.symm))
    rwa [eq,permute (law v),← Nat.two_mul,← Nat.mul_assoc,← Nat.pow_succ] at small

theorem Uniform.patterns {depth : Nat} {rs : List (V → Bool)} (coins : Uniform rs) :
    PatternBound rs id depth 1 := by
  let flip (v : V) (r : V → Bool) (i : V) := if i = v then !(r i) else r i
  apply PatternBound.of_flips flip _ (fun _ _ _ => rfl)
  exact fun v => coins.perm _ (fun r => funext fun i => by by_cases e : i = v <;> simp [flip,e])

/-- Passing the source through an injective change of each individual
    coordinate preserves every pattern bound. -/
theorem PatternBound.map {R : Type} {rs : List R} {v : R → V → Bool}
    {depth factor : Nat} (bound : PatternBound rs v depth factor)
    (f : R → W) (back : ∀ i a b, u (f a) i = u (f b) i → v a i = v b i) :
    PatternBound (rs.map f) u depth factor := by
  intro l nd len F same
  have h := bound l nd len (F ∘ f) fun i hi a b x y => back i a b (same _ hi _ _ x y)
  simpa only [hits,List.countP_map,List.length_map,Function.comp_def] using h

private theorem thin (l : List V) :
    ∃ s : List V, s.Nodup ∧ s.length ≤ l.length ∧ s ⊆ l ∧ l ⊆ s := by
  induction l with
  | nil => exact ⟨[],by simp⟩
  | cons i l ih =>
    obtain ⟨s,nd,len,a,b⟩ := ih
    by_cases mem : i ∈ s
    · exact ⟨s,nd,by simp; omega,fun _ h => List.mem_cons_of_mem _ (a h),
        List.cons_subset.mpr ⟨mem,b⟩⟩
    exact ⟨i::s,List.nodup_cons.mpr ⟨mem,nd⟩,by simpa using len,
      List.cons_subset_cons _ a,List.cons_subset_cons _ b⟩

/-- Select one most frequent assignment on l. If a prescribed assignment
    is absent, the support size is at most 2^|l|-1. -/
private theorem largest (ws : List W) (u : W → V → Bool) (l : List V)
    (r : V → Bool) (E : W → Prop) :
    ∃ F : W → Prop, (∀ w, F w → E w) ∧
      (∀ v ∈ l, ∀ w z, F w → F z → u w v = u z v) ∧
      hits ws E ≤ 2^l.length * hits ws F ∧
      ((¬ ∃ w, E w ∧ ∀ v ∈ l, u w v = r v) → hits ws E ≤ (2^l.length-1) * hits ws F) := by
  induction l generalizing E with
  | nil =>
    refine ⟨E,fun _ => id,by simp,by simp,?_⟩
    intro none
    have no (w) : ¬E w := fun h => none ⟨w,h,by simp⟩
    simp [hits,no]
  | cons i l ih =>
    obtain ⟨F,a,fa,ca,missing⟩ := ih (fun w => E w ∧ u w i = r i)
    obtain ⟨G,b,fb,cb,_⟩ := ih (fun w => E w ∧ u w i ≠ r i)
    have cover := hits.split ws (a := E) (b := fun w => E w ∧ u w i = r i)
      (c := fun w => E w ∧ u w i ≠ r i) fun w h =>
        if e : u w i = r i then .inl ⟨h,e⟩ else .inr ⟨h,e⟩
    have bound (H : W → Prop) (le : hits ws F ≤ hits ws H) (ge : hits ws G ≤ hits ws H)
        (sub : ∀ w, H w → E w) (fixed : ∀ j ∈ l, ∀ w z, H w → H z → u w j = u z j)
        (same : ∀ w z, H w → H z → u w i = u z i) :
        ∃ H : W → Prop, (∀ w, H w → E w) ∧
          (∀ v ∈ i::l, ∀ w z, H w → H z → u w v = u z v) ∧
          hits ws E ≤ 2^(i::l).length * hits ws H ∧
          ((¬ ∃ w, E w ∧ ∀ v ∈ i::l, u w v = r v) →
            hits ws E ≤ (2^(i::l).length-1) * hits ws H) := by
      have second := Nat.le_trans cb (Nat.mul_le_mul_left _ ge)
      refine ⟨H,sub,?_,?_,?_⟩
      · intro j mem
        rcases List.mem_cons.mp mem with rfl|hj
        · exact same
        exact fixed _ hj
      · rw [List.length_cons,Nat.pow_succ,Nat.mul_two, Nat.add_mul] <;>
          exact Nat.le_trans cover (Nat.add_le_add (Nat.le_trans ca (Nat.mul_le_mul_left _ le)) second)
      intro hole
      have first := missing (fun ⟨w,h,rw⟩ =>
        hole ⟨w,h.1,fun v hv => (List.mem_cons.mp hv).elim (fun e => e.symm ▸ h.2) (rw v)⟩)
      have pos : 0 < 2^l.length := Nat.pow_pos (by decide)
      rw [List.length_cons,Nat.pow_succ,show 2^l.length*2-1 = (2^l.length-1)+2^l.length
        by omega,Nat.add_mul]
      exact Nat.le_trans cover (Nat.add_le_add (Nat.le_trans first (Nat.mul_le_mul_left _ le)) second)
    rcases Nat.le_total (hits ws F) (hits ws G) with h|h
    · apply bound G h (Nat.le_refl _) (fun w x => (b w x).1) fb
      intro w z hw hz
      have s := (b w hw).2
      have t := (b z hz).2
      cases e : r i <;> simp [e] at s t <;> simp [s,t]
    exact bound F (Nat.le_refl _) h (fun w x => (a w x).1) fa
      (fun w z x y => (a w x).2.trans (a z y).2.symm)
private theorem grow {m n a b : Nat} (le : m ≤ n) (pos : 0 < m)
    (h : m*a ≤ (m-1)*b) : n*a ≤ (n-1)*b := by
  have ab := Nat.le_of_mul_le_mul_left (Nat.le_trans h
    (Nat.mul_le_mul_right b (Nat.sub_le m 1))) pos
  have e : n-1 = (m-1)+(n-m) := by omega
  conv => lhs; rw [show n = m+(n-m) by omega]
  rw [e,Nat.add_mul,Nat.add_mul]
  exact Nat.add_le_add h (Nat.mul_le_mul_left _ ab)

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


/-- If E is dense and a pattern is rare in E, conditioning on another
    pattern increases 2^|s| times the mass of E. The only use of a
    distributional assumption is to cap this quantity at the last step. -/
private theorem restrict_bits {k a b factor depth : Nat}
    (bound : PatternBound ws u depth factor)
    (d : Nat) (E : W → Prop) (s : List V) (nd : s.Nodup)
    (fixed : ∀ v ∈ s, ∀ w z, E w → E z → u w v = u z v)
    (room : s.length+k*d ≤ depth)
    (large : ((2^k-1)*b)^d * (factor*ws.length) < (2^k*(b-a))^d * (2^s.length*hits ws E)) :
    ∃ (t : List V) (F : W → Prop), t.length+k ≤ s.length+k*d ∧
      (∀ w, F w → E w) ∧ (∀ v ∈ t, ∀ w z, F w → F z → u w v = u z v) ∧
      0 < hits ws F ∧ ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ t) → ∀ r : V → Bool,
        a * hits ws F < b * hits ws (fun w => F w ∧ ∀ v ∈ l, u w v = r v) := by
  induction d generalizing s E with
  | zero =>
    simp only [Nat.pow_zero,Nat.one_mul] at large
    exact False.elim (Nat.not_le_of_gt large (bound s nd (by omega) E fixed))
  | succ d ih =>
    rw [Nat.mul_succ] at room ⊢
    by_cases all : ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ s) → ∀ r : V → Bool,
      a * hits ws E < b * hits ws (fun w => E w ∧ ∀ v ∈ l, u w v = r v)
    · have pos := Nat.pos_of_mul_pos_left (Nat.pos_of_mul_pos_left
        (Nat.lt_of_le_of_lt (Nat.zero_le _) large))
      exact ⟨s,E,by omega,fun _ => id,fixed,pos,all⟩
    obtain ⟨l,len,free,r,hole⟩ : ∃ l : List V, l.length ≤ k ∧ (∀ v ∈ l, v ∉ s) ∧ ∃ r : V → Bool,
        b * hits ws (fun w => E w ∧ ∀ v ∈ l, u w v = r v) ≤ a * hits ws E :=
      byContradiction fun no => all fun l len free r => Nat.lt_of_not_ge fun h => no ⟨l,len,free,r,h⟩
    let keep w := E w ∧ ¬∀ v ∈ l, u w v = r v
    have split := hits.split ws (a := E) (b := keep)
      (c := fun w => E w ∧ ∀ v ∈ l, u w v = r v)
      (fun w hw => if h : ∀ v ∈ l, u w v = r v then .inr ⟨hw,h⟩ else .inl ⟨hw,h⟩)
    have cost : (b-a)*hits ws E ≤ b*hits ws keep := by
      have e := Nat.mul_le_mul_left b split
      rw [Nat.mul_add] at e
      rw [Nat.sub_mul]
      omega
    obtain ⟨p,uniq,size,sub,cover⟩ := thin l
    obtain ⟨D,take,stable,_,missing⟩ := largest ws u p r keep
    have h := missing (fun ⟨_,hw,yes⟩ => hw.2 (fun i hi => yes i (cover hi)))
    have up := grow (Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_trans size len))
      (Nat.pow_pos (by decide))
      (show 2^p.length * hits ws keep ≤ (2^p.length-1)*(2^p.length*hits ws D) from by
        rw [Nat.mul_left_comm (2^p.length-1)]
        exact Nat.mul_le_mul_left _ h)
    let A := (2^k-1)*b
    let B := 2^k*(b-a)
    have gain : B * (2^s.length*hits ws E) ≤ A * (2^(s++p).length*hits ws D) := by
      rw [List.length_append,Nat.pow_add,Nat.mul_assoc (2^s.length),Nat.mul_left_comm B,
        Nat.mul_left_comm A (2^s.length)]
      apply Nat.mul_le_mul_left
      unfold A B
      rw [Nat.mul_assoc]
      refine Nat.le_trans (Nat.mul_le_mul_left _ cost) ?_
      rw [Nat.mul_left_comm, Nat.mul_comm (2^k-1) b, Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ up
    have more : A^d * (factor*ws.length) < B^d * (2^(s++p).length*hits ws D) := by
      change A^(d+1) * _ < B^(d+1) * _ at large
      rw [Nat.pow_succ,Nat.pow_succ,Nat.mul_right_comm _ A,Nat.mul_assoc (B^d)] at large
      have next := Nat.lt_of_lt_of_le large (Nat.mul_le_mul_left _ gain)
      rw [Nat.mul_left_comm (B^d),Nat.mul_comm A (B^d * _)] at next
      exact Nat.lt_of_mul_lt_mul_right next
    have distinct : (s++p).Nodup := List.nodup_append.mpr
      ⟨nd,uniq,fun _ i _ j eq => free _ (sub j) (eq ▸ i)⟩
    obtain ⟨t,F,num,part,rest⟩ := ih D (s++p) distinct (by
      intro v hv w z x y
      rcases List.mem_append.mp hv with h|h
      · exact fixed v h _ _ (take w x).1 (take z y).1
      exact stable v h w z x y) (by rw [List.length_append]; omega) more
    rw [List.length_append] at num
    exact ⟨t,F,by omega,fun w h => (take _ (part w h)).1,rest⟩

/-- After fixing at most k*d coordinates, each pattern on k others
    has conditional probability greater than a/b on the resulting
    slice. The original distribution only matters up to k*(d+1) bits. -/
theorem frequent_slice {k d a b factor : Nat} {E : W → Prop}
    (bound : PatternBound ws u (k*(d+1)) factor)
    (large : ((2^k-1)*b)^(d+1) * (factor*ws.length) < (2^k*(b-a))^(d+1) * hits ws E) :
    ∃ (s : List V) (F : W → Prop), s.length ≤ k*d ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧ 0 < hits ws F ∧
      ∀ l : List V, l.length ≤ k → (∀ v ∈ l, v ∉ s) → ∀ r : V → Bool,
        a * hits ws F < b * hits ws (fun w => F w ∧ ∀ v ∈ l, u w v = r v) := by
  obtain ⟨s,F,len,rest⟩ := restrict_bits (k := k) (a := a) (b := b) bound (d+1)
    E [] (by simp) (by simp) (by simp) (by simpa using large)
  simp only [List.length_nil,Nat.zero_add,Nat.mul_succ] at len
  exact ⟨s,F,by omega,rest⟩

private theorem witness {E : W → Prop} (h : 0 < hits ws E) : ∃ w, E w := by
  obtain ⟨w,_,yes⟩ := List.countP_pos_iff.mp h
  exact ⟨w,of_decide_eq_true yes⟩

/-- Fix at most k*d bits of a large event to realize every pattern on up
    to k of the others. -/
theorem rich_slice {k d : Nat} {E : W → Prop}
    (bound : PatternBound ws u (k*(d+1)) 1)
    (large : (2^k-1)^(d+1) * ws.length < (2^k)^(d+1) * hits ws E) :
    ∃ (s : List V) (F : W → Prop), s.length ≤ k*d ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧
      Rich (fun w (v : {v // v ∉ s}) => u w v.val) k F := by
  obtain ⟨s,F,len,sub,fixed,_,rich⟩ := frequent_slice (k := k) (d := d) (a := 0) (b := 1)
    bound (E := E) (by simpa using large)
  refine ⟨s,F,len,sub,fixed,?_⟩
  intro l size r
  let a (v : V) := if h : v ∈ s then false else r ⟨v,h⟩
  have free (v) (hv : v ∈ l.map Subtype.val) : v ∉ s := by
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hv
    exact i.property
  have count := rich (l.map Subtype.val) (by simpa using size) free a
  rw [Nat.zero_mul,Nat.one_mul] at count
  obtain ⟨w,yes,values⟩ := witness count
  refine ⟨w,yes,?_⟩
  intro v hv
  simpa [a,v.property] using values v.val (List.mem_map_of_mem hv)

/-- Fix at most k*d bits of a large event to realize every pattern on up
    to k of the others. Only the coordinate flips need to preserve the law. -/
theorem dense_slice {k d : Nat} {E : W → Prop}
    (flip : V → W → W) (law : ∀ v, (ws.map (flip v)).Perm ws)
    (change : ∀ v w i, u (flip v w) i = if i = v then !(u w i) else u w i)
    (large : (2^k-1)^(d+1) * ws.length < (2^k)^(d+1) * hits ws E) :
    ∃ (s : List V) (F : W → Prop), s.length ≤ k*d ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧
      Rich (fun w (v : {v // v ∉ s}) => u w v.val) k F := by
  exact rich_slice (PatternBound.of_flips flip law change) large

theorem rich_at {k d num den : Nat} {E : W → Prop}
    (bound : PatternBound ws u (k*(d+1)) 1)
    (tail : den * (2^k-1)^(d+1) ≤ num * (2^k)^(d+1))
    (large : num * ws.length < den * hits ws E) :
    ∃ (s : List V) (F : W → Prop), s.length ≤ k*d ∧ (∀ w, F w → E w) ∧
      (∀ v ∈ s, ∀ w z, F w → F z → u w v = u z v) ∧
      Rich (fun w (v : {v // v ∉ s}) => u w v.val) k F := by
  apply rich_slice bound
  apply Nat.lt_of_mul_lt_mul_left (a := den)
  rw [← Nat.mul_assoc]
  apply Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ tail)
  rw [Nat.mul_assoc,Nat.mul_left_comm num,Nat.mul_left_comm den]
  exact Nat.mul_lt_mul_of_pos_left large (Nat.pow_pos (Nat.pow_pos (by decide)))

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

namespace Parents
variable {J : Type} {maxDegree : Nat}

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

end Parents
end Verity.Transfer
