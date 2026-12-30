module

public import security.Proofs.Transfer.Density

/-! Local tests may depend on many coins. Their cost in the density
    argument depends only on how many of those coins need to be changed
    to realize the test, and how many groups can be affected. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer
open Verity Classical
variable {V G : Type} {ws : List (V → Bool)} {group : V → G}
  {D E P : (V → Bool) → Prop} {s : List G} {k r d m : Nat}

/-- Partition the coins into groups. A cell reads at most u groups.
    Each group affects at most maxDegree cells. A cell may read an arbitrary
    number of bits from each group. -/
def Locality {J R : Type} (T : (V → Bool) → J × R → Bool) (u maxDegree : Nat) :=
  0 < u ∧ ∃ (G : Type) (group : V → G) (scope : J → List G) (incident : G → List J),
    (∀ i, (scope i).length ≤ u) ∧ (∀ v, (incident v).length ≤ maxDegree) ∧
    (∀ i v, v ∈ scope i → i ∈ incident v) ∧
    ∀ i a z w, (∀ v, group v ∈ scope i → z v = w v) → T z (i,a) = T w (i,a)

/-- Some fixed set of at most k coins can make the test true
    starting from any assignment of the other coins. -/
def Forceable (k : Nat) (P : (V → Bool) → Prop) :=
  ∃ l : List V, l.length ≤ k ∧
    ∀ x : V → Bool, ∃ y : V → Bool, (∀ v, v ∉ l → x v = y v) ∧ P y

/-- A test also has a scope, the groups of coins on which it depends.
    The scope can contain many more than k positions. -/
def LocalTest (group : V → G) (s : List G) (k : Nat) (P : (V → Bool) → Prop) :=
  (∀ x y, (∀ v, group v ∈ s → x v = y v) → P x → P y) ∧
  Forceable k P

namespace LocalTest

private noncomputable def flip (v : V) (x : V → Bool) (a : V) := if a = v then !(x a) else x a

private theorem twice (v : V) (x : V → Bool) : flip v (flip v x) = x := by
  funext a
  by_cases e : a = v <;> simp [flip,e]

private theorem reach (u : Uniform ws) (l : List V)
    (free : ∀ v ∈ l, ∀ x, D x → D (flip v x))
    (force : ∀ x : V → Bool, ∃ y : V → Bool, (∀ v, v ∉ l → x v = y v) ∧ P y) :
    hits ws D ≤ 2^l.length * hits ws (fun x => D x ∧ P x) := by
  induction l generalizing P with
  | nil =>
    simp only [List.length_nil,Nat.pow_zero,Nat.one_mul]
    apply hits.mono
    intro x hx
    obtain ⟨y,h,e⟩ := force x
    exact ⟨hx,(funext (fun v => h v (by simp)) : x = y).symm ▸ e⟩
  | cons v l ih =>
    let R x := P x ∨ P (flip v x)
    have access (x : V → Bool) : ∃ y : V → Bool, (∀ i, i ∉ l → x i = y i) ∧ R y := by
      obtain ⟨y,h,e⟩ := force x
      by_cases eq : x v = y v
      · refine ⟨y,?_,.inl e⟩
        intro i hi
        by_cases same : i = v
        · exact same ▸ eq
        exact h i (by simp [hi,same])
      refine ⟨flip v y,?_,.inr (by rw [twice]; exact e)⟩
      intro i hi
      by_cases same : i = v
      · subst i
        simpa [flip] using Bool.eq_not_of_ne eq
      simpa [flip,same] using h i (by simp [hi,same])
    have a := ih (P := R) (fun i hi => free i (List.mem_cons_of_mem v hi)) access
    let good x := D x ∧ P x
    have b := hits.split ws (a := fun x => D x ∧ R x) (b := good)
      (c := fun x => good (flip v x)) (fun x h =>
        h.2.imp (fun p => ⟨h.1,p⟩) (fun p => ⟨free v (by simp) x h.1,p⟩))
    rw [permute (u.perm _ (twice v)),← Nat.two_mul] at b
    rw [List.length_cons,Nat.pow_succ,Nat.mul_assoc]
    exact Nat.le_trans a (Nat.mul_le_mul_left _ b)

theorem mass (test : LocalTest group s k P) (u : Uniform ws)
    (free : ∀ x y, (∀ v, group v ∉ s → x v = y v) → D x → D y) :
    hits ws D ≤ 2^k * hits ws (fun w => D w ∧ P w) := by
  obtain ⟨keys,len,witness⟩ := test.2
  let l := keys.filter (fun v => decide (group v ∈ s))
  have size : l.length ≤ k := Nat.le_trans (List.length_filter_le _ _) len
  have live (i) (h : i ∈ l) : group i ∈ s := of_decide_eq_true (List.mem_filter.mp h).2
  have force (x : V → Bool) : ∃ y, (∀ v, v ∉ l → x v = y v) ∧ P y := by
    obtain ⟨y,h,e⟩ := witness x
    refine ⟨fun v => if group v ∈ s then y v else x v,?_,test.1 y _ ?_ e⟩
    · intro v hv
      by_cases a : group v ∈ s
      · simp only [a,ite_true]
        exact h v (fun u => hv (List.mem_filter.mpr ⟨u,decide_eq_true a⟩))
      simp [a]
    intro v hv
    simp [hv]
  apply Nat.le_trans (reach u l _ force) (Nat.mul_le_mul_right _
    (Nat.pow_le_pow_right (by decide) size))
  intro i hi x
  apply free
  intro v hv
  have ne : v ≠ i := fun e => hv (e.symm ▸ live _ hi)
  simp [flip,ne]


private theorem split_count {A : Type} (xs : List A) (U P : A → Prop) :
    hits xs U = hits xs (fun w => U w ∧ P w) + hits xs (fun w => U w ∧ ¬P w) := by
  induction xs with
  | nil => rfl
  | cons w l ih =>
    simp only [hits,List.countP_cons,decide_eq_true_eq] at ih ⊢
    by_cases a : U w <;> by_cases b : P w <;> simp [a,b] at ih ⊢ <;> omega

/-- Select a single assignment without reducing the conditional density. -/
private theorem freeze {a b : Nat} (l : List V) (high : a * hits ws D < b * hits ws E) :
    ∃ z : V → Bool,
      a * hits ws (fun w => D w ∧ ∀ v ∈ l, w v = z v) <
      b * hits ws (fun w => E w ∧ ∀ v ∈ l, w v = z v) := by
  induction l generalizing D E with
  | nil => exact ⟨fun _ => false,by simpa using high⟩
  | cons i l ih =>
    have next : ∃ x, a * hits ws (fun w => D w ∧ w i = x) <
        b * hits ws (fun w => E w ∧ w i = x) := by
      rw [split_count ws D (fun w => w i = true),split_count ws E (fun w => w i = true),
        Nat.mul_add,Nat.mul_add] at high
      by_cases yes : a * hits ws (fun w => D w ∧ w i = true) <
          b * hits ws (fun w => E w ∧ w i = true)
      · exact ⟨true,yes⟩
      refine ⟨false,?_⟩
      simp only [Bool.not_eq_true] at high
      omega
    obtain ⟨x,h⟩ := next
    obtain ⟨z,hz⟩ := ih h
    by_cases prior : i ∈ l
    · have ne : z i = x := by
        apply byContradiction
        intro diff
        have no (w : V → Bool) : ¬((E w ∧ w i = x) ∧ ∀ v ∈ l, w v = z v) :=
          fun h => diff ((h.2 i prior).symm.trans h.1.2)
        simp [hits,no] at hz
      exact ⟨z,by simpa [ne,and_assoc] using hz⟩
    let y (v) := if v = i then x else z v
    have same (w : V → Bool) : (∀ v ∈ i::l, w v = y v) ↔ w i = x ∧ (∀ v ∈ l, w v = z v) := by
      simp only [List.forall_mem_cons]
      have h (v) (m : v ∈ l) : y v = z v := ite_eq_right (fun eq : v = i => prior (eq ▸ m))
      rw [show y i = x by simp [y]]
      exact and_congr_right fun _ => forall_congr' fun v => forall_congr' fun m => by rw [h v m]
    refine ⟨y,?_⟩
    simpa only [same,and_assoc] using hz

private theorem increase {A : Type} {ws : List A} {E D P : A → Prop} {n : Nat}
    (high : ((n-1)*r)^(d+1) * hits ws D < (n*(r-1))^(d+1) * hits ws E)
    (low : r * hits ws (fun w => E w ∧ P w) ≤ hits ws E)
    (mass : hits ws D ≤ n * hits ws (fun w => D w ∧ P w)) :
    ((n-1)*r)^d * hits ws (fun w => D w ∧ ¬P w) <
      (n*(r-1))^d * hits ws (fun w => E w ∧ ¬P w) := by
  have a : n * hits ws (fun w => D w ∧ ¬P w) ≤ (n-1) * hits ws D := by
    have eq := congrArg (n * ·) (split_count ws D P)
    rw [Nat.mul_add] at eq
    rw [Nat.sub_mul,Nat.one_mul]
    omega
  have b : (r-1)*hits ws E ≤ r * hits ws (fun w => E w ∧ ¬P w) := by
    have eq := congrArg (r * ·) (split_count ws E P)
    rw [Nat.mul_add] at eq
    rw [Nat.sub_mul,Nat.one_mul]
    omega
  apply Nat.lt_of_mul_lt_mul_left (a := n*r)
  apply Nat.lt_of_le_of_lt _ (Nat.lt_of_lt_of_le high _)
  · rw [Nat.pow_succ]
    exact Nat.le_trans (Nat.le_of_eq (by ac_rfl : _ = ((n-1)*r)^d*r*(n * _)))
      (Nat.le_trans (Nat.mul_le_mul_left _ a) (Nat.le_of_eq (by ac_rfl)))
  · rw [Nat.pow_succ]
    exact Nat.le_trans (Nat.le_of_eq (by ac_rfl : _ = (n*(r-1))^d*n*((r-1) * _)))
      (Nat.le_trans (Nat.mul_le_mul_left _ b) (Nat.le_of_eq (by ac_rfl)))


private theorem restrict (all : List V) (full : ∀ i, i ∈ all)
    (u : Uniform ws) (group : V → G) (m : Nat)
    (d : Nat) (s : List G) (D E : (V → Bool) → Prop)
    (part : ∀ w, E w → D w)
    (fixed : ∀ v, group v ∈ s → ∀ w z, D w → D z → w v = z v)
    (free : ∀ x y, (∀ v, group v ∈ s → x v = y v) → D x → D y)
    (high : ((2^k-1)*r)^d * hits ws D < (2^k*(r-1))^d * hits ws E) :
    ∃ (t : List G) (F : (V → Bool) → Prop), t.length+m ≤ s.length+m*d ∧
      (∀ w, F w → E w) ∧ (∀ v, group v ∈ t → ∀ w z, F w → F z → w v = z v) ∧
      0 < hits ws F ∧ ∀ (l : List G), l.length ≤ m → (∀ i ∈ l, i ∉ t) →
      ∀ test, LocalTest group l k test →
      hits ws F < r * hits ws (fun w => F w ∧ test w) := by
  induction d generalizing s D E with
  | zero =>
    simp only [Nat.pow_zero,Nat.one_mul] at high
    exact False.elim (Nat.not_le_of_gt high (hits.mono _ part))
  | succ d ih =>
    by_cases good : ∀ (l : List G), l.length ≤ m → (∀ i ∈ l, i ∉ s) →
        ∀ test, LocalTest group l k test →
        hits ws E < r * hits ws (fun w => E w ∧ test w)
    · refine ⟨s,E,by rw [Nat.mul_succ]; omega,fun _ => id,?_,?_,good⟩
      · exact fun v mem w z h f => fixed v mem w z (part w h) (part z f)
      exact Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) high)
    obtain ⟨l,size,disjoint,test,h,low⟩ :
        ∃ (l : List G), l.length ≤ m ∧ (∀ i ∈ l, i ∉ s) ∧ ∃ P, LocalTest group l k P ∧
          r * hits ws (fun w => E w ∧ P w) ≤ hits ws E :=
      byContradiction fun no => good fun l n fresh P h =>
        Nat.lt_of_not_ge fun le => no ⟨l,n,fresh,P,h,le⟩
    have grow := increase high low (h.mass u (D := D) (by
      intro x y outside
      exact free x y (fun v hv => outside v (fun e => disjoint _ e hv))))
    let vs := all.filter (fun v => decide (group v ∈ l))
    have mem (v) : v ∈ vs ↔ group v ∈ l := by simp [vs,full]
    obtain ⟨z,more⟩ := freeze vs grow
    let keep (w : V → Bool) := ∀ v ∈ vs, w v = z v
    let next := fun (A : (V → Bool) → Prop) w => (A w ∧ ¬test w) ∧ keep w
    have stable (x y : V → Bool) (same : ∀ v, group v ∈ s++l → x v = y v)
        (hx : next D x) : next D y := by
      refine ⟨⟨free x y (fun v hv => same v (List.mem_append_left _ hv)) hx.1.1,?_⟩,?_⟩
      · exact fun yes => hx.1.2 (h.1 y x (fun v hv => (same v (List.mem_append_right _ hv)).symm) yes)
      intro v hv
      rw [← same v (List.mem_append_right _ ((mem v).mp hv)),hx.2 v hv]
    have solid (v) (hv : group v ∈ s++l) (x y : V → Bool)
        (hx : next D x) (hy : next D y) : x v = y v := by
      rcases List.mem_append.mp hv with hs|hl
      · exact fixed _ hs _ _ hx.1.1 hy.1.1
      exact (hx.2 v ((mem v).mpr hl)).trans (hy.2 v ((mem v).mpr hl)).symm
    obtain ⟨t,F,le,sub,rest⟩ := ih (s++l) (next D) (next E)
      (fun w a => ⟨⟨part w a.1.1,a.1.2⟩,a.2⟩) solid stable more
    rw [List.length_append] at le
    exact ⟨t,F,by rw [Nat.mul_succ]; omega,fun w hw => (sub w hw).1.1,rest⟩

/-- After discarding at most m*d groups, every test on at most m
    remaining groups that can be forced with k changes has conditional
    probability greater than 1/r on one common slice. -/
theorem frequent (all : List V) (full : ∀ i, i ∈ all)
    (u : Uniform ws) (group : V → G) (m : Nat)
    (high : ((2^k-1)*r)^(d+1) * ws.length < (2^k*(r-1))^(d+1) * hits ws E) :
    ∃ (s : List G) (F : (V → Bool) → Prop), s.length ≤ m*d ∧
      (∀ w, F w → E w) ∧ (∀ v, group v ∈ s → ∀ w z, F w → F z → w v = z v) ∧
      0 < hits ws F ∧ ∀ (l : List G), l.length ≤ m → (∀ i ∈ l, i ∉ s) →
      ∀ P, LocalTest group l k P →
      hits ws F < r * hits ws (fun w => F w ∧ P w) := by
  obtain ⟨s,F,len,rest⟩ := restrict (k := k) (r := r) all full u group m (d+1) []
    (fun _ => True) E (by simp) (by simp) (by simp) (by simpa [hits] using high)
  rw [List.length_nil,Nat.zero_add,Nat.mul_succ] at len
  exact ⟨s,F,by omega,rest⟩

end LocalTest
end Verity.Transfer
