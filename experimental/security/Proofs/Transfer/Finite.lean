module

public import security.Proofs.Finite

/-! Finite counting for an arbitrary joint success event.
Draws include all randomness. No independence of success events
or decomposition of the prover into separate tile solvers is assumed. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Classical
variable {X Y R I J P : Type}

@[simp] theorem pairs_length (xs : List X) (ys : List Y) :
    (pairs xs ys).length = xs.length * ys.length := by
  simp [pairs,List.length_flatMap,List.map_const',List.sum_replicate_nat]

@[simp] theorem pairs_mem {xs : List X} {ys : List Y} {x : X} {y : Y} :
    (x,y) ∈ pairs xs ys ↔ x ∈ xs ∧ y ∈ ys := by simp [pairs]

theorem pairs_unique {xs : List X} {ys : List Y} (hx : xs.Nodup) (hy : ys.Nodup) :
    (pairs xs ys).Nodup := by
  apply List.pairwise_flatMap.mpr
  refine ⟨fun a _ => hy.map _ (fun _ _ h e => h (congrArg Prod.snd e)),hx.imp ?_⟩
  intro a b ne x hx' y hy' e
  obtain ⟨_,_,rfl⟩ := List.mem_map.mp hx'
  obtain ⟨_,_,rfl⟩ := List.mem_map.mp hy'
  exact ne (congrArg Prod.fst e)

structure Uniform (xs : List X) : Prop where
  unique : xs.Nodup
  full : ∀ x, x ∈ xs

theorem Uniform.perm {xs : List X} (h : Uniform xs)
    (f : X → X) (back : ∀ x, f (f x) = x) : (xs.map f).Perm xs := by
  have inj : Function.Injective f := fun x y e =>
    (back x).symm.trans ((congrArg f e).trans (back y))
  have nd : (xs.map f).Nodup := h.unique.map f (fun _ _ ne eq => ne (inj eq))
  apply List.perm_iff_count.mpr
  intro x
  have mem : x ∈ xs.map f := List.mem_map.mpr ⟨f x,h.full _,back _⟩
  rw [nd.count,h.unique.count,ite_eq_left mem,ite_eq_left (h.full x)]

theorem permute {xs : List X} {f : X → X}
    (h : (xs.map f).Perm xs) (E : X → Prop) :
    hits xs (fun x => E (f x)) = hits xs E := by
  unfold hits
  rw [← h.countP_eq (fun x => decide (E x)),List.countP_map]
  exact List.countP_congr fun _ _ => by simp

theorem count_rows (xs : List X) (ys : List Y) (E : X × Y → Prop) :
    hits (pairs xs ys) E = (xs.map fun x => hits ys (fun y => E (x,y))).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [pairs,hits,List.flatMap_cons,List.countP_append,List.countP_map,
      List.map_cons,List.sum_cons,Function.comp_def] at ih ⊢
    rw [ih]

theorem swap (xs : List X) (ys : List Y) (E : X × Y → Prop) :
    hits (pairs xs ys) E = hits (pairs ys xs) (fun p => E p.swap) := by
  induction xs with
  | nil => rw [count_rows,count_rows]; simp [hits,List.map_const',List.sum_replicate_nat]
  | cons x xs ih =>
    have split : hits (pairs (x::xs) ys) E =
        hits ys (fun y => E (x,y)) + hits (pairs xs ys) E := by
      rw [count_rows,count_rows,List.map_cons,List.sum_cons]
    rw [split,ih,count_rows,count_rows]
    clear ih split
    induction ys with
    | nil => simp [hits]
    | cons y ys prev =>
      simp only [List.map_cons,List.sum_cons,Prod.swap,hits,List.countP_cons,
        decide_eq_true_eq] at prev ⊢
      omega

theorem bound_rows (xs : List X) (ys : List Y) (E : X × Y → Prop) (D : X → Prop)
    (a b : Nat) (h : ∀ x ∈ xs, a * hits ys (fun y => E (x,y)) ≤ if D x then b else 0) :
    a * hits (pairs xs ys) E ≤ hits xs D * b := by
  rw [count_rows]
  induction xs with
  | nil => simp [hits]
  | cons x xs ih =>
    have hx := h x (by simp)
    have rest := ih (fun z hz => h z (List.mem_cons_of_mem _ hz))
    simp only [List.map_cons,List.sum_cons,Nat.mul_add,hits,List.countP_cons,decide_eq_true_eq,
      Nat.add_mul] at rest ⊢
    by_cases d : D x <;> simp only [d,ite_true,ite_false,Nat.zero_mul,Nat.one_mul] at hx ⊢
    all_goals simp only [hits] at hx; omega

/-- If no complete orbit fits in E, at most 15 of the 16 variants can
work. Saturate the event by forgetting the tested bits, then repeat. -/
private theorem step {rs : List R} (tests : List P) (size : tests.length = 16)
    (all : ∀ p, p ∈ tests) (f : P → R → R) (law : ∀ p, (rs.map (f p)).Perm rs)
    (E : R → Prop) (hole : ¬ ∃ r, ∀ p, E (f p r)) :
    16 * hits rs E ≤ 15 * hits rs (fun r => ∃ p, E (f p r)) := by
  let A (w : P × R) := E (f w.1 w.2)
  have eq : hits (pairs tests rs) A = 16 * hits rs E := by
    rw [count_rows]
    have base : (fun p => hits rs (fun r => A (p,r))) = fun _ => hits rs E :=
      funext fun p => permute (law p) E
    rw [base,List.map_const',List.sum_replicate_nat,size]
  rw [← eq,swap,Nat.mul_comm 15]
  apply Nat.le_trans (Nat.le_of_eq (Nat.one_mul _).symm)
  apply bound_rows
  intro r _
  split
  · rw [Nat.one_mul]
    unfold hits
    have less : tests.countP (fun p => decide (A (p,r))) ≠ tests.length :=
      fun h => hole ⟨r,fun p => of_decide_eq_true (List.countP_eq_length.mp h p (all p))⟩
    have lt := Nat.lt_of_le_of_ne List.countP_le_length less
    rw [size] at lt
    exact Nat.le_of_lt_succ lt
  · rename_i no
    have never : ∀ p, ¬ A (p,r) := fun p h => no ⟨p,h⟩
    simp [hits,never]

/-- Either success is small or, after losing fewer than d tiles, every
remaining (tile,column) admits an entire local test with all other
surviving tiles held constant. The choice of test can vary by column. -/
theorem batch [DecidableEq I] {rs : List R} (tests : List P) (size : tests.length = 16)
    (all : ∀ p, p ∈ tests) (move : I → J → P → R → R)
    (law : ∀ i j p, (rs.map (move i j p)).Perm rs)
    (view : I → R → X)
    (other : ∀ i j p r k, k ≠ i → view k (move i j p r) = view k r)
    (A : R → Prop) (d : Nat) (live : List I) (nd : live.Nodup)
    (E : R → Prop) (lift : ∀ r, E r → ∃ s, A s ∧ ∀ i ∈ live, view i r = view i s)
    (large : 15^d * rs.length < 16^d * hits rs E) :
    ∃ l : List I, l.Nodup ∧ l.length + d > live.length ∧
      ∀ i ∈ l, ∀ j, ∃ r, ∀ p, ∃ s, A s ∧ ∀ k ∈ l, view k (move i j p r) = view k s := by
  induction d generalizing live E with
  | zero =>
    have ub : hits rs E ≤ rs.length := List.countP_le_length
    simp only [Nat.pow_zero,Nat.one_mul] at large
    omega
  | succ d ih =>
    by_cases full : ∀ i ∈ live, ∀ j, ∃ r, ∀ p, E (move i j p r)
    · refine ⟨live,nd,by omega,?_⟩
      intro i hi j
      obtain ⟨r,ok⟩ := full i hi j
      exact ⟨r,fun p => lift _ (ok p)⟩
    have fail : ∃ i ∈ live, ∃ j, ¬ ∃ r, ∀ p, E (move i j p r) := by
      apply Classical.byContradiction
      exact fun no => full fun i hi j => Classical.byContradiction fun bad => no ⟨i,hi,j,bad⟩
    obtain ⟨i,hi,j,hole⟩ := fail
    let E' (r : R) := ∃ p, E (move i j p r)
    have bound : 16 * hits rs E ≤ 15 * hits rs E' :=
      step tests size all _ (law i j) E hole
    have more : 15^d * rs.length < 16^d * hits rs E' := by
      rw [Nat.pow_succ,Nat.pow_succ,Nat.mul_right_comm _ 15,
        Nat.mul_assoc (16^d)] at large
      have h := Nat.lt_of_lt_of_le large (Nat.mul_le_mul_left _ bound)
      rw [Nat.mul_left_comm (16^d),Nat.mul_comm 15 (16^d * _)] at h
      exact Nat.lt_of_mul_lt_mul_right h
    have back : ∀ r, E' r → ∃ s, A s ∧ ∀ k ∈ live.erase i, view k r = view k s := by
      rintro r ⟨p,ok⟩
      obtain ⟨s,yes,eq⟩ := lift _ ok
      refine ⟨s,yes,?_⟩
      intro k hk
      obtain ⟨ne,inl⟩ := nd.mem_erase_iff.mp hk
      exact (other i j p r k ne).symm.trans (eq k inl)
    obtain ⟨l,uniq,len,f⟩ := ih _ (nd.erase i) E' back more
    rw [List.length_erase_of_mem hi] at len
    exact ⟨l,uniq,by omega,f⟩

variable {W L : Type} {ws : List W} {den h num : Nat}

theorem hits_of_witness {i : L} {labels : List L} {event : L → Prop}
    (mem : i ∈ labels) (ok : event i) : 1 ≤ hits labels event :=
  List.countP_pos_iff.mpr ⟨i,mem,decide_eq_true ok⟩

/-- Double-count pairs of a successful draw and a case covering it. -/
theorem count_by_cover (labels : List L) (event : W → Prop) (part : L → W → Prop)
    (covers : ∀ w, event w → h ≤ hits labels (fun i => part i w))
    (each : ∀ i ∈ labels, den * hits ws (part i) ≤ num) :
    (h*den) * hits ws event ≤ labels.length*num := by
  let both (p : W × L) := part p.2 p.1
  have lower : h * hits ws event ≤ hits (pairs ws labels) both := by
    clear each
    rw [count_rows]
    induction ws with
    | nil => simp [hits]
    | cons w l ih =>
      simp only [hits,List.countP_cons,List.map_cons,List.sum_cons,Nat.mul_add,decide_eq_true_eq] at ih ⊢
      by_cases ok : event w
      · have le := covers w ok
        change h ≤ hits labels (fun i => both (w,i)) at le
        simp only [hits] at le
        simp [ok]
        omega
      · simp [ok]
        omega
  have upper := bound_rows labels ws (fun p => both p.swap) (fun _ => True) den
    num (fun i mem => by rw [ite_true]; exact each i mem)
  rw [← swap ws labels both] at upper
  rw [Nat.mul_comm h den,Nat.mul_assoc]
  exact Nat.le_trans (Nat.mul_le_mul_left den lower) (by simpa [hits] using upper)

end Verity.Transfer
