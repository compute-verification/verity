import security.Proofs.Counting
import security.Proofs.Training.Labels

/-! Counting over finite experiments, beside Core's `hits` and sums: products by rows and by columns, every
    sequence with entries from given sets, every function between finite sets, and the digits of a number
    as a uniform sample. Every theorem is a COUNT; no assumption. A count is stated of a Bool test
    (`countP`); at `hits`, which is one, it is the same lemma. -/
set_option autoImplicit false
namespace Constructions.Common
open Verity

variable {A B C : Type}

/-! Sums over a list, beside Core's `sum_le`, `sum_add`, `sum_const` and `sum_zero`. -/

theorem sum_mul (l : List A) (c : Nat) (f : A → Nat) : (l.map fun x => c * f x).sum = c * (l.map f).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons,List.sum_cons,ih,Nat.mul_add]

theorem sum_filter (l : List A) (p : A → Bool) (f : A → Nat) :
    ((l.filter p).map f).sum = (l.map fun x => if p x then f x else 0).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.filter_cons]; cases h : p a <;> simp [h,ih]

theorem sum_flatMap (l : List A) (f : A → List B) (g : B → Nat) :
    ((l.flatMap f).map g).sum = (l.map fun a => ((f a).map g).sum).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [ih]

theorem sum_swap (l : List A) (m : List B) (f : A → B → Nat) :
    (l.map fun x => (m.map fun y => f x y).sum).sum = (m.map fun y => (l.map fun x => f x y).sum).sum := by
  induction l with
  | nil => exact (sum_zero m _ fun _ _ => rfl).symm
  | cons a l ih => simp only [List.map_cons,List.sum_cons,ih,sum_add]

/-! Counts, beside Core's `hits.zero`, `all`, `mono_mem`, `cons`, `split`, `union`, `flatMap`, `rows`. -/

theorem hits_map (f : A → B) (l : List A) (E : B → Prop) : hits (l.map f) E = hits l fun a => E (f a) := by
  unfold hits; rw [List.countP_map]; rfl

theorem hits_append (l m : List A) (E : A → Prop) : hits (l ++ m) E = hits l E + hits m E := List.countP_append

theorem hits_congr (l : List A) {E F : A → Prop} (same : ∀ a ∈ l, E a ↔ F a) : hits l E = hits l F :=
  Nat.le_antisymm (hits.mono_mem l fun a m => (same a m).mp) (hits.mono_mem l fun a m => (same a m).mpr)

/-- Two events that no listed run is in together. -/
theorem hits_disjoint (l : List A) (E F : A → Prop) (apart : ∀ a ∈ l, E a → ¬F a) :
    hits l (fun a => E a ∨ F a) = hits l E + hits l F := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    have := apart a List.mem_cons_self
    rw [hits.cons,hits.cons a l E,hits.cons a l F,ih fun x m => apart x (List.mem_cons_of_mem _ m)]
    by_cases e : E a <;> by_cases f : F a <;> simp [hits,e,f] at this ⊢ <;> omega

theorem hits_compl (l : List A) (E : A → Prop) : hits l E + hits l (fun a => ¬E a) = l.length := by
  rw [← hits_disjoint l E _ fun _ _ e no => no e]
  exact hits.all l fun a _ => Classical.em (E a)

/-! Products. -/

/-- A count over a family of lists, each with at most c. -/
theorem count_flatMap (f : A → List C) (p : C → Bool) (c : Nat) : ∀ xs : List A,
    (∀ a ∈ xs, (f a).countP p ≤ c) → (xs.flatMap f).countP p ≤ xs.length * c
  | [], _ => by simp
  | a :: xs, each => by
    have := each a List.mem_cons_self
    have := count_flatMap f p c xs fun a m => each a (List.mem_cons_of_mem _ m)
    simp only [List.flatMap_cons,List.countP_append,List.length_cons,Nat.succ_mul]
    omega

theorem hits_flatMap (f : A → List C) (E : C → Prop) (c : Nat) (xs : List A) (each : ∀ a ∈ xs, hits (f a) E ≤ c) :
    hits (xs.flatMap f) E ≤ xs.length * c := count_flatMap f _ c xs each

/-- A count over rows, each with at most c. -/
theorem count_rows (f : A → B → C) (p : C → Bool) (ys : List B) (c : Nat) (xs : List A)
    (each : ∀ a ∈ xs, ys.countP (fun b => p (f a b)) ≤ c) :
    (xs.flatMap fun a => ys.map (f a)).countP p ≤ xs.length * c :=
  count_flatMap _ p c xs fun a m => by rw [List.countP_map]; exact each a m

/-- **A few rows count in full**: the rows in q at most their whole length, each other row at most c. -/
theorem count_split (f : A → B → C) (p : C → Bool) (q : A → Bool) (ys : List B) (c : Nat) : ∀ xs : List A,
    (∀ a ∈ xs, q a = false → ys.countP (fun b => p (f a b)) ≤ c) →
    (xs.flatMap fun a => ys.map (f a)).countP p ≤ xs.countP q * ys.length + xs.length * c
  | [], _ => by simp
  | a :: xs, rare => by
    have ih := count_split f p q ys c xs fun a m => rare a (List.mem_cons_of_mem _ m)
    have all := List.countP_le_length (l := ys) (p := fun b => p (f a b))
    have few := rare a List.mem_cons_self
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.countP_cons,List.length_cons,
      Nat.succ_mul,Nat.add_mul,Function.comp_def] at ih ⊢
    cases h : q a <;> simp [h] at few ⊢ <;> omega

/-- A count over a product does not depend on which factor is the outer one. -/
theorem count_swap (f : A → B → List C) (p : C → Bool) (xs : List A) (ys : List B) :
    (xs.flatMap fun a => ys.flatMap (f a)).countP p = (ys.flatMap fun b => xs.flatMap fun a => f a b).countP p := by
  simp only [List.countP_flatMap,Function.comp_def]
  exact sum_swap xs ys fun a b => (f a b).countP p

theorem hits_swap (f : A → B → List C) (E : C → Prop) (xs : List A) (ys : List B) :
    hits (xs.flatMap fun a => ys.flatMap (f a)) E = hits (ys.flatMap fun b => xs.flatMap fun a => f a b) E :=
  count_swap f _ xs ys

/-- A count over columns, each with at most c. -/
theorem count_cols (f : A → B → C) (p : C → Bool) (xs : List A) (c : Nat) (ys : List B)
    (each : ∀ b ∈ ys, xs.countP (fun a => p (f a b)) ≤ c) :
    (xs.flatMap fun a => ys.map (f a)).countP p ≤ ys.length * c := by
  simp only [List.map_eq_flatMap]
  rw [count_swap (fun a b => [f a b])]
  refine count_flatMap _ p c ys fun b m => ?_
  rw [← List.map_eq_flatMap,List.countP_map]
  exact each b m

/-! Every pair of two lists is Core's `product`, of length `product_size`. The two lemmas after are of a function of
    every pair, `product` at `Prod.mk`. -/
export Verity.Learning (product product_size)

theorem length_product (f : A → B → C) (ys : List B) (xs : List A) :
    (xs.flatMap fun a => ys.map (f a)).length = xs.length * ys.length := by
  simp only [List.length_flatMap,List.length_map,sum_const]

theorem nodup_product (f : A → B → C) (inj : ∀ a b a' b', f a b = f a' b' → a = a' ∧ b = b') {ys : List B}
    (hy : ys.Nodup) {xs : List A} (hx : xs.Nodup) : (xs.flatMap fun a => ys.map (f a)).Nodup := by
  refine List.pairwise_flatMap.mpr ⟨fun a _ => hy.map _ fun b b' ne eq => ne (inj _ _ _ _ eq).2,
    hx.imp fun {a a'} ne u mu v mv eq => ?_⟩
  obtain ⟨b,_,rfl⟩ := List.mem_map.mp mu
  obtain ⟨b',_,rfl⟩ := List.mem_map.mp mv
  exact ne (inj _ _ _ _ eq).1

/-! Sequences. -/

/-- Every sequence whose i-th entry is from the i-th set. -/
def vectors : List (List A) → List (List A)
  | [] => [[]]
  | X :: Xs => X.flatMap fun a => (vectors Xs).map (a :: ·)

theorem mem_vectors_cons {X : List A} {Xs : List (List A)} {a : A} {v : List A} :
    a :: v ∈ vectors (X :: Xs) ↔ a ∈ X ∧ v ∈ vectors Xs := by simp [vectors]

theorem length_of_mem_vectors : ∀ {Xs : List (List A)} {v : List A}, v ∈ vectors Xs → v.length = Xs.length
  | [], v, mem => by simp [vectors] at mem; simp [mem]
  | X :: Xs, v, mem => by
    obtain ⟨a,-,m⟩ := List.mem_flatMap.mp mem
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp m
    simp [length_of_mem_vectors hw]

/-- A count over the sequences, by their first entry. -/
theorem hits_vectors (X : List A) (Xs : List (List A)) (E : List A → Prop) :
    hits (vectors (X :: Xs)) E = (X.map fun a => hits (vectors Xs) fun v => E (a :: v)).sum := by
  rw [vectors,hits.flatMap]
  simp only [hits_map]

/-- Every sequence of n members of xs. -/
def seqs (xs : List A) (n : Nat) : List (List A) := vectors (List.replicate n xs)

theorem seqs_succ (xs : List A) (n : Nat) : seqs xs (n+1) = xs.flatMap fun a => (seqs xs n).map (a :: ·) := rfl

theorem length_seqs (xs : List A) : ∀ n, (seqs xs n).length = xs.length^n
  | 0 => rfl
  | n+1 => by rw [seqs_succ,length_product,length_seqs xs n,Nat.pow_succ,Nat.mul_comm]

theorem mem_seqs (xs : List A) : ∀ {n : Nat} {l : List A}, l ∈ seqs xs n ↔ l.length = n ∧ ∀ a ∈ l, a ∈ xs
  | 0, l => by cases l <;> simp [seqs,vectors]
  | n+1, [] => by simp [seqs_succ]
  | n+1, a :: l => by
    have := mem_seqs xs (n := n) (l := l)
    simp [seqs_succ,this]
    exact ⟨fun ⟨h,k,j⟩ => ⟨k,h,j⟩,fun ⟨h,k,j⟩ => ⟨k,h,j⟩⟩

theorem nodup_seqs {xs : List A} (hx : xs.Nodup) : ∀ n, (seqs xs n).Nodup
  | 0 => by simp [seqs,vectors]
  | n+1 => nodup_product (· :: ·) (fun _ _ _ _ e => by simpa using e) (nodup_seqs hx n) hx

/-- A count over the sequences by their last entry. -/
theorem count_seqs_concat (xs : List A) (p : List A → Bool) : ∀ n, (seqs xs (n+1)).countP p =
    ((seqs xs n).flatMap fun l => xs.map fun a => l ++ [a]).countP p
  | 0 => by simp [seqs,vectors,← List.map_eq_flatMap]
  | n+1 => by
    rw [seqs_succ xs (n+1)]
    conv => rhs; rw [seqs_succ,List.flatMap_assoc]
    rw [List.countP_flatMap,List.countP_flatMap]
    refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
    simp only [Function.comp_apply]
    rw [List.countP_map,count_seqs_concat xs _ n,List.flatMap_map]
    simp only [List.countP_flatMap,List.countP_map,Function.comp_def,List.cons_append]

/-- **All good, all n times**: the sequences whose every entry is good are the good entries to the power n. -/
theorem hits_all_good (xs : List A) (G : A → Prop) : ∀ n, hits (seqs xs n) (fun l => ∀ a ∈ l, G a) = hits xs G ^ n
  | 0 => by simp [seqs,vectors,hits]
  | n+1 => by
    have each : ∀ a, hits (seqs xs n) (fun l => ∀ b ∈ a :: l, G b) = hits [a] G * hits xs G ^ n := fun a => by
      rw [← hits_all_good xs G n]
      by_cases g : G a
      · rw [show hits [a] G = 1 by simp [hits,g],Nat.one_mul]
        exact hits_congr _ fun l _ => by simp [g]
      · rw [show hits [a] G = 0 by simp [hits,g],Nat.zero_mul]
        exact hits.zero _ fun l _ all => g (all a List.mem_cons_self)
    rw [seqs_succ,hits.flatMap,Nat.pow_succ]
    simp only [hits_map,each]
    clear each
    generalize hits xs G ^ n = c
    induction xs with
    | nil => simp [hits]
    | cons a xs ih => rw [List.map_cons,List.sum_cons,ih,hits.cons a xs G,Nat.mul_add,Nat.mul_comm (hits [a] G)]

/-! Functions. -/

/-- Every function from n places to D values. -/
def tables : (n D : Nat) → List (Fin n → Fin D)
  | 0, _ => [fun i => i.elim0]
  | n+1, D => (tables n D).flatMap fun v => (List.finRange D).map fun a => (Fin.cases a v : Fin (n+1) → Fin D)

theorem length_tables : ∀ n D : Nat, (tables n D).length = D^n
  | 0, _ => rfl
  | n+1, D => by rw [tables,length_product,length_tables n D,List.length_finRange,Nat.pow_succ]

theorem mem_tables (D : Nat) : ∀ (n : Nat) (v : Fin n → Fin D), v ∈ tables n D
  | 0, v => List.mem_singleton.mpr (funext fun i => i.elim0)
  | n+1, v => List.mem_flatMap.mpr ⟨fun i => v i.succ,mem_tables D n _,
      List.mem_map.mpr ⟨v 0,List.mem_finRange _,funext fun i => by cases i using Fin.cases <;> rfl⟩⟩

theorem nodup_tables (D : Nat) : ∀ n, (tables n D).Nodup
  | 0 => by simp [tables]
  | n+1 => by
    have split : ∀ (v : Fin n → Fin D) (a : Fin D) (v' : Fin n → Fin D) (a' : Fin D),
        (Fin.cases a v : Fin (n+1) → Fin D) = Fin.cases a' v' → v = v' ∧ a = a' := fun _ _ _ _ e =>
      ⟨funext fun i => congrFun e i.succ,congrFun e 0⟩
    exact nodup_product _ split (List.nodup_finRange D) (nodup_tables D n)

/-! Digits. -/

/-- The t digits of a number to the base W, lowest first: a sample of t members out of W, with repetition. -/
def baseDigits (W : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | t+1, c => c % W :: baseDigits W t (c / W)

/-- Its digit j. -/
theorem baseDigits_eq (W : Nat) : ∀ t c : Nat, baseDigits W t c = (List.range t).map fun j => c / W ^ j % W
  | 0, _ => rfl
  | t+1, c => by
    rw [baseDigits,baseDigits_eq W t,List.range_succ_eq_map,List.map_cons,List.map_map]
    simp [Function.comp_def,Nat.pow_succ,Nat.mul_comm,Nat.div_div_eq_div_mul]

/-- The numbers below M·W, by their last digit and the rest. -/
theorem hits_blocks (W : Nat) (E : Nat → Nat → Prop) : ∀ M : Nat, hits (List.range (M * W)) (fun c => E (c % W) (c / W)) =
    ((List.range M).map fun q => hits (List.range W) fun d => E d q).sum
  | 0 => by simp [hits]
  | M+1 => by
    rw [Nat.succ_mul,List.range_add,hits_append,hits_blocks W E M,List.range_succ,List.map_append,List.sum_append,hits_map]
    congr 1
    rw [List.map_singleton,List.sum_singleton]
    refine hits_congr _ fun d m => ?_
    have lt := List.mem_range.mp m
    rw [Nat.mul_comm,Nat.mul_add_mod,Nat.mod_eq_of_lt lt,Nat.mul_add_div (by omega),Nat.div_eq_of_lt lt,Nat.add_zero]

/-- **The digits of a number below W^t are uniform**: every event holds of as many numbers as sequences. -/
theorem baseDigits_uniform (W : Nat) : ∀ (t : Nat) (E : List Nat → Prop),
    hits (List.range (W ^ t)) (fun c => E (baseDigits W t c)) = hits (seqs (List.range W) t) E
  | 0, _ => rfl
  | t+1, E => by
    rw [Nat.pow_succ,seqs_succ,hits.flatMap]
    simp only [hits_map,baseDigits]
    rw [hits_blocks W (fun d q => E (d :: baseDigits W t q)),← hits.rows _ _ fun x : Nat × Nat => E (x.2 :: baseDigits W t x.1),
      hits.columns]
    exact congrArg List.sum (List.map_congr_left fun d _ => baseDigits_uniform W t fun l => E (d :: l))

end Constructions.Common
