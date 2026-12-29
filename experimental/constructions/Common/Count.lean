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

/-- A sum whose terms take one value where E holds and another elsewhere. -/
theorem sum_two (E : A → Prop) (f : A → Nat) (X Y : Nat) : ∀ l : List A,
    (∀ a ∈ l, E a → f a = X) → (∀ a ∈ l, ¬E a → f a = Y) → (l.map f).sum = hits l E * X + hits l (fun a => ¬E a) * Y
  | [], _, _ => by simp [hits]
  | a :: l, yes, no => by
    have ih := sum_two E f X Y l (fun b m => yes b (List.mem_cons_of_mem _ m)) (fun b m => no b (List.mem_cons_of_mem _ m))
    rw [List.map_cons,List.sum_cons,hits.cons a l E,hits.cons a l fun b => ¬E b,ih]
    by_cases h : E a
    · rw [yes a List.mem_cons_self h]; simp [hits,h,Nat.add_mul]; omega
    · rw [no a List.mem_cons_self h]; simp [hits,h,Nat.add_mul]; omega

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

/-! The error of an idealized draw. -/

/-- **One test tells `real` from `ideal` by at most num/den**, its other inputs uniform over `others`: the
    pairs with a real one it passes are at most, as a share, those with an ideal one, and num/den. COUNT. A draw
    within an error of ideal for every event is this for every test (Pearl+'s `Within`). -/
def TellsWithin (others : List B) (real ideal : List A) (test : B → A → Prop) (num den : Nat) : Prop :=
  hits (others.flatMap fun b => real.map (Prod.mk b)) (fun w => test w.1 w.2) * ideal.length * den ≤
    hits (others.flatMap fun b => ideal.map (Prod.mk b)) (fun w => test w.1 w.2) * real.length * den +
      num * (others.length * real.length * ideal.length)

/-- Real ones drawn as the ideal ones are: every test tells them by 0. -/
theorem within_drawn (others : List B) (xs : List A) (test : B → A → Prop) (den : Nat) :
    TellsWithin others xs xs test 0 den := Nat.le_add_right _ _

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

/-- **Every draw good after the draws before it.** The good entries may depend on the draws before: if after every
    history they number from lo to hi, the sequences of n draws whose every entry is good after its history number
    from lo^n to hi^n. -/
theorem hits_good_after (xs : List A) (lo hi : Nat) : ∀ (n : Nat) (G : List A → A → Prop),
    (∀ h, lo ≤ hits xs (G h) ∧ hits xs (G h) ≤ hi) →
    lo ^ n ≤ hits (seqs xs n) (fun l => ∀ (j : Nat) (a : A), l[j]? = some a → G (l.take j) a) ∧
      hits (seqs xs n) (fun l => ∀ (j : Nat) (a : A), l[j]? = some a → G (l.take j) a) ≤ hi ^ n
  | 0, _, _ => by simp [seqs,vectors,hits]
  | n+1, G, each => by
    classical
    have first : ∀ a l, (∀ (j : Nat) (b : A), (a :: l)[j]? = some b → G ((a :: l).take j) b) ↔
        G [] a ∧ ∀ (j : Nat) (b : A), l[j]? = some b → G (a :: l.take j) b := fun a l =>
      ⟨fun all => ⟨all 0 a rfl,fun j b at_ => all (j+1) b at_⟩,fun ⟨h,t⟩ j b at_ => by
        cases j with
        | zero => cases at_; exact h
        | succ j => exact t j b at_⟩
    have rest := fun a => hits_good_after xs lo hi n (fun h => G (a :: h)) fun h => each (a :: h)
    have none : ∀ a, ¬G [] a → hits (seqs xs n) (fun l => G [] a ∧ ∀ (j : Nat) (b : A), l[j]? = some b → G (a :: l.take j) b) = 0 :=
      fun a no => hits.zero _ fun _ _ h => no h.1
    have two := fun X => sum_two (G []) (fun a => if G [] a then X else 0) X 0 xs (fun a _ g => by simp [g]) fun a _ g => by simp [g]
    simp only [Nat.mul_zero,Nat.add_zero] at two
    rw [seqs_succ,hits.flatMap,Nat.pow_succ,Nat.pow_succ,Nat.mul_comm _ lo,Nat.mul_comm _ hi]
    simp only [hits_map,first]
    constructor
    · refine Nat.le_trans (Nat.mul_le_mul_right _ (each []).1) (two (lo ^ n) ▸ sum_le xs fun a _ => ?_)
      by_cases g : G [] a
      · simpa [g] using (rest a).1
      · simp [g]
    · refine Nat.le_trans (two (hi ^ n) ▸ sum_le xs fun a _ => ?_) (Nat.mul_le_mul_right _ (each []).2)
      by_cases g : G [] a
      · simpa [g] using (rest a).2
      · exact Nat.le_trans (Nat.le_of_eq (none a g)) (Nat.zero_le _)

/-- **All good, all n times**: the sequences whose every entry is good are the good entries to the power n. -/
theorem hits_all_good (xs : List A) (G : A → Prop) (n : Nat) : hits (seqs xs n) (fun l => ∀ a ∈ l, G a) = hits xs G ^ n := by
  have both := hits_good_after xs (hits xs G) (hits xs G) n (fun _ => G) fun _ => ⟨Nat.le_refl _,Nat.le_refl _⟩
  rw [← Nat.le_antisymm both.2 both.1]
  exact hits_congr _ fun l _ => ⟨fun all j a at_ => all a (List.mem_of_getElem? at_),fun all a m => by
    obtain ⟨j,at_⟩ := List.getElem?_of_mem m
    exact all j a at_⟩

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

/-- The numbers below W^t whose every digit is good are the good digits to the power t. -/
theorem baseDigits_all_good (W t : Nat) (G : Nat → Prop) :
    hits (List.range (W ^ t)) (fun c => ∀ d ∈ baseDigits W t c, G d) = hits (List.range W) G ^ t := by
  rw [baseDigits_uniform W t fun l => ∀ d ∈ l, G d,hits_all_good]

end Constructions.Common
