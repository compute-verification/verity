import constructions.ForcedReads.Codec
import security.Proofs.Accounting.Space
import security.Proofs.Finite

/-! The counting, with two primitives idealized: the codec's permutation and H.

    The codec's permutation: for each key, Encode(key, ·) is a uniformly random permutation of the q
    words, so under distinct keys the encodings are independent uniform words and the encoded memory E is
    uniform over a family of sequences of words (a list without repetition). H: at each read's fresh
    seed, a uniformly random function from words to D digests. The device is any functions: it holds
    one of N values, any function of the memory, and then makes calls, to the memory or to H. Every
    theorem is a COUNT over executions: the memories of the family and the digests of their encodings. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.Accounting Verity.PoUS

variable {n q N r D : Nat} {Call W : Type}

/-! Counting over products of sequences. -/

theorem count_rows {A B C : Type} (f : A → B → C) (P : C → Bool) (ys : List B) (c : Nat) :
    ∀ xs : List A, (∀ a ∈ xs, ys.countP (fun b => P (f a b)) ≤ c) →
      (xs.flatMap fun a => ys.map (f a)).countP P ≤ xs.length * c := by
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih =>
    intro each
    have := each a List.mem_cons_self
    have := ih fun a m => each a (List.mem_cons_of_mem _ m)
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.length_cons,Nat.succ_mul,
      Function.comp_def] at *
    omega

theorem count_cons {A B C : Type} (f : A → B → C) (P : C → Bool) (b : B) (ys : List B) :
    ∀ xs : List A, (xs.flatMap fun a => (b :: ys).map (f a)).countP P =
      xs.countP (fun a => P (f a b)) + (xs.flatMap fun a => ys.map (f a)).countP P := by
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih =>
    simp only [List.flatMap_cons,List.countP_append,List.map_cons,List.countP_cons] at ih ⊢
    omega

theorem count_cols {A B C : Type} (f : A → B → C) (P : C → Bool) (xs : List A) (c : Nat) :
    ∀ ys : List B, (∀ b ∈ ys, xs.countP (fun a => P (f a b)) ≤ c) →
      (xs.flatMap fun a => ys.map (f a)).countP P ≤ ys.length * c := by
  intro ys
  induction ys with
  | nil => simp
  | cons b ys ih =>
    intro each
    have := each b List.mem_cons_self
    have := ih fun b m => each b (List.mem_cons_of_mem _ m)
    rw [count_cons,List.length_cons,Nat.succ_mul]
    omega

theorem length_product {A B C : Type} (f : A → B → C) (ys : List B) :
    ∀ xs : List A, (xs.flatMap fun a => ys.map (f a)).length = xs.length * ys.length := by
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih => simp [ih,Nat.succ_mul,Nat.add_comm]

theorem count_le_one {A : Type} (p : A → Bool) : ∀ l : List A, l.Nodup →
    (∀ a ∈ l, ∀ b ∈ l, p a = true → p b = true → a = b) → l.countP p ≤ 1
  | [], _, _ => by simp
  | a :: l, nodup, same => by
    obtain ⟨fresh,nodup⟩ := List.nodup_cons.mp nodup
    have ih := count_le_one p l nodup fun x mx y my =>
      same x (List.mem_cons_of_mem _ mx) y (List.mem_cons_of_mem _ my)
    rw [List.countP_cons]
    cases h : p a with
    | false => simpa using ih
    | true =>
      have none : l.countP p = 0 := List.countP_eq_zero.mpr fun b mb pb =>
        fresh (same a List.mem_cons_self b (List.mem_cons_of_mem _ mb) h (by simpa using pb) ▸ mb)
      simp [none]

theorem count_or {A : Type} (p p' : A → Bool) : ∀ l : List A,
    l.countP (fun x => p x || p' x) ≤ l.countP p + l.countP p' := by
  intro l
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.countP_cons]
    cases p x <;> cases p' x <;> simp <;> omega

theorem count_any {A I : Type} (bad : I → A → Bool) (runs : List A) (c : Nat)
    (each : ∀ i, runs.countP (bad i) ≤ c) : ∀ l : List I,
    runs.countP (fun x => l.any fun i => bad i x) ≤ l.length * c := by
  intro l
  induction l with
  | nil => simp
  | cons i l ih =>
    have := count_or (bad i) (fun x => l.any fun i => bad i x) runs
    have := each i
    simp only [List.any_cons,List.length_cons,Nat.succ_mul]
    omega

theorem split {A B : Type} (ys : List B) (P : A × B → Bool) (Q : A → Bool) (c : Nat)
    (rare : ∀ a, Q a = false → ys.countP (fun b => P (a,b)) ≤ c) : ∀ xs : List A,
    (xs.flatMap fun a => ys.map (Prod.mk a)).countP P ≤ xs.countP Q * ys.length + xs.length * c := by
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih =>
    have all := List.countP_le_length (l := ys) (p := fun b => P (a,b))
    have few := rare a
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.countP_cons,List.length_cons,
      Nat.succ_mul,Nat.add_mul,Function.comp_def] at ih ⊢
    cases h : Q a <;> simp [h] at few ⊢ <;> omega

/-- Every sequence of T symbols out of r. -/
def lists (r : Nat) : Nat → List (List (Fin r))
  | 0 => [[]]
  | T+1 => (List.finRange r).flatMap fun a => (lists r T).map (a :: ·)

theorem length_lists (r T : Nat) : (lists r T).length = r^T := by
  induction T with
  | zero => rfl
  | succ T ih =>
    have sum : ∀ l : List (Fin r), (l.flatMap fun a => (lists r T).map (a :: ·)).length = l.length * r^T := by
      intro l
      induction l with
      | nil => simp
      | cons a l h => simp [h,ih,Nat.succ_mul,Nat.add_comm]
    rw [lists,sum,List.length_finRange,Nat.pow_succ,Nat.mul_comm]

theorem mem_lists {T : Nat} : ∀ l : List (Fin r), l.length = T → l ∈ lists r T := by
  induction T with
  | zero => intro l h; simp [lists,List.length_eq_zero_iff.mp h]
  | succ T ih =>
    intro l h
    match l, h with
    | a :: l, h => simp [lists,ih l (by simpa using h)]

/-- Every sequence of n values out of D. -/
def tables : (n D : Nat) → List (Fin n → Fin D)
  | 0, _ => [fun i => i.elim0]
  | n+1, D => (tables n D).flatMap fun v => (List.finRange D).map fun a => (Fin.cases a v : Fin (n+1) → Fin D)

theorem length_tables : ∀ n D : Nat, (tables n D).length = D^n
  | 0, _ => rfl
  | n+1, D => by rw [tables,length_product,length_tables n D,List.length_finRange,Nat.pow_succ]

/-- **One coordinate.** An event that, the other coordinates fixed, holds for at most one value of
    coordinate i holds for at most a share 1/D of the sequences. -/
theorem fiber : ∀ {n : Nat} (P : (Fin n → Fin D) → Bool) (i : Fin n),
    (∀ u v, P u = true → P v = true → (∀ j, j ≠ i → u j = v j) → u = v) →
    (tables n D).countP P * D ≤ (tables n D).length
  | 0, _, i, _ => i.elim0
  | n+1, P, i, one => by
    rw [tables,length_product,List.length_finRange]
    cases i using Fin.cases with
    | zero =>
      refine Nat.le_trans (Nat.mul_le_mul_right D (count_rows _ P _ 1 _ fun v _ =>
        count_le_one _ _ (List.nodup_finRange D) fun a _ b _ pa pb => ?_)) (by simp)
      have := congrFun (one _ _ pa pb fun j ne => by cases j using Fin.cases <;> simp at ne ⊢) 0
      simpa using this
    | succ i =>
      refine Nat.le_trans (Nat.mul_le_mul_right D (count_cols _ P _ ((tables n D).length / D) _
        fun a _ => ?_)) ?_
      · have pos : 0 < D := a.pos
        refine (Nat.le_div_iff_mul_le pos).mpr (fiber (fun v => P (Fin.cases a v)) i fun u v pu pv off => ?_)
        have := one _ _ pu pv fun j ne => by
          cases j using Fin.cases with
          | zero => rfl
          | succ j => exact off j fun eq => ne (congrArg Fin.succ eq)
        funext j
        simpa using congrFun this j.succ
      · rw [List.length_finRange]
        exact Nat.mul_le_mul_right D (Nat.mul_div_le ..)

theorem nodup_tables : ∀ n D : Nat, (tables n D).Nodup
  | 0, _ => by simp [tables]
  | n+1, D => by
    refine List.pairwise_flatMap.mpr ⟨fun v _ => ?_,(nodup_tables n D).imp fun {u v} ne x mx y my eq => ?_⟩
    · refine (List.nodup_finRange D).map _ fun a b ne eq => ne ?_
      simpa using congrFun eq 0
    · obtain ⟨a,_,rfl⟩ := List.mem_map.mp mx
      obtain ⟨b,_,rfl⟩ := List.mem_map.mp my
      exact ne (funext fun j => by simpa using congrFun eq j.succ)

/-! The family of memories, and Core's count of the memories a held value predicts. -/

/-- Every read: a memory of the family and an address. -/
def everyRead (family : List (Fin n → Fin q)) : List ((Fin n → Fin q) × Fin n) :=
  family.flatMap fun E => (List.finRange n).map (Prod.mk E)

theorem count_reads (family : List (Fin n → Fin q)) (P : (Fin n → Fin q) → Fin n → Bool) :
    ((family.map fun E => (E,())).flatMap fun w => (List.finRange n).map (Prod.mk w)).countP
      (fun t => P t.1.1 t.2) = (everyRead family).countP (fun t => P t.1 t.2) := by
  induction family with
  | nil => rfl
  | cons E family ih =>
    simp only [everyRead,List.map_cons,List.flatMap_cons,List.countP_append,List.countP_map] at ih ⊢
    rw [ih]; rfl

/-- **The interface with Core.** A device whose answer to every address is a function of its held
    value, one of N, and of an advice, one of the values of a list; both are any functions of the
    memory. (1) The memories on which all but e addresses are answered with the encoding number at most
    N·#advice·(n·q+1)^e (Core's `Storage.space`). (2) The reads so answered, over the memories and the n
    addresses, number at most (n − (e+1))·#memories + (e+1)·N·#advice·(n·q+1)^e (Core's
    `Storage.fresh`). A COUNT over executions. Idealized: the codec's permutation (the family). -/
theorem advised {A : Type} (family : List (Fin n → Fin q)) (unique : family.Nodup)
    (held : (Fin n → Fin q) → Fin N) (advice : (Fin n → Fin q) → A) (advs : List A)
    (all : ∀ E, advice E ∈ advs) (predict : Fin N → A → Fin n → Fin q) (e : Nat) :
    family.countP (fun E => high e fun i => predict (held E) (advice E) i == E i) ≤
      N * advs.length * (n*q+1)^e ∧
    (everyRead family).countP (fun t => predict (held t.1) (advice t.1) t.2 == t.1 t.2) ≤
      (n-(e+1)) * family.length + (e+1) * (N * advs.length * (n*q+1)^e) := by
  let pass (w : (Fin n → Fin q) × Unit) (i : Fin n) : Bool := predict (held w.1) (advice w.1) i == w.1 i
  have limit : possibilities (fun w => high e (pass w) = true)
      (fun w : (Fin n → Fin q) × Unit => (held w.1,advice w.1)) (N * advs.length) :=
    possibilities.pair ⟨List.finRange N,by simp,fun _ _ => List.mem_finRange _⟩
      ⟨advs,Nat.le_refl _,fun _ _ => all _⟩
  have nodup : (family.map fun E => (E,())).Nodup :=
    List.Pairwise.map _ (fun _ _ h eq => h (congrArg Prod.fst eq)) unique
  have sound : Reads Prod.fst ((fun k : Fin N × A => predict k.1 k.2) ∘ fun w => (held w.1,advice w.1)) pass :=
    fun _ _ ok => beq_iff_eq.mp ok
  have one := Storage.space _ nodup _ _ pass e sound limit (fun _ _ _ _ _ _ => rfl)
  have two := Storage.fresh _ nodup _ _ pass e sound limit (fun _ _ _ _ _ _ => rfl)
  rw [count_reads family (fun E i => predict (held E) (advice E) i == E i),List.length_map] at two
  rw [List.countP_map] at one
  exact ⟨one,two⟩

/-- In bits: 2^space held values, 2^a answers for each of k blocks and a correction of 2^c values
    for each of e missed blocks are, by s bits, fewer than a family of 2^B memories. -/
theorem family_exceeds {N M k n q e space a c s B L : Nat} (holds : N ≤ 2^space) (answers : M ≤ 2^a)
    (word : n*q+1 ≤ 2^c) (sum : space + a*k + c*e + s ≤ B) (members : 2^B ≤ L) :
    N * M^k * (n*q+1)^e * 2^s ≤ L :=
  calc N * M^k * (n*q+1)^e * 2^s
      ≤ 2^space * (2^a)^k * (2^c)^e * 2^s := Nat.mul_le_mul_right _ (Nat.mul_le_mul
        (Nat.mul_le_mul holds (Nat.pow_le_pow_left answers k)) (Nat.pow_le_pow_left word e))
    _ = 2^(space + a*k + c*e + s) := by simp only [← Nat.pow_mul,← Nat.pow_add]
    _ ≤ L := Nat.le_trans (Nat.pow_le_pow_right (by decide) sum) members

/-- 2^a blocks of b-bit words: a correction is a + b + 1 bits. -/
theorem word_bits (a b : Nat) : 2^a * 2^b + 1 ≤ 2^(a+b+1) := by
  rw [← Nat.pow_add,Nat.pow_succ]
  have := Nat.pow_pos (n := a+b) (show 0 < 2 by decide)
  omega

/-! Stacking: a block whose data is another block's encoding. It is not free, and a key drawn after
    the data makes it one key in many. -/

/-- **Stacking shrinks the family.** A family of memories that is determined by m of its n coordinates
    (the others are functions of those, as a block whose data is another block's encoding is) has at
    most q^m members: the headline's B is then the m free blocks' bits, and only they are credited. -/
theorem determined {m : Nat} (family : List (Fin n → Fin q)) (unique : family.Nodup)
    (free : Fin m → Fin n)
    (rest : ∀ E E', E ∈ family → E' ∈ family → (∀ a, E (free a) = E' (free a)) → E = E') :
    family.length ≤ q^m := by
  have h : possibilities (· ∈ family) (fun E : Fin n → Fin q => List.ofFn fun a => E (free a)) (q^m) :=
    ⟨lists q m,Nat.le_of_eq (length_lists q m),fun _ _ => mem_lists _ (by simp)⟩
  have := h.count family unique fun u v a b eq => rest u v a b fun x => by
    have := congrArg (fun l => l[x.val]?) eq
    simpa using this
  rwa [hits,List.countP_eq_length_filter,List.filter_eq_self.mpr (by simp)] at this

/-- **Data fixed before a key is that key's encoding of a fixed block for at most one key.** For data
    D and a block B that do not vary with the key, at most one key σ of a set has Encode(σ, B) = D. A
    COUNT over executions that differ in one key: a share at most one over the number of keys.
    Hypothesis: the codec separates keys (`KeySeparating`, a `Prop` of the codec). -/
theorem carries_at_most_once {Block Enc : Type} [DecidableEq Enc] (c : Codec Nat Block Enc)
    (sep : KeySeparating c Eq) (keys : List Nat) (distinct : keys.Nodup) (D : Enc) (B : Block) :
    keys.countP (fun σ => c.encode σ B = D) ≤ 1 :=
  count_le_one _ keys distinct fun σ _ τ _ a b =>
    sep B σ τ ((of_decide_eq_true a).trans (of_decide_eq_true b).symm)

/-! The device's calls in a pass, and H at each read's fresh seed. -/

/-- What the device has after some calls: the memory's answers, and the words it hashed with their
    digests. A word is what H is called on: a read with an encoding. -/
abbrev Had (r : Nat) (W : Type) (D : Nat) := List (Fin r) × List (W × Fin D)

/-- One call: about the memory (left) or to H (right), chosen from what the device has. -/
def step (ask : Had r W D → Call ⊕ W) (tells : Call → Fin r) (H : W → Fin D) (g : Had r W D) :
    Had r W D :=
  match ask g with
  | .inl x => (g.1 ++ [tells x],g.2)
  | .inr y => (g.1,g.2 ++ [(y,H y)])

def play (ask : Had r W D → Call ⊕ W) (tells : Call → Fin r) (H : W → Fin D) :
    Nat → Had r W D → Had r W D
  | 0, g => g
  | t+1, g => play ask tells H t (step ask tells H g)

theorem kept (ask : Had r W D → Call ⊕ W) (tells : Call → Fin r) (H : W → Fin D) :
    ∀ (t : Nat) (g : Had r W D) (c : W × Fin D), c ∈ g.2 → c ∈ (play ask tells H t g).2 := by
  intro t
  induction t with
  | zero => exact fun _ _ m => m
  | succ t ih =>
    intro g c m
    refine ih _ c ?_
    unfold step
    split <;> simp [m]

/-- A device that never hashes the word x makes the same calls whatever H is at x. -/
theorem unasked [DecidableEq W] (ask : Had r W D → Call ⊕ W) (tells : Call → Fin r) (H0 : W → Fin D) (x : W)
    (v : Fin D) : ∀ (t : Nat) (g : Had r W D), x ∉ (play ask tells H0 t g).2.map Prod.fst →
      play ask tells (fun y => if y = x then v else H0 y) t g = play ask tells H0 t g := by
  intro t
  induction t with
  | zero => exact fun _ _ => rfl
  | succ t ih =>
    intro g miss
    have same : step ask tells (fun y => if y = x then v else H0 y) g = step ask tells H0 g := by
      unfold step
      cases h : ask g with
      | inl _ => rfl
      | inr y =>
        have : y ≠ x := fun eq => miss (List.mem_map.mpr ⟨(y,H0 y),
          kept ask tells H0 t _ _ (by simp [step,h]),eq⟩)
        simp [this]
    rw [play,same]
    exact ih _ miss

/-- H in an execution: at read i and its encoding E i the digest v i, elsewhere H0, fixed outside every count. -/
def hashAt (E : Fin n → Fin q) (v : Fin n → Fin D) (H0 : Fin n × Fin q → Fin D) (w : Fin n × Fin q) : Fin D :=
  if w.2 = E w.1 then v w.1 else H0 w

theorem grows {W : Type} (ask : Had r W D → Call ⊕ W) (tells : Call → Fin r) (H : W → Fin D) :
    ∀ (t : Nat) (g : Had r W D), ∃ s, (play ask tells H t g).2 = g.2 ++ s ∧ s.length ≤ t := by
  intro t
  induction t with
  | zero => exact fun g => ⟨[],by simp [play],Nat.le_refl _⟩
  | succ t ih =>
    intro g
    obtain ⟨s,eq,len⟩ := ih (step ask tells H g)
    rw [play,eq]
    cases h : ask g with
    | inl x => exact ⟨s,by simp [step,h],by omega⟩
    | inr w => exact ⟨(w,H w) :: s,by simp [step,h],by simp; omega⟩

/-- The device's calls, in order. -/
def calls {W : Type} (ask : Had r W D → Call ⊕ W) (tells : Call → Fin r) (H : W → Fin D) :
    Nat → Had r W D → List (Call ⊕ W)
  | 0, _ => []
  | t+1, g => ask g :: calls ask tells H t (step ask tells H g)

/-- The memory's answers the device ends with are one for each of its calls to the memory. -/
theorem answers_calls {W : Type} (ask : Had r W D → Call ⊕ W) (tells : Call → Fin r) (H : W → Fin D) :
    ∀ (t : Nat) (g : Had r W D),
      (play ask tells H t g).1.length = g.1.length + (calls ask tells H t g).countP Sum.isLeft := by
  intro t
  induction t with
  | zero => exact fun _ => rfl
  | succ t ih =>
    intro g
    rw [play,ih,calls,List.countP_cons]
    cases h : ask g <;> simp [step,h] <;> omega

/-- H's answer with no memory: read i's encoding is recognized by its place among the words hashed. -/
def guess (hit : Fin n → Nat) (v : Fin n → Fin D) (H0 : Fin n × Fin q → Fin D)
    (g : Had r (Fin n × Fin q) D) (w : Fin n × Fin q) : Fin D :=
  if (g.2.map Prod.fst ++ [w])[hit w.1]? = some w then v w.1 else H0 w

/-- The device's calls with no memory: the memory's answers are read from a list. -/
def rerun (ask : Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q) (H0 : Fin n × Fin q → Fin D)
    (v : Fin n → Fin D) (hit : Fin n → Nat) :
    Nat → List (Fin r) → Had r (Fin n × Fin q) D → Had r (Fin n × Fin q) D
  | 0, _, g => g
  | t+1, p, g =>
    match ask g with
    | .inl _ =>
      match p with
      | a :: p => rerun ask H0 v hit t p (g.1 ++ [a],g.2)
      | [] => g
    | .inr w => rerun ask H0 v hit t p (g.1,g.2 ++ [(w,guess hit v H0 g w)])

/-- The device's calls are its calls with no memory, on the memory's answers and, for each read, the
    place of its encoding among the words hashed. -/
theorem reruns (ask : Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q) (tells : Call → Fin r)
    (E : Fin n → Fin q) (v : Fin n → Fin D) (H0 : Fin n × Fin q → Fin D) (F : Had r (Fin n × Fin q) D) :
    ∀ (t : Nat) (g : Had r (Fin n × Fin q) D), play ask tells (hashAt E v H0) t g = F →
      ∃ p, g.1 ++ p = F.1 ∧ ∀ z, rerun ask H0 v (fun i => (F.2.map Prod.fst).idxOf (i,E i)) t (p ++ z) g = F := by
  intro t
  induction t with
  | zero => exact fun g eq => ⟨[],by simp [← eq,play],fun _ => eq⟩
  | succ t ih =>
    intro g eq
    rw [play] at eq
    cases h : ask g with
    | inl x =>
      obtain ⟨p,len,run⟩ := ih _ eq
      simp only [step,h] at len run
      exact ⟨tells x :: p,by simpa using len,fun z => by simpa only [rerun,h,List.cons_append] using run z⟩
    | inr w =>
      obtain ⟨s,pre,_⟩ := grows ask tells (hashAt E v H0) t (step ask tells (hashAt E v H0) g)
      obtain ⟨p,len,run⟩ := ih _ eq
      rw [eq] at pre
      simp only [step,h] at len run pre
      have same : guess (fun i => (F.2.map Prod.fst).idxOf (i,E i)) v H0 g w = hashAt E v H0 w := by
        have words : F.2.map Prod.fst = (g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst := by simp [pre]
        unfold guess hashAt
        generalize F.2.map Prod.fst = L at words
        subst words
        congr 1
        apply propext
        constructor
        · intro at_
          have lt : ((g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst).idxOf (w.1,E w.1) <
              (g.2.map Prod.fst ++ [w]).length := by
            apply Nat.lt_of_not_le
            intro le
            rw [List.getElem?_eq_none le] at at_
            cases at_
          have inL : ((g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst).idxOf (w.1,E w.1) <
              ((g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst).length := by
            rw [List.length_append]; omega
          have got : ((g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst)[
              ((g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst).idxOf (w.1,E w.1)]? = some (w.1,E w.1) := by
            rw [List.getElem?_eq_getElem inL,List.getElem_idxOf inL]
          rw [List.getElem?_append_left lt,at_] at got
          exact congrArg Prod.snd (Option.some.inj got)
        · intro hit
          have x : w = (w.1,E w.1) := Prod.ext rfl hit
          have mem : (w.1,E w.1) ∈ g.2.map Prod.fst ++ [w] := by rw [← x]; simp
          have lt := List.idxOf_lt_length_of_mem mem
          show (g.2.map Prod.fst ++ [w])[((g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst).idxOf (w.1,E w.1)]? = some w
          have idx : ((g.2.map Prod.fst ++ [w]) ++ s.map Prod.fst).idxOf (w.1,E w.1) =
              (g.2.map Prod.fst ++ [w]).idxOf (w.1,E w.1) := by rw [List.idxOf_append]; simp only [mem,↓reduceIte]
          rw [idx,List.getElem?_eq_getElem lt,List.getElem_idxOf lt,← x]
      rw [← same] at run
      exact ⟨p,len,fun z => by simpa only [rerun,h] using run z⟩

/-- An execution's oracles: its memory E (the encoding each read is of) and the digests v of those
    encodings at the reads' fresh seeds. -/
abbrev Oracles (n q D : Nat) := (Fin n → Fin q) × (Fin n → Fin D)

/-- What the device has after its t calls. -/
def endState (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (H0 : Fin n × Fin q → Fin D) (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q) (t : Nat)
    (x : Oracles n q D) : Had r (Fin n × Fin q) D :=
  play (ask (held x.1)) (tells x.1) (hashAt x.1 x.2 H0) t ([],[])

/-- A digest for read i that is right though read i's encoding was never hashed at read i: the other
    digests fixed, that holds for at most one value of v i. -/
theorem guessed (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (H0 : Fin n × Fin q → Fin D) (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q)
    (out : Fin N → Had r (Fin n × Fin q) D → Fin n → Fin D) (t : Nat) (E : Fin n → Fin q) (i : Fin n)
    (u v : Fin n → Fin D)
    (missU : (i,E i) ∉ (endState held tells H0 ask t (E,u)).2.map Prod.fst)
    (rightU : out (held E) (endState held tells H0 ask t (E,u)) i = u i)
    (rightV : out (held E) (endState held tells H0 ask t (E,v)) i = v i)
    (off : ∀ j, j ≠ i → u j = v j) : u = v := by
  have patch : hashAt E v H0 = fun y => if y = (i,E i) then v i else hashAt E u H0 y := by
    funext y
    unfold hashAt
    by_cases at_ : y = (i,E i)
    · subst at_; simp
    · by_cases hit : y.2 = E y.1
      · have ne : y.1 ≠ i := fun eq => at_ (Prod.ext eq (by rw [hit,eq]))
        simp [at_,hit,off y.1 ne]
      · simp [at_,hit]
  have same : endState held tells H0 ask t (E,v) = endState held tells H0 ask t (E,u) := by
    unfold endState
    rw [patch]
    exact unasked _ _ _ _ _ t _ missU
  funext j
  by_cases eq : j = i
  · rw [eq,← rightU,← rightV,same]
  · exact off j eq

/-- The device's digest for read i is the right one: H of the encoding read i is of. -/
def digestRight (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (H0 : Fin n × Fin q → Fin D) (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q)
    (out : Fin N → Had r (Fin n × Fin q) D → Fin n → Fin D) (t : Nat) (x : Oracles n q D) (i : Fin n) : Bool :=
  out (held x.1) (endState held tells H0 ask t x) i == x.2 i

theorem high_mono {e : Nat} {p p' : Fin n → Bool} (sub : ∀ i, p i = true → p' i = true)
    (h : high e p = true) : high e p' = true := by
  unfold high at *
  have := List.countP_mono_left (l := List.finRange n) fun i _ => sub i
  simp only [decide_eq_true_eq] at *
  omega

/-- **Right digests need the encodings.** A COUNT over the memories of a family and the D^n sequences
    of digests: a device that holds one of N values and makes t calls, to the memory or to H, makes at
    most T calls to the memory and answers all but e reads with the right digest on at most
    D^n·N·r^T·(t+1)^n·(n·q+1)^e + n·#memories·D^(n−1) executions. The first term counts a device that
    knows the encodings (`advised`), with log2 (t+1) bits a read for the place of its encoding among the
    words hashed; the second is a share n/D: a right digest of an encoding never hashed at its read, one
    digest in D for each read. Idealized: the codec's permutation (the family) and H a random function
    at each read's fresh seed; nothing about the device but its numbers of calls. -/
theorem digests_need_encodings (family : List (Fin n → Fin q)) (unique : family.Nodup)
    (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r) (H0 : Fin n × Fin q → Fin D)
    (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q)
    (out : Fin N → Had r (Fin n × Fin q) D → Fin n → Fin D) (T t e : Nat) (pos : 0 < r) (some : 0 < D) :
    (family.flatMap fun E => (tables n D).map (Prod.mk E)).countP (fun x =>
        decide ((endState held tells H0 ask t x).1.length ≤ T) && high e (digestRight held tells H0 ask out t x)) * D ≤
      (N * (r^T * (t+1)^n) * (n*q+1)^e * D + n * family.length) * D^n := by
  let words (x : Oracles n q D) := (endState held tells H0 ask t x).2.map Prod.fst
  let bad (i : Fin n) (x : Oracles n q D) : Bool :=
    !decide ((i,x.1 i) ∈ words x) && digestRight held tells H0 ask out t x i
  let enc (x : Oracles n q D) : Bool :=
    decide ((endState held tells H0 ask t x).1.length ≤ T) && high e fun i => decide ((i,x.1 i) ∈ words x)
  have guesses : ∀ i : Fin n, (family.flatMap fun E => (tables n D).map (Prod.mk E)).countP (bad i) ≤
      family.length * (D^n / D) := fun i => count_rows _ _ _ _ _ fun E _ => by
    refine (Nat.le_div_iff_mul_le some).mpr ?_
    rw [← length_tables]
    refine fiber _ i fun u v pu pv off => ?_
    simp only [bad,digestRight,Bool.and_eq_true,Bool.not_eq_true',decide_eq_false_iff_not,beq_iff_eq] at pu pv
    exact guessed held tells H0 ask out t E i u v pu.1 pu.2 pv.2 off
  have encodings : (family.flatMap fun E => (tables n D).map (Prod.mk E)).countP enc ≤
      (tables n D).length * (N * (r^T * (t+1)^n) * (n*q+1)^e) := count_cols _ _ _ _ _ fun v _ => by
    match family, unique with
    | [], _ => simp
    | E0 :: rest, unique =>
      let hitOf (E : Fin n → Fin q) (i : Fin n) : Nat := (words (E,v)).idxOf (i,E i)
      let advice (E : Fin n → Fin q) : List (Fin r) × List (Fin (t+1)) :=
        (((endState held tells H0 ask t (E,v)).1 ++
            List.replicate (T - (endState held tells H0 ask t (E,v)).1.length) (⟨0,pos⟩ : Fin r)).take T,
          List.ofFn fun i => (⟨min (hitOf E i) t,by omega⟩ : Fin (t+1)))
      let predict (k : Fin N) (a : List (Fin r) × List (Fin (t+1))) (i : Fin n) : Fin q :=
        match ((rerun (ask k) H0 v (fun j => (a.2[j.val]?.map Fin.val).getD 0) t a.1 ([],[])).2.map
          Prod.fst)[(a.2[i.val]?.map Fin.val).getD 0]? with
        | .some w => w.2
        | .none => E0 i
      have count := (advised (E0 :: rest) unique held advice
        ((lists r T).flatMap fun p => (lists (t+1) n).map (Prod.mk p))
        (fun E => List.mem_flatMap.mpr ⟨_,mem_lists _ (by simp; omega),
          List.mem_map_of_mem (mem_lists _ (by simp))⟩) predict e).1
      rw [length_product,length_lists,length_lists] at count
      refine Nat.le_trans (List.countP_mono_left fun E _ ok => ?_) count
      simp only [enc,Bool.and_eq_true,decide_eq_true_eq] at ok
      refine high_mono (fun i mem => ?_) ok.2
      obtain ⟨p,len,run⟩ := reruns (ask (held E)) (tells E) E v H0 _ t ([],[]) rfl
      obtain ⟨s,pre,short⟩ := grows (ask (held E)) (tells E) (hashAt E v H0) t ([],[])
      have hits : (fun j : Fin n => ((advice E).2[j.val]?.map Fin.val).getD 0) = hitOf E := by
        funext j
        have le : hitOf E j ≤ t := Nat.le_trans List.idxOf_le_length (by
          show ((endState held tells H0 ask t (E,v)).2.map Prod.fst).length ≤ t
          unfold endState; rw [pre]; simpa using short)
        simp [advice,Nat.min_eq_left le]
      have first : (advice E).1 = p ++ List.replicate (T - p.length) ⟨0,pos⟩ := by
        have : p = (endState held tells H0 ask t (E,v)).1 := by simpa [endState] using len
        subst this
        exact List.take_of_length_le (by simp; omega)
      have mem : (i,E i) ∈ words (E,v) := by simpa using mem
      have lt := List.idxOf_lt_length_of_mem mem
      have at_ : (words (E,v))[hitOf E i]? = .some (i,E i) := by
        rw [List.getElem?_eq_getElem lt,List.getElem_idxOf lt]
      have hi : ((advice E).2[i.val]?.map Fin.val).getD 0 = hitOf E i := congrFun hits i
      show (predict (held E) (advice E) i == E i) = true
      simp only [predict,hits,first,hi]
      rw [show rerun (ask (held E)) H0 v (hitOf E) t (p ++ List.replicate (T - p.length) ⟨0,pos⟩) ([],[]) =
        endState held tells H0 ask t (E,v) from run _]
      rw [show ((endState held tells H0 ask t (E,v)).2.map Prod.fst)[hitOf E i]? = .some (i,E i) from at_]
      simp
  have cover : ∀ x, (decide ((endState held tells H0 ask t x).1.length ≤ T) &&
      high e (digestRight held tells H0 ask out t x)) = true → (((List.finRange n).any fun i => bad i x) || enc x) = true := by
    intro x ok
    simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    cases any : (List.finRange n).any fun i => bad i x with
    | true => rfl
    | false =>
      simp only [enc,Bool.false_or,Bool.and_eq_true,decide_eq_true_eq]
      refine ⟨ok.1,high_mono (fun i yes => ?_) ok.2⟩
      have := (List.any_eq_false.mp any) i (List.mem_finRange i)
      simpa [bad,yes] using this
  have guessesAll := count_any bad _ _ guesses (List.finRange n)
  have total := Nat.le_trans (List.countP_mono_left fun x _ => cover x)
    (count_or (fun x => (List.finRange n).any fun i => bad i x) enc
      (family.flatMap fun E => (tables n D).map (Prod.mk E)))
  rw [List.length_finRange] at guessesAll
  rw [length_tables] at encodings
  have div := Nat.div_mul_le_self (D^n) D
  generalize List.countP _ _ = G at total
  generalize List.countP _ _ = A at total guessesAll
  generalize List.countP enc _ = Z at total encodings
  generalize N * (r^T * (t+1)^n) * (n*q+1)^e = C at *
  calc G * D ≤ (n * (family.length * (D^n / D)) + D^n * C) * D :=
        Nat.mul_le_mul_right D (by omega)
    _ = n * family.length * (D^n / D * D) + C * D * D^n := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ n * family.length * D^n + C * D * D^n := Nat.add_le_add_right (Nat.mul_le_mul_left _ div) _
    _ = (C * D + n * family.length) * D^n := by rw [Nat.add_mul,Nat.add_comm]

end Verity.ForcedReads
