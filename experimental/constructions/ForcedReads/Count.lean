import constructions.ForcedReads.Codec
import security.Proofs.Accounting.Space
import security.Proofs.Finite

/-! The counting: sequences and their products, and the family of encoded memories.

    The codec's permutation is idealized: for each key, Encode(key, ·) is a uniformly random
    permutation of the q words, so under distinct keys the encodings are independent uniform words and
    the encoded memory is uniform over a whole family of sequences of words (`Whole`). With it: Core's
    count of the memories a held value predicts, and what stacking does to the family. Every theorem
    is a COUNT over executions. -/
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

theorem count_mem_le {A : Type} [DecidableEq A] (l : List A) (nodup : l.Nodup) : ∀ C : List A,
    l.countP (fun a => decide (a ∈ C)) ≤ C.length
  | [] => by simp
  | c :: C => by
    have ih := count_mem_le l nodup C
    have one : l.countP (fun a => a == c) ≤ 1 := count_le_one _ l nodup fun a _ b _ pa pb => by
      rw [beq_iff_eq.mp pa,beq_iff_eq.mp pb]
    have := count_or (fun a => a == c) (fun a => decide (a ∈ C)) l
    refine Nat.le_trans (List.countP_mono_left fun a _ h => ?_) (Nat.le_trans this (by simp; omega))
    simpa using h

/-- **One coordinate, few values.** An event that, the other coordinates fixed, holds for at most t
    values of coordinate i holds for at most a share t/D of the sequences. -/
theorem fiber_many : ∀ {n : Nat} (P : (Fin n → Fin D) → Bool) (i : Fin n) (t : Nat),
    (∀ u : Fin n → Fin D, ∃ C : List (Fin D), C.length ≤ t ∧ ∀ v, P v = true → (∀ j, j ≠ i → u j = v j) → v i ∈ C) →
    (tables n D).countP P * D ≤ t * (tables n D).length
  | 0, _, i, _, _ => i.elim0
  | n+1, P, i, t, few => by
    rw [tables,length_product,List.length_finRange]
    cases i using Fin.cases with
    | zero =>
      have rows := count_rows (fun (v : Fin n → Fin D) (a : Fin D) => (Fin.cases a v : Fin (n+1) → Fin D)) P
        (List.finRange D) t (tables n D) fun v _ => by
          by_cases some : Nonempty (Fin D)
          rotate_left
          · rw [List.countP_eq_zero.mpr fun a _ => absurd ⟨a⟩ some]; exact Nat.zero_le _
          obtain ⟨a0⟩ := some
          obtain ⟨C,len,all⟩ := few (Fin.cases a0 v)
          refine Nat.le_trans (List.countP_mono_left fun a _ pa => ?_)
            (Nat.le_trans (count_mem_le _ (List.nodup_finRange _) C) len)
          have := all _ pa fun j ne => by cases j using Fin.cases <;> simp at ne ⊢
          simpa using this
      calc _ ≤ (tables n D).length * t * D := Nat.mul_le_mul_right D rows
        _ = _ := by ac_rfl
    | succ i =>
      have cols := count_cols (fun (v : Fin n → Fin D) (a : Fin D) => (Fin.cases a v : Fin (n+1) → Fin D)) P
        (tables n D) (t * (tables n D).length / D) (List.finRange D) fun a _ => by
          refine (Nat.le_div_iff_mul_le a.pos).mpr (fiber_many (fun v => P (Fin.cases a v)) i t fun u => ?_)
          obtain ⟨C,len,all⟩ := few (Fin.cases a u)
          refine ⟨C,len,fun v pv off => ?_⟩
          have := all _ pv fun j ne => by
            cases j using Fin.cases with
            | zero => rfl
            | succ j => exact off j fun eq => ne (congrArg Fin.succ eq)
          simpa using this
      rw [List.length_finRange] at cols
      calc _ ≤ D * (t * (tables n D).length / D) * D := Nat.mul_le_mul_right D cols
        _ ≤ t * (tables n D).length * D := Nat.mul_le_mul_right D (Nat.mul_div_le ..)
        _ = _ := by ac_rfl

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
/-! The family is whole: words fixed at some slots leave every word at the others. -/

/-- A memory agrees with words fixed at some of the slots. -/
def agrees (known : Fin n → Option (Fin q)) (M : Fin n → Fin q) : Bool :=
  (List.finRange n).all fun s => match known s with
    | some w => w == M s
    | none => true

/-- The number of slots at which a word is fixed. -/
def defined (known : Fin n → Option (Fin q)) : Nat := (List.finRange n).countP fun s => (known s).isSome

/-- **A family whole on some slots** (`credit`): the memories that agree with words fixed at m of
    those slots are at most a share q^-m of the family. The idealized codec: under each of those keys
    the encoding of a block's data is a uniform word, independent of the other slots' words
    (`whole_tables`, `whole_fixed`). -/
def Whole (credit : Fin n → Bool) (family : List (Fin n → Fin q)) : Prop :=
  ∀ known, (∀ s, credit s = false → known s = none) → family.countP (agrees known) * q^(defined known) ≤ family.length

theorem count_product {A B C : Type} (f : A → B → C) (P : C → Bool) (p : A → Bool) (p' : B → Bool)
    (ys : List B) (both : ∀ a b, P (f a b) = (p a && p' b)) : ∀ xs : List A,
    (xs.flatMap fun a => ys.map (f a)).countP P = xs.countP p * ys.countP p' := by
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih =>
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.countP_cons,Function.comp_def,both,ih]
    cases p a <;> simp [Nat.add_mul,Nat.add_comm]

/-- The sequences of n words that agree with words fixed at m slots are a share q^-m of all. -/
theorem count_agrees : ∀ (n q : Nat) (known : Fin n → Option (Fin q)),
    (tables n q).countP (agrees known) * q^(defined known) = q^n
  | 0, q, known => by simp [tables,defined,agrees]
  | n+1, q, known => by
    have ih := count_agrees n q fun s => known s.succ
    have count := count_product (fun (v : Fin n → Fin q) (a : Fin q) => (Fin.cases a v : Fin (n+1) → Fin q))
      (agrees known) (agrees fun s => known s.succ)
      (fun a => match known 0 with
        | some w => w == a
        | none => true) (List.finRange q)
      (fun v a => by simp [agrees,List.finRange_succ,List.all_map,Function.comp_def,Bool.and_comm]) (tables n q)
    have parts : defined known = (if (known 0).isSome then 1 else 0) + defined fun s => known s.succ := by
      simp only [defined,List.finRange_succ,List.countP_cons,List.countP_map,Function.comp_def]
      omega
    rw [tables,count,parts]
    cases h : known 0 with
    | none =>
      simp only [Option.isSome_none,Bool.false_eq_true,↓reduceIte,Nat.zero_add,List.countP_true,List.length_finRange]
      rw [Nat.pow_succ,← ih]; ac_rfl
    | some w =>
      have one : (List.finRange q).countP (fun a => w == a) = 1 :=
        Nat.le_antisymm (count_le_one _ _ (List.nodup_finRange q) fun a _ b _ pa pb => by
          rw [← beq_iff_eq.mp pa,← beq_iff_eq.mp pb])
          (List.countP_pos_iff.mpr ⟨w,List.mem_finRange w,by simp⟩)
      simp only [Option.isSome_some,↓reduceIte,Nat.pow_add,Nat.pow_one,one]
      rw [Nat.mul_one,← ih]; ac_rfl

/-- **Every sequence of n words is a family whole on every slot.** -/
theorem whole_tables (n q : Nat) (credit : Fin n → Bool) : Whole credit (tables n q) := fun known _ => by
  rw [count_agrees,length_tables]; exact Nat.le_refl _

private theorem count_parts {A : Type} (p p1 p2 : A → Bool) (or : ∀ a, p a = (p1 a || p2 a))
    (not : ∀ a, p1 a = true → p2 a = false) : ∀ l : List A, l.countP p = l.countP p1 + l.countP p2
  | [] => rfl
  | a :: l => by
    have ih := count_parts p p1 p2 or not l
    have := not a
    simp only [List.countP_cons,or a,ih]
    cases h1 : p1 a <;> cases h2 : p2 a <;> simp_all <;> omega

/-- **The words off some slots fixed, the family is whole on those slots.** The sequences of n words
    that hold the words ω at the slots not credited are a family whole on the credited slots: the
    count given every word that is not credited. -/
theorem whole_fixed (n q : Nat) (credit : Fin n → Bool) (ω : Fin n → Fin q) :
    Whole credit ((tables n q).filter fun M => agrees (fun s => if credit s then none else some (ω s)) M) := by
  intro known off
  let fixed : Fin n → Option (Fin q) := fun s => if credit s then none else some (ω s)
  let both : Fin n → Option (Fin q) := fun s => if credit s then known s else some (ω s)
  have sub : ((tables n q).filter (agrees fixed)).countP (agrees known) ≤ (tables n q).countP (agrees both) := by
    rw [List.countP_filter]
    refine List.countP_mono_left fun M _ ok => ?_
    simp only [Bool.and_eq_true,agrees,List.all_eq_true] at ok ⊢
    intro s ms
    have a := ok.1 s ms
    have b := ok.2 s ms
    simp only [both,fixed] at b ⊢
    cases hc : credit s
    · simpa [hc] using b
    · simpa [hc] using a
  have sum : defined both = defined known + defined fixed := by
    refine count_parts _ _ _ (fun s => ?_) (fun s h => ?_) _
    · simp only [both,fixed]; cases hc : credit s <;> simp [off s,hc]
    · simp only [fixed]; cases hc : credit s
      · rw [off s hc] at h; cases h
      · simp
  have qpos : 0 < q^(defined fixed) := by
    rcases Nat.eq_zero_or_pos q with rfl | qp
    · have : defined fixed = 0 := List.countP_eq_zero.mpr fun s _ => (ω s).elim0
      rw [this]; exact Nat.one_pos
    · exact Nat.pow_pos qp
  have one := count_agrees n q both
  have two := count_agrees n q fixed
  show _ ≤ ((tables n q).filter (agrees fixed)).length
  rw [← List.countP_eq_length_filter]
  refine Nat.le_of_mul_le_mul_right ?_ qpos
  calc ((tables n q).filter (agrees fixed)).countP (agrees known) * q^(defined known) * q^(defined fixed)
      ≤ (tables n q).countP (agrees both) * q^(defined both) := by
        rw [sum,Nat.pow_add,Nat.mul_assoc]; exact Nat.mul_le_mul_right _ sub
    _ = (tables n q).countP (agrees fixed) * q^(defined fixed) := by rw [one,two]

/-- The memories of that family hold the words ω at the slots not credited. -/
theorem fixed_off_credit {credit : Fin n → Bool} {ω M : Fin n → Fin q}
    (mem : M ∈ (tables n q).filter fun M => agrees (fun s => if credit s then none else some (ω s)) M)
    (s : Fin n) (off : credit s = false) : M s = ω s := by
  have := List.all_eq_true.mp (List.mem_filter.mp mem).2 s (List.mem_finRange s)
  simp only [off,Bool.false_eq_true,↓reduceIte,beq_iff_eq] at this
  exact this.symm

/-- A slot is counted for a read only once: the slots that a failing read names are at most the
    failing reads. -/
theorem count_image {A B : Type} [DecidableEq B] (f : A → B) (bad : A → Bool) (m : List B) (nodup : m.Nodup) :
    ∀ l : List A, m.countP (fun s => l.any fun i => f i == s && bad i) ≤ l.countP bad
  | [] => by simp
  | i :: l => by
    have ih := count_image f bad m nodup l
    have one : m.countP (fun s => f i == s) ≤ 1 := count_le_one _ m nodup fun a _ b _ pa pb => by
      rw [← beq_iff_eq.mp pa,← beq_iff_eq.mp pb]
    have := count_or (fun s => f i == s && bad i) (fun s => l.any fun i => f i == s && bad i) m
    simp only [List.any_cons,List.countP_cons]
    cases h : bad i <;> simp [h] at this ⊢ <;> omega

end Verity.ForcedReads
