import constructions.ForcedReads.Codec
import security.Proofs.Accounting.Space
import constructions.Common.Count

/-! The counting: sequences and their products, and the family of encoded memories.

    The codec's permutation is idealized: for each key, Encode(key, ·) is a uniformly random
    permutation of the q words, so under distinct keys the encodings are independent uniform words and
    the encoded memory is uniform over a whole family of sequences of words (`Whole`). With it: Core's
    count of the memories a held value predicts. Every theorem
    is a COUNT over executions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.Accounting Verity.PoUS

variable {n q N r D : Nat} {Call W : Type}

/-! Counting. -/

/-- Every sequence of T symbols out of r is `seqs (List.finRange r) T`. -/
theorem length_lists (r T : Nat) : (seqs (List.finRange r) T).length = r^T := by rw [length_seqs,List.length_finRange]

theorem mem_lists {T : Nat} (l : List (Fin r)) (len : l.length = T) : l ∈ seqs (List.finRange r) T :=
  (mem_seqs _).mpr ⟨len,fun a _ => List.mem_finRange a⟩

theorem count_le_one {A : Type} (p : A → Bool) (l : List A) (nodup : l.Nodup)
    (same : ∀ a ∈ l, ∀ b ∈ l, p a = true → p b = true → a = b) : l.countP p ≤ 1 := by
  rw [List.countP_eq_length_filter]
  match h : l.filter p with
  | [] | [_] => simp
  | a :: b :: _ =>
    have ma := List.mem_filter.mp (h ▸ List.mem_cons_self : a ∈ l.filter p)
    have mb := List.mem_filter.mp (h ▸ List.mem_cons_of_mem _ List.mem_cons_self : b ∈ l.filter p)
    have := h ▸ nodup.filter p
    simp [same a ma.1 b mb.1 ma.2 mb.2] at this

/-- Core's `hits.split`, of a Bool test. -/
theorem count_or {A : Type} (p p' : A → Bool) (l : List A) :
    l.countP (fun x => p x || p' x) ≤ l.countP p + l.countP p' := by
  simpa [hits] using hits.split l (a := fun x => (p x || p' x) = true) (b := (p · = true)) (c := (p' · = true)) (by simp)

/-- Common's `hits_disjoint`, of a Bool test. -/
theorem count_or_disj {A : Type} (p q : A → Bool) (l : List A) (dis : ∀ a, p a = true → q a = false) :
    l.countP (fun a => p a || q a) = l.countP p + l.countP q := by
  simpa [hits] using hits_disjoint l (p · = true) (q · = true) fun a _ h => by simp [dis a h]

/-! Shares: a count at most c/D, stated as the count times D at most c. -/

theorem count_any {A I : Type} (bad : I → A → Bool) (runs : List A) {c D : Nat}
    (each : ∀ i, runs.countP (bad i) * D ≤ c) : ∀ l : List I, runs.countP (fun x => l.any fun i => bad i x) * D ≤ l.length * c
  | [] => by simp
  | i :: l => by
    have := Nat.mul_le_mul_right D (count_or (bad i) (fun x => l.any fun i => bad i x) runs)
    have := count_any bad runs each l
    have := each i
    simp only [List.any_cons,List.length_cons,Nat.succ_mul,Nat.add_mul] at *; omega

theorem share_flatMap {A C : Type} (f : A → List C) (p : C → Bool) {c D : Nat} : ∀ xs : List A,
    (∀ a ∈ xs, (f a).countP p * D ≤ c) → (xs.flatMap f).countP p * D ≤ xs.length * c
  | [], _ => by simp
  | a :: xs, each => by
    have := each a List.mem_cons_self
    have := share_flatMap f p xs fun a m => each a (List.mem_cons_of_mem _ m)
    simp only [List.flatMap_cons,List.countP_append,List.length_cons,Nat.succ_mul,Nat.add_mul]; omega

theorem share_rows {A B C : Type} (f : A → B → C) (p : C → Bool) (ys : List B) {c D : Nat} (xs : List A)
    (each : ∀ a ∈ xs, ys.countP (fun b => p (f a b)) * D ≤ c) : (xs.flatMap fun a => ys.map (f a)).countP p * D ≤ xs.length * c :=
  share_flatMap _ p xs fun a m => by rw [List.countP_map]; exact each a m

theorem share_cols {A B C : Type} (f : A → B → C) (p : C → Bool) (xs : List A) {c D : Nat} (ys : List B)
    (each : ∀ b ∈ ys, xs.countP (fun a => p (f a b)) * D ≤ c) : (xs.flatMap fun a => ys.map (f a)).countP p * D ≤ ys.length * c := by
  simp only [List.map_eq_flatMap]
  rw [count_swap fun a b => [f a b]]
  exact share_flatMap _ p ys fun b m => by rw [← List.map_eq_flatMap,List.countP_map]; exact each b m

/-- Two shares, of events that cover a third. -/
theorem share_or {G G1 G2 D D' a a' W : Nat} (total : G ≤ G1 + G2) (one : G1 * D ≤ a * W) (two : G2 * D' ≤ a' * W) :
    G * (D * D') ≤ (a' * D + a * D') * W :=
  calc G * (D * D') ≤ (G1 + G2) * (D * D') := Nat.mul_le_mul_right _ total
    _ = G2 * D' * D + G1 * D * D' := by rw [Nat.add_mul,Nat.add_comm]; congr 1 <;> ac_rfl
    _ ≤ a' * W * D + a * W * D' := Nat.add_le_add (Nat.mul_le_mul_right _ two) (Nat.mul_le_mul_right _ one)
    _ = _ := by rw [Nat.add_mul]; congr 1 <;> ac_rfl

/-- The members of a sequence, counted once each, are at most its length. -/
theorem count_mem_le {A : Type} [DecidableEq A] (l : List A) (nodup : l.Nodup) (C : List A) :
    l.countP (fun a => decide (a ∈ C)) ≤ C.length := by
  rw [List.countP_eq_length_filter]
  exact List.Nodup.length_le_of_subset (nodup.filter _) fun a h => by simpa using (List.mem_filter.mp h).2

/-- **One coordinate.** An event that, the other coordinates fixed, holds for at most t values of
    coordinate i holds for at most a share t/D of the sequences. -/
theorem fiber {t : Nat} : ∀ {n : Nat} (P : (Fin n → Fin D) → Bool) (i : Fin n),
    (∀ u : Fin n → Fin D, ∃ C : List (Fin D), C.length ≤ t ∧ ∀ v, P v = true → (∀ j, j ≠ i → u j = v j) → v i ∈ C) →
    (tables n D).countP P * D ≤ t * (tables n D).length
  | 0, _, i, _ => i.elim0
  | n+1, P, i, few => by
    rw [tables,length_product,List.length_finRange]
    cases i using Fin.cases with
    | zero =>
      refine Nat.le_trans (share_rows _ P (List.finRange D) (tables n D) (c := t * D) fun v _ => ?_)
        (Nat.le_of_eq (by ac_rfl))
      rcases Nat.eq_zero_or_pos D with rfl | pos
      · simp
      obtain ⟨C,len,all⟩ := few (Fin.cases ⟨0,pos⟩ v)
      refine Nat.mul_le_mul_right _ (Nat.le_trans (List.countP_mono_left fun a _ pa => ?_)
        (Nat.le_trans (count_mem_le _ (List.nodup_finRange _) C) len))
      simpa using all _ pa fun j ne => by cases j using Fin.cases <;> simp at ne ⊢
    | succ i =>
      refine Nat.le_trans (share_cols _ P (tables n D) (List.finRange D) (c := t * (tables n D).length) fun a _ =>
        fiber (fun v => P (Fin.cases a v)) i fun u => ?_) (Nat.le_of_eq (by rw [List.length_finRange]; ac_rfl))
      obtain ⟨C,len,all⟩ := few (Fin.cases a u)
      refine ⟨C,len,fun v pv off => ?_⟩
      simpa using all _ pv fun j ne => by
        cases j using Fin.cases with
        | zero => rfl
        | succ j => exact off j fun eq => ne (congrArg Fin.succ eq)

/-- **Some coordinate, few values.** `fiber_many` for an event of any of the n coordinates: at most n times the share. -/
theorem fiber_any {n : Nat} (P : Fin n → (Fin n → Fin D) → Bool) (t : Nat)
    (few : ∀ i (u : Fin n → Fin D), ∃ C : List (Fin D), C.length ≤ t ∧
      ∀ v, P i v = true → (∀ j, j ≠ i → u j = v j) → v i ∈ C) :
    (tables n D).countP (fun v => (List.finRange n).any fun i => P i v) * D ≤ n * t * (tables n D).length := by
  simpa [Nat.mul_assoc] using count_any P (tables n D) (fun i => fiber (P i) i (few i)) (List.finRange n)

/-! The family of memories, and Core's count of the memories a held value predicts. -/

/-- Every read: a memory of the family and an address. -/
def everyRead (family : List (Fin n → Fin q)) : List ((Fin n → Fin q) × Fin n) :=
  product family (List.finRange n)

theorem count_reads (family : List (Fin n → Fin q)) (P : (Fin n → Fin q) → Fin n → Bool) :
    (product (family.map fun E => (E,())) (List.finRange n)).countP
      (fun t => P t.1.1 t.2) = (everyRead family).countP (fun t => P t.1 t.2) := by
  induction family with
  | nil => rfl
  | cons E family ih =>
    simp only [everyRead,product,List.map_cons,List.flatMap_cons,List.countP_append,List.countP_map] at ih ⊢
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
  change (product _ _).countP _ ≤ _ at two
  rw [count_reads family (fun E i => predict (held E) (advice E) i == E i),List.length_map] at two
  rw [List.countP_map] at one
  exact ⟨one,two⟩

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
    refine Eq.trans (List.countP_congr fun s _ => ?_) (count_or_disj _ _ _ fun s h => ?_)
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

/-- A slot is counted for a read only once: the slots that a failing read names are at most the
    failing reads. -/
theorem count_image {A B : Type} [DecidableEq B] (f : A → B) (bad : A → Bool) (m : List B) (nodup : m.Nodup) (l : List A) :
    m.countP (fun s => l.any fun i => f i == s && bad i) ≤ l.countP bad := by
  refine Nat.le_trans (List.countP_mono_left fun s _ h => ?_) (Nat.le_trans (count_mem_le m nodup ((l.filter bad).map f))
    (by rw [List.length_map,List.countP_eq_length_filter]; exact Nat.le_refl _))
  simpa [and_comm,and_left_comm,and_assoc] using h

end Constructions.ForcedReads
