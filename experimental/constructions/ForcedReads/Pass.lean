import constructions.ForcedReads.Digest

/-! A pass's digests, with H an idealized random function at each read's fresh seed.

    A pass reads every block once; read i has its own seed, so H at read i is its own random function
    from words to D digests. As in `hashed`, its value at the read's own encoding, v i, varies over the
    D digests in every count here, and its values at all other words, H0, are fixed outside. An
    execution is a memory of the family and a sequence v of n digests. The device makes t calls in the
    pass, adaptively and in any order: calls about the memory, and calls to H at a read and a word. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Ideal
open Verity.PoUS

variable {n q N r D : Nat} {Call : Type}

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

private theorem count_cons {A B C : Type} (f : A → B → C) (P : C → Bool) (b : B) (ys : List B) :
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

private theorem count_le_one {A : Type} (p : A → Bool) : ∀ l : List A, l.Nodup →
    (∀ a b, p a = true → p b = true → a = b) → l.countP p ≤ 1
  | [], _, _ => by simp
  | a :: l, nodup, same => by
    obtain ⟨fresh,nodup⟩ := List.nodup_cons.mp nodup
    have ih := count_le_one p l nodup same
    rw [List.countP_cons]
    cases h : p a with
    | false => simpa using ih
    | true =>
      have none : l.countP p = 0 := List.countP_eq_zero.mpr fun b mb pb =>
        fresh (same a b h (by simpa using pb) ▸ mb)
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
        count_le_one _ _ (List.nodup_finRange D) fun a b pa pb => ?_)) (by simp)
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

/-- H in a pass: at read i and block i's encoding the digest v i, elsewhere H0. -/
def hashAt (E : Fin n → Fin q) (v : Fin n → Fin D) (H0 : Fin n × Fin q → Fin D) (w : Fin n × Fin q) : Fin D :=
  if w.2 = E w.1 then v w.1 else H0 w

theorem grows {W : Type} (ask : Had r W D → Call ⊕ W) (view : Call → Fin r) (H : W → Fin D) :
    ∀ (t : Nat) (g : Had r W D), ∃ s, (play ask view H t g).2 = g.2 ++ s ∧ s.length ≤ t := by
  intro t
  induction t with
  | zero => exact fun g => ⟨[],by simp [play],Nat.le_refl _⟩
  | succ t ih =>
    intro g
    obtain ⟨s,eq,len⟩ := ih (step ask view H g)
    rw [play,eq]
    cases h : ask g with
    | inl x => exact ⟨s,by simp [step,h],by omega⟩
    | inr w => exact ⟨(w,H w) :: s,by simp [step,h],by simp; omega⟩

/-- The calls of a run, in order. -/
def calls {W : Type} (ask : Had r W D → Call ⊕ W) (view : Call → Fin r) (H : W → Fin D) :
    Nat → Had r W D → List (Call ⊕ W)
  | 0, _ => []
  | t+1, g => ask g :: calls ask view H t (step ask view H g)

/-- The memory's answers a run ends with are one for each of its calls to the memory. -/
theorem answers_calls {W : Type} (ask : Had r W D → Call ⊕ W) (view : Call → Fin r) (H : W → Fin D) :
    ∀ (t : Nat) (g : Had r W D),
      (play ask view H t g).1.length = g.1.length + (calls ask view H t g).countP Sum.isLeft := by
  intro t
  induction t with
  | zero => exact fun _ => rfl
  | succ t ih =>
    intro g
    rw [play,ih,calls,List.countP_cons]
    cases h : ask g <;> simp [step,h] <;> omega

/-- H's answer with no memory: block i's encoding is recognized as the `hit i`-th word hashed. -/
def guess (hit : Fin n → Nat) (v : Fin n → Fin D) (H0 : Fin n × Fin q → Fin D)
    (g : Had r (Fin n × Fin q) D) (w : Fin n × Fin q) : Fin D :=
  if (g.2.map Prod.fst ++ [w])[hit w.1]? = some w then v w.1 else H0 w

/-- The pass run with no memory: the memory's answers are read from a list. -/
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

/-- The run of a pass is its run with no memory, on the memory's answers and, for each block, the place
    of its encoding among the words hashed. -/
theorem reruns (ask : Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q) (view : Call → Fin r)
    (E : Fin n → Fin q) (v : Fin n → Fin D) (H0 : Fin n × Fin q → Fin D) (F : Had r (Fin n × Fin q) D) :
    ∀ (t : Nat) (g : Had r (Fin n × Fin q) D), play ask view (hashAt E v H0) t g = F →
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
      exact ⟨view x :: p,by simpa using len,fun z => by simpa only [rerun,h,List.cons_append] using run z⟩
    | inr w =>
      obtain ⟨s,pre,_⟩ := grows ask view (hashAt E v H0) t (step ask view (hashAt E v H0) g)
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

/-- An execution of a pass: a memory and the digests of the blocks' encodings at their reads' seeds. -/
abbrev Pass (n q D : Nat) := (Fin n → Fin q) × (Fin n → Fin D)

/-- What the device has when the pass ends. -/
def final (seen : (Fin n → Fin q) → Fin N) (view : (Fin n → Fin q) → Call → Fin r)
    (H0 : Fin n × Fin q → Fin D) (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q) (t : Nat)
    (x : Pass n q D) : Had r (Fin n × Fin q) D :=
  play (ask (seen x.1)) (view x.1) (hashAt x.1 x.2 H0) t ([],[])

/-- A digest of block i that is right though block i's encoding was never hashed at read i: the other
    digests fixed, that holds for at most one value of v i. -/
theorem guessed (seen : (Fin n → Fin q) → Fin N) (view : (Fin n → Fin q) → Call → Fin r)
    (H0 : Fin n × Fin q → Fin D) (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q)
    (out : Fin N → Had r (Fin n × Fin q) D → Fin n → Fin D) (t : Nat) (E : Fin n → Fin q) (i : Fin n)
    (u v : Fin n → Fin D)
    (missU : (i,E i) ∉ (final seen view H0 ask t (E,u)).2.map Prod.fst)
    (rightU : out (seen E) (final seen view H0 ask t (E,u)) i = u i)
    (rightV : out (seen E) (final seen view H0 ask t (E,v)) i = v i)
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
  have same : final seen view H0 ask t (E,v) = final seen view H0 ask t (E,u) := by
    unfold final
    rw [patch]
    exact unasked _ _ _ _ _ t _ missU
  funext j
  by_cases eq : j = i
  · rw [eq,← rightU,← rightV,same]
  · exact off j eq

/-- The device answers read i with the digest of block i's encoding. -/
def right (seen : (Fin n → Fin q) → Fin N) (view : (Fin n → Fin q) → Call → Fin r)
    (H0 : Fin n × Fin q → Fin D) (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q)
    (out : Fin N → Had r (Fin n × Fin q) D → Fin n → Fin D) (t : Nat) (x : Pass n q D) (i : Fin n) : Bool :=
  out (seen x.1) (final seen view H0 ask t x) i == x.2 i

theorem high_mono {e : Nat} {p p' : Fin n → Bool} (sub : ∀ i, p i = true → p' i = true)
    (h : high e p = true) : high e p' = true := by
  unfold high at *
  have := List.countP_mono_left (l := List.finRange n) fun i _ => sub i
  simp only [decide_eq_true_eq] at *
  omega

/-- **A pass's digests are its encodings.** Over the memories of a family and the D^n sequences of
    digests: a device that retains one of N values and makes t calls in the pass, to the memory or to H,
    makes at most T calls to the memory and answers all but e reads with the right digest on at most
    D^n·N·r^T·(t+1)^n·(n·q+1)^e + n·#memories·D^(n−1) executions. The first term is `pass`'s count for
    a device that answers with the encodings, with log2 (t+1) more bits a block (the place of the
    block's encoding among the words hashed); the second is a share n/D: a right digest of an encoding
    never hashed at its read, one digest in D for each read. A count over executions. Hypotheses: the
    idealized permutation (the family) and the idealized random function H at each read's fresh seed;
    nothing about the device but its numbers of calls. -/
theorem pass_hashed (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    (seen : (Fin n → Fin q) → Fin N) (view : (Fin n → Fin q) → Call → Fin r) (H0 : Fin n × Fin q → Fin D)
    (ask : Fin N → Had r (Fin n × Fin q) D → Call ⊕ Fin n × Fin q)
    (out : Fin N → Had r (Fin n × Fin q) D → Fin n → Fin D) (T t e : Nat) (pos : 0 < r) (some : 0 < D) :
    (stores.flatMap fun E => (tables n D).map (Prod.mk E)).countP (fun x =>
        decide ((final seen view H0 ask t x).1.length ≤ T) && high e (right seen view H0 ask out t x)) * D ≤
      (N * (r^T * (t+1)^n) * (n*q+1)^e * D + n * stores.length) * D^n := by
  let words (x : Pass n q D) := (final seen view H0 ask t x).2.map Prod.fst
  let bad (i : Fin n) (x : Pass n q D) : Bool :=
    !decide ((i,x.1 i) ∈ words x) && right seen view H0 ask out t x i
  let enc (x : Pass n q D) : Bool :=
    decide ((final seen view H0 ask t x).1.length ≤ T) && high e fun i => decide ((i,x.1 i) ∈ words x)
  have guesses : ∀ i : Fin n, (stores.flatMap fun E => (tables n D).map (Prod.mk E)).countP (bad i) ≤
      stores.length * (D^n / D) := fun i => count_rows _ _ _ _ _ fun E _ => by
    refine (Nat.le_div_iff_mul_le some).mpr ?_
    rw [← length_tables]
    refine fiber _ i fun u v pu pv off => ?_
    simp only [bad,right,Bool.and_eq_true,Bool.not_eq_true',decide_eq_false_iff_not,beq_iff_eq] at pu pv
    exact guessed seen view H0 ask out t E i u v pu.1 pu.2 pv.2 off
  have encodings : (stores.flatMap fun E => (tables n D).map (Prod.mk E)).countP enc ≤
      (tables n D).length * (N * (r^T * (t+1)^n) * (n*q+1)^e) := count_cols _ _ _ _ _ fun v _ => by
    match stores, unique with
    | [], _ => simp
    | E0 :: rest, unique =>
      let hitOf (E : Fin n → Fin q) (i : Fin n) : Nat := (words (E,v)).idxOf (i,E i)
      let advice (E : Fin n → Fin q) : List (Fin r) × List (Fin (t+1)) :=
        (((final seen view H0 ask t (E,v)).1 ++
            List.replicate (T - (final seen view H0 ask t (E,v)).1.length) (⟨0,pos⟩ : Fin r)).take T,
          List.ofFn fun i => (⟨min (hitOf E i) t,by omega⟩ : Fin (t+1)))
      let predict (k : Fin N) (a : List (Fin r) × List (Fin (t+1))) (i : Fin n) : Fin q :=
        match ((rerun (ask k) H0 v (fun j => (a.2[j.val]?.map Fin.val).getD 0) t a.1 ([],[])).2.map
          Prod.fst)[(a.2[i.val]?.map Fin.val).getD 0]? with
        | .some w => w.2
        | .none => E0 i
      have count := (advised (E0 :: rest) unique seen advice
        ((lists r T).flatMap fun p => (lists (t+1) n).map (Prod.mk p))
        (fun E => List.mem_flatMap.mpr ⟨_,mem_lists _ (by simp; omega),
          List.mem_map_of_mem (mem_lists _ (by simp))⟩) predict e).1
      rw [length_product,length_lists,length_lists] at count
      refine Nat.le_trans (List.countP_mono_left fun E _ ok => ?_) count
      simp only [enc,Bool.and_eq_true,decide_eq_true_eq] at ok
      refine high_mono (fun i mem => ?_) ok.2
      obtain ⟨p,len,run⟩ := reruns (ask (seen E)) (view E) E v H0 _ t ([],[]) rfl
      obtain ⟨s,pre,short⟩ := grows (ask (seen E)) (view E) (hashAt E v H0) t ([],[])
      have hits : (fun j : Fin n => ((advice E).2[j.val]?.map Fin.val).getD 0) = hitOf E := by
        funext j
        have le : hitOf E j ≤ t := Nat.le_trans List.idxOf_le_length (by
          show ((final seen view H0 ask t (E,v)).2.map Prod.fst).length ≤ t
          unfold final; rw [pre]; simpa using short)
        simp [advice,Nat.min_eq_left le]
      have first : (advice E).1 = p ++ List.replicate (T - p.length) ⟨0,pos⟩ := by
        have : p = (final seen view H0 ask t (E,v)).1 := by simpa [final] using len
        subst this
        exact List.take_of_length_le (by simp; omega)
      have mem : (i,E i) ∈ words (E,v) := by simpa using mem
      have lt := List.idxOf_lt_length_of_mem mem
      have at_ : (words (E,v))[hitOf E i]? = .some (i,E i) := by
        rw [List.getElem?_eq_getElem lt,List.getElem_idxOf lt]
      have hi : ((advice E).2[i.val]?.map Fin.val).getD 0 = hitOf E i := congrFun hits i
      show (predict (seen E) (advice E) i == E i) = true
      simp only [predict,hits,first,hi]
      rw [show rerun (ask (seen E)) H0 v (hitOf E) t (p ++ List.replicate (T - p.length) ⟨0,pos⟩) ([],[]) =
        final seen view H0 ask t (E,v) from run _]
      rw [show ((final seen view H0 ask t (E,v)).2.map Prod.fst)[hitOf E i]? = .some (i,E i) from at_]
      simp
  have cover : ∀ x, (decide ((final seen view H0 ask t x).1.length ≤ T) &&
      high e (right seen view H0 ask out t x)) = true → (((List.finRange n).any fun i => bad i x) || enc x) = true := by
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
      (stores.flatMap fun E => (tables n D).map (Prod.mk E)))
  rw [List.length_finRange] at guessesAll
  rw [length_tables] at encodings
  have div := Nat.div_mul_le_self (D^n) D
  generalize List.countP _ _ = G at total
  generalize List.countP _ _ = A at total guessesAll
  generalize List.countP enc _ = Z at total encodings
  generalize N * (r^T * (t+1)^n) * (n*q+1)^e = C at *
  calc G * D ≤ (n * (stores.length * (D^n / D)) + D^n * C) * D :=
        Nat.mul_le_mul_right D (by omega)
    _ = n * stores.length * (D^n / D * D) + C * D * D^n := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ n * stores.length * D^n + C * D * D^n := Nat.add_le_add_right (Nat.mul_le_mul_left _ div) _
    _ = (C * D + n * stores.length) * D^n := by rw [Nat.add_mul,Nat.add_comm]

end Verity.ForcedReads.Ideal
