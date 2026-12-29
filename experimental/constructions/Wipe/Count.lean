import constructions.Wipe.Device

/-! The erasure count: over prior contents, reads and tables of labels, the executions in which a
    server answers every read and keeps its prior content. Each splits into sampling, reads that all
    land among few labels, and compression, many labels answered at one read. A COUNT. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Verity.Accounting Rounds

/-- Every sequence of n symbols of xs. -/
def seqs {α : Type} (xs : List α) : Nat → List (List α)
  | 0 => [[]]
  | n+1 => xs.flatMap fun a => (seqs xs n).map (a :: ·)

/-- Every subsequence. -/
def subs {α : Type} : List α → List (List α)
  | [] => [[]]
  | a :: l => subs l ++ (subs l).map (a :: ·)

section lists
variable {α β γ : Type}

theorem length_product (f : α → β → γ) (ys : List β) :
    ∀ xs : List α, (xs.flatMap fun a => ys.map (f a)).length = xs.length * ys.length := by
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih => simp [ih,Nat.succ_mul,Nat.add_comm]

theorem length_seqs (xs : List α) : ∀ n, (seqs xs n).length = xs.length^n
  | 0 => rfl
  | n+1 => by rw [seqs,length_product,length_seqs xs n,Nat.pow_succ,Nat.mul_comm]

theorem mem_seqs (xs : List α) : ∀ (n : Nat) (l : List α), l ∈ seqs xs n ↔ l.length = n ∧ ∀ a ∈ l, a ∈ xs
  | 0, l => by cases l <;> simp [seqs]
  | n+1, l => by cases l <;> simp [seqs,mem_seqs xs n] <;> grind

theorem nodup_product (f : α → β → γ) (inj : ∀ a b a' b', f a b = f a' b' → a = a' ∧ b = b') (ys : List β)
    (hy : ys.Nodup) (xs : List α) (hx : xs.Nodup) : (xs.flatMap fun a => ys.map (f a)).Nodup := by
  refine List.pairwise_flatMap.mpr ⟨fun a _ => hy.map _ fun b b' ne eq => ne (inj _ _ _ _ eq).2,
    hx.imp fun {a a'} ne u mu v mv eq => ?_⟩
  obtain ⟨b,_,rfl⟩ := List.mem_map.mp mu
  obtain ⟨b',_,rfl⟩ := List.mem_map.mp mv
  exact ne (inj _ _ _ _ eq).1

theorem nodup_seqs (xs : List α) (hx : xs.Nodup) : ∀ n, (seqs xs n).Nodup
  | 0 => by simp [seqs]
  | n+1 => nodup_product (· :: ·) (fun _ _ _ _ e => by simpa using e) _ (nodup_seqs xs hx n) _ hx

theorem length_subs : ∀ l : List α, (subs l).length = 2^l.length
  | [] => rfl
  | a :: l => by simp [subs,length_subs l,Nat.pow_succ]; omega

theorem mem_subs : ∀ {l s : List α}, s ∈ subs l ↔ s.Sublist l
  | [], s => by simp [subs]
  | a :: l, s => by
    rw [subs,List.mem_append,List.mem_map]
    constructor
    · rintro (h | ⟨t,h,rfl⟩)
      · exact (mem_subs.mp h).cons _
      · exact (mem_subs.mp h).cons_cons _
    · intro h
      cases h with
      | cons _ h => exact .inl (mem_subs.mpr h)
      | cons_cons _ h => exact .inr ⟨_,mem_subs.mpr h,rfl⟩

/-- Few subsequences are of one length: at most half of them. -/
theorem subs_of_length : ∀ (l : List α) (m : Nat), 0 < l.length →
    ((subs l).filter fun s => s.length == m).length ≤ 2^(l.length - 1)
  | a :: l, m, _ => by
    rw [subs,← List.countP_eq_length_filter,List.countP_append,List.countP_map,List.length_cons,Nat.add_sub_cancel,
      ← length_subs l]
    have apart : ∀ xs : List (List α), xs.countP (fun s => s.length == m) +
        xs.countP ((fun s => s.length == m) ∘ (a :: ·)) ≤ xs.length := by
      intro xs
      induction xs with
      | nil => simp
      | cons s xs ih =>
        simp only [List.countP_cons,List.length_cons,Function.comp_def,beq_iff_eq] at ih ⊢
        split <;> split <;> omega
    exact apart _

end lists

/-! Counts over products. -/
section counts
variable {A B C : Type}

theorem hits_map (f : A → B) (l : List A) (E : B → Prop) : hits (l.map f) E = hits l (fun a => E (f a)) := by
  simp [hits,List.countP_map,Function.comp_def]

theorem hits_append (l m : List A) (E : A → Prop) : hits (l ++ m) E = hits l E + hits m E := by
  simp [hits]

theorem hits_rows (f : A → List B) (E : B → Prop) (c : Nat) : ∀ xs : List A, (∀ a ∈ xs, hits (f a) E ≤ c) →
    hits (xs.flatMap f) E ≤ xs.length * c
  | [], _ => by simp [hits]
  | a :: xs, each => by
    have := hits_rows f E c xs fun a m => each a (List.mem_cons_of_mem _ m)
    have := each a List.mem_cons_self
    rw [List.flatMap_cons,hits_append,List.length_cons,Nat.succ_mul]
    omega

theorem hits_empty (l : List A) {E : A → Prop} (none : ∀ a ∈ l, ¬ E a) : hits l E = 0 := by
  simpa [hits,List.countP_eq_zero] using none

/-- Only the rows of a set that few members of xs are in contribute. -/
theorem hits_few (f : A → List B) (E : B → Prop) (H : List A) (c : Nat) (xs : List A) (nodup : xs.Nodup)
    (each : ∀ a ∈ xs, hits (f a) E ≤ c) (absent : ∀ a ∈ xs, a ∉ H → hits (f a) E = 0) :
    hits (xs.flatMap f) E ≤ H.length * c := by
  classical
  have cut : ∀ l : List A, (∀ a ∈ l, a ∈ xs) → hits (l.flatMap f) E = hits ((l.filter (· ∈ H)).flatMap f) E := by
    intro l
    induction l with
    | nil => simp
    | cons a l ih =>
      intro sub
      have ih := ih fun b m => sub b (List.mem_cons_of_mem _ m)
      rw [List.flatMap_cons,hits_append,ih]
      by_cases mem : a ∈ H
      · simp [mem,hits_append]
      · simp [mem,absent a (sub a List.mem_cons_self) mem]
  rw [cut xs fun _ m => m]
  refine Nat.le_trans (hits_rows f E c _ fun a m => each a (List.mem_filter.mp m).1) (Nat.mul_le_mul_right c ?_)
  exact (nodup.sublist List.filter_sublist).length_le_of_subset fun a m => by simpa using (List.mem_filter.mp m).2

/-- A product counted by columns. -/
theorem hits_swap (f : A → B → List C) (E : C → Prop) (xs : List A) : ∀ ys : List B,
    hits (xs.flatMap fun a => ys.flatMap (f a)) E = hits (ys.flatMap fun b => xs.flatMap fun a => f a b) E := by
  induction xs with
  | nil => intro ys; induction ys <;> simp_all
  | cons a xs ih =>
    intro ys
    rw [List.flatMap_cons,hits_append,ih]
    clear ih
    induction ys with
    | nil => simp [hits]
    | cons b ys ih =>
      simp only [List.flatMap_cons,hits_append] at ih ⊢
      omega

end counts

/-- **Sampling.** COUNT over the sequences of k reads. If after every history the set H holds at most g
    indices, at most g^k sequences put every read in the set of the reads before it. -/
theorem sampling (xs : List Nat) (nodup : xs.Nodup) (g : Nat) : ∀ (k : Nat) (H : List Nat → List Nat),
    (∀ h, (H h).length ≤ g) →
    hits (seqs xs k) (fun c => ∀ (j i : Nat), c[j]? = some i → i ∈ H (c.take j)) ≤ g^k
  | 0, H, _ => by unfold hits; exact List.countP_le_length
  | k+1, H, few => by
    refine Nat.le_trans (hits_few _ _ (H []) (g^k) xs nodup (fun a _ => ?_) fun a _ out => ?_) ?_
    · rw [hits_map]
      refine Nat.le_trans (hits.mono _ fun c all j i at_ => ?_) (sampling xs nodup g k (fun h => H (a :: h)) fun h => few _)
      simpa using all (j+1) i (by simpa using at_)
    · rw [hits_map]
      exact hits_empty _ fun c _ all => out (by simpa using all 0 a (by simp))
    · rw [Nat.pow_succ,Nat.mul_comm (g^k)]
      exact Nat.mul_le_mul_right _ (few [])

variable {Z K : Type} (V : Device Z K)

open Classical in
/-- The indices the server answers with their labels after the history h. -/
noncomputable def right (z : Z) (L : List Message) (N : Nat) (h : List Nat) : List Nat :=
  (List.range N).filter fun i => some (V.answer (V.fill z L) h i) = L[i]?

/-- The worlds: a prior content of zs and a table of N labels of b bits. -/
def worlds (zs : List Z) (N b : Nat) : List (Z × List Message) :=
  zs.flatMap fun z => (seqs (seqs [false, true] b) N).map (Prod.mk z)

theorem length_tables (N b : Nat) : (seqs (seqs [false, true] b) N).length = (2^b)^N := by
  rw [length_seqs,length_seqs]; rfl

/-- **Many labels at one read.** COUNT over the worlds: those in which its state is one of `kept`, it keeps
    z and it answers more than g labels after h are at most (sets of g + 1 indices, at most 2^(N−1))·(states)·
    (tables of N − g − 1 labels). -/
theorem many (zs : List Z) (unique : zs.Nodup) (kept : List K) (N b g : Nat) (c h : List Nat) :
    hits (worlds zs N b) (fun w => V.fill w.1 w.2 ∈ kept ∧ V.Keeps w.1 w.2 c ∧ g < (right V w.1 w.2 N h).length) ≤
      2^(N-1) * (kept.length * (2^b)^(N - (g+1))) := by
  have table : ∀ w ∈ worlds zs N b, w.2.length = N ∧ ∀ l ∈ w.2, l ∈ seqs [false, true] b := by
    intro w mem
    obtain ⟨z,_,mem⟩ := List.mem_flatMap.mp mem
    obtain ⟨L,memL,rfl⟩ := List.mem_map.mp mem
    exact (mem_seqs _ _ _).mp memL
  have nodup : (worlds zs N b).Nodup := nodup_product Prod.mk (fun _ _ _ _ e => Prod.mk.inj e) _
    (nodup_seqs _ (nodup_seqs _ (by decide) b) N) _ unique
  refine Nat.le_trans (hits.mono _ (b := fun w => ∃ T ∈ (subs (List.range N)).filter fun s => s.length == g+1, V.fill w.1 w.2 ∈ kept ∧
    V.Keeps w.1 w.2 c ∧ ∀ i ∈ T, some (V.answer (V.fill w.1 w.2) h i) = w.2[i]?) fun w e => ?_) ?_
  · refine ⟨(right V w.1 w.2 N h).take (g+1),List.mem_filter.mpr
      ⟨mem_subs.mpr ((List.take_sublist _ _).trans List.filter_sublist),by
        rw [List.length_take,beq_iff_eq]; exact Nat.min_eq_left e.2.2⟩,e.1,e.2.1,fun i mem => ?_⟩
    simpa [right] using (List.mem_filter.mp (List.mem_of_mem_take mem)).2
  · refine Nat.le_trans (hits.union _ _ _ (fun _ => kept.length * (2^b)^(N - (g+1))) fun T memT => ?_) ?_
    · have size : T.length = g+1 := by simpa using (List.mem_filter.mp memT).2
      have sub := mem_subs.mp (List.mem_filter.mp memT).1
      let off := (List.range N).filter fun i => decide (i ∉ T)
      have few : off.length ≤ N - (g+1) := by
        have all : off.length + ((List.range N).filter fun i => decide (i ∈ T)).length = N := by
          have := List.length_eq_countP_add_countP (l := List.range N) fun i => decide (i ∈ T)
          simp only [List.countP_eq_length_filter,List.length_range] at this
          simp only [off,decide_not]
          simpa [Nat.add_comm] using this.symm
        have := (sub.nodup List.nodup_range).length_le_of_subset
          (l₂ := (List.range N).filter fun i => decide (i ∈ T)) fun i m => by simpa [m] using sub.subset m
        omega
      refine Nat.le_trans (compression V (worlds zs N b) nodup kept
        c h T (fun L => off.map fun i => L[i]?.getD []) (seqs (seqs [false, true] b) off.length) (fun w mem => ?_)
        fun w mem w' mem' on rest => ?_) (Nat.mul_le_mul_left _ ?_)
      · refine (mem_seqs _ _ _).mpr ⟨by simp,fun l ml => ?_⟩
        obtain ⟨i,mi,rfl⟩ := List.mem_map.mp ml
        have lt : i < w.2.length := by rw [(table w mem).1]; simpa using (List.mem_filter.mp mi).1
        rw [List.getElem?_eq_getElem lt]
        exact (table w mem).2 _ (List.getElem_mem lt)
      · refine List.ext_getElem? fun i => ?_
        by_cases lt : i < N
        · by_cases mi : i ∈ T
          · exact on i mi
          · have := List.map_inj_left.mp rest i (List.mem_filter.mpr ⟨List.mem_range.mpr lt,by simpa using mi⟩)
            rw [List.getElem?_eq_getElem (by rw [(table w mem).1]; exact lt),
              List.getElem?_eq_getElem (by rw [(table w' mem').1]; exact lt)] at this ⊢
            exact congrArg some this
        · rw [List.getElem?_eq_none (by rw [(table w mem).1]; omega),
            List.getElem?_eq_none (by rw [(table w' mem').1]; omega)]
      · rw [length_tables]
        exact Nat.pow_le_pow_right (Nat.two_pow_pos b) few
    · rw [List.map_const',List.sum_replicate_nat]
      refine Nat.mul_le_mul_right _ ?_
      cases N with
      | zero => simp [subs]
      | succ N => simpa using subs_of_length (List.range (N+1)) (g+1) (by simp)

/-- The executions counted: a prior content of zs, k reads among N labels, and a table of N labels of
    b bits, each triple once. -/
def runs (zs : List Z) (N k b : Nat) : List ((Z × List Nat) × List Message) :=
  zs.flatMap fun z => (seqs (List.range N) k).flatMap fun c => (seqs (seqs [false, true] b) N).map fun L => ((z, c), L)

theorem mem_runs {zs : List Z} {N k b : Nat} {w : (Z × List Nat) × List Message} (mem : w ∈ runs zs N k b) :
    w.1.1 ∈ zs ∧ (w.1.2.length = k ∧ ∀ i ∈ w.1.2, i < N) ∧ w.2.length = N ∧ ∀ l ∈ w.2, l.length = b := by
  obtain ⟨z,mz,mem⟩ := List.mem_flatMap.mp mem
  obtain ⟨c,mc,mem⟩ := List.mem_flatMap.mp mem
  obtain ⟨L,mL,rfl⟩ := List.mem_map.mp mem
  have hc := (mem_seqs _ _ _).mp mc
  have hL := (mem_seqs _ _ _).mp mL
  exact ⟨mz,⟨hc.1,fun i m => List.mem_range.mp (hc.2 i m)⟩,hL.1,fun l m => ((mem_seqs _ _ _).mp (hL.2 l m)).1⟩

theorem length_runs (zs : List Z) (N k b : Nat) : (runs zs N k b).length = zs.length * (N^k * (2^b)^N) := by
  unfold runs
  induction zs with
  | nil => simp
  | cons z zs ih =>
    rw [List.flatMap_cons,List.length_append,ih,length_product,length_seqs,length_tables,List.length_range,
      List.length_cons,Nat.succ_mul,Nat.add_comm]

/-- **The erasure count.** COUNT over the executions (z, c, L): prior content, reads and table of
    labels, each uniform; no assumption. For any server, any list `kept` of states and any g: the
    executions in which its state when the fill ends, inside and sent out, is one of `kept`, every read
    is answered with its label and the prior content is recovered are at most
    (prior contents)·(tables)·g^k, the reads that all land among g labels, plus
    k·N^k·2^(N−1)·#kept·(tables of N − g − 1 labels), a set of g + 1 labels answered at some read. -/
theorem erasure_count (zs : List Z) (unique : zs.Nodup) (kept : List K) (N k b g : Nat) :
    hits (runs zs N k b) (fun w => V.fill w.1.1 w.2 ∈ kept ∧ V.Accepted w.1.1 w.2 w.1.2 ∧ V.Keeps w.1.1 w.2 w.1.2) ≤
      zs.length * ((2^b)^N * g^k) + k * (N^k * (2^(N-1) * (kept.length * (2^b)^(N - (g+1))))) := by
  classical
  let few : Z → List Message → List Nat → List Nat := fun z L h =>
    if (right V z L N h).length ≤ g then right V z L N h else []
  rw [hits.restrict]
  refine Nat.le_trans (hits.split _ (b := fun w => ∀ (j i : Nat), w.1.2[j]? = some i → i ∈ few w.1.1 w.2 (w.1.2.take j))
    (c := fun w => ∃ j ∈ List.range k, V.fill w.1.1 w.2 ∈ kept ∧ V.Keeps w.1.1 w.2 w.1.2 ∧ g < (right V w.1.1 w.2 N (w.1.2.take j)).length)
    fun w e => ?_) (Nat.add_le_add ?_ ?_)
  · obtain ⟨mem,held,acc,keeps⟩ := e
    obtain ⟨-,⟨len,lt⟩,-⟩ := mem_runs mem
    by_cases big : ∃ j ∈ List.range k, g < (right V w.1.1 w.2 N (w.1.2.take j)).length
    · obtain ⟨j,mj,big⟩ := big
      exact .inr ⟨j,mj,held,keeps,big⟩
    · refine .inl fun j i at_ => ?_
      obtain ⟨jlt,at'⟩ := List.getElem?_eq_some_iff.mp at_
      have small : (right V w.1.1 w.2 N (w.1.2.take j)).length ≤ g :=
        Nat.le_of_not_lt fun h => big ⟨j,List.mem_range.mpr (len ▸ jlt),h⟩
      simp only [few,small,↓reduceIte]
      exact List.mem_filter.mpr ⟨List.mem_range.mpr (lt i (at' ▸ List.getElem_mem jlt)),by simpa using acc j i at_⟩
  · refine hits_rows _ _ _ zs fun z _ => ?_
    simp only [List.map_eq_flatMap]
    rw [hits_swap,← length_tables]
    refine hits_rows _ _ _ _ fun L _ => ?_
    rw [← List.map_eq_flatMap,hits_map]
    refine sampling _ List.nodup_range g k (few z L) fun h => ?_
    simp only [few]
    split
    · assumption
    · exact Nat.zero_le _
  · refine Nat.le_trans (hits.union _ _ _ (fun _ => N^k * (2^(N-1) * (kept.length * (2^b)^(N - (g+1))))) fun j _ => ?_) ?_
    · unfold runs
      rw [hits_swap]
      refine Nat.le_trans (hits_rows _ _ _ _ fun c _ => ?_) (by rw [length_seqs,List.length_range]; exact Nat.le_refl _)
      have view : (zs.flatMap fun z => (seqs (seqs [false, true] b) N).map fun L => ((z, c), L)) =
          (worlds zs N b).map fun w => ((w.1, c), w.2) := by simp [worlds,List.map_flatMap,Function.comp_def]
      rw [view,hits_map]
      exact many V zs unique kept N b g c (c.take j)
    · rw [List.map_const',List.sum_replicate_nat,List.length_range]; exact Nat.le_refl _

end Constructions.Wipe
