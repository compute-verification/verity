import constructions.ForcedReads.Pass

/-! The headline: an accepted run of the passes forces every pass's memory traffic, off a stated share
    of executions. The headline is ONE run of Core's graph over the declared passes against the
    strategy the devices induce (`Join`): a short run has a short pass (`run_short`), and the passes
    are counted one at a time (`Passes`), each by `pass` (`headline`) or, under the resealing rules,
    by `pass` on each class of memories `under_rules` gives (`Resealed`). -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

/-! Passes. -/

private theorem reorder {S A V : Type} (zs : List S) (fam : List A) (vs : List V) (coins : Nat)
    (p : S → A → V → Nat → Bool) :
    (fam.flatMap fun M => (zs.flatMap fun z => (vs.flatMap fun v => (List.range coins).map (Prod.mk v)).map
        (Prod.mk z)).map (Prod.mk M)).countP (fun w => p w.2.1 w.1 w.2.2.1 w.2.2.2) =
      (zs.flatMap fun z => ((fam.flatMap fun M => vs.map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).map (Prod.mk z)).countP (fun x => p x.1 x.2.1.1 x.2.1.2 x.2.2) := by
  let F (M : A) (z : S) : List (S × A × V × Nat) := vs.flatMap fun v => (List.range coins).map fun c => (z,M,v,c)
  have left : (fam.flatMap fun M => (zs.flatMap fun z => (vs.flatMap fun v => (List.range coins).map (Prod.mk v)).map
      (Prod.mk z)).map (Prod.mk M)) = (fam.flatMap fun M => zs.flatMap (F M)).map fun t => (t.2.1,t.1,t.2.2) := by
    simp only [F,List.map_flatMap,List.map_map,Function.comp_def]
  have right : (zs.flatMap fun z => ((fam.flatMap fun M => vs.map (Prod.mk M)).flatMap fun w =>
      (List.range coins).map (Prod.mk w)).map (Prod.mk z)) =
      (zs.flatMap fun z => fam.flatMap fun M => F M z).map fun t => (t.1,(t.2.1,t.2.2.1),t.2.2.2) := by
    simp only [F,List.map_flatMap,List.map_map,List.flatMap_assoc,List.flatMap_map,Function.comp_def]
  rw [left,right,List.countP_map,List.countP_map,count_swap]
  rfl

section
variable {N n R Z Q D k Load space b : Nat}
variable (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
  (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat)
  (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat) (samples coins C O : Nat) (slots : 0 < N*n)
  (credit : List (Pass R Z D) → Fin (N*n) → Bool) (K F a e s : Nat)

/-- The passes of an execution: pass p's device is `dev` of the coins of the passes before it. -/
def stagesOf (ys : List (Pass R Z D)) : List (Stage N n R Z Q D k Load space b) :=
  ys.mapIdx fun p y => ⟨dev (ys.take p),y.1,y.2.1,y.2.2,reveal (ys.take p)⟩

private theorem length_flatMap_le {A B : Type} (f : A → List B) (c : Nat) : ∀ l : List A,
    (∀ x ∈ l, (f x).length ≤ c) → (l.flatMap f).length ≤ l.length * c
  | [], _ => by simp
  | x :: l, each => by
    have := length_flatMap_le f c l fun y m => each y (List.mem_cons_of_mem _ m)
    have := each x List.mem_cons_self
    simp only [List.flatMap_cons,List.length_append,List.length_cons,Nat.succ_mul]; omega

/-- The seeds at which the devices of the passes h called H, on the memory M. -/
def seedsCalled (M : Fin (N*n) → Fin Q) (h : List (Pass R Z D)) : List (Fin Z) :=
  (List.range h.length).flatMap fun q => match h[q]? with
    | some y => ((dev (h.take q)).ends y.1 H0 (upTo events q) slots (M,y.2.1)).hashed.map (·.1.2.1)
    | none => []

/-- A seed of the pass is one at which the device of an earlier pass called H: before it was drawn. -/
def calledBefore (h : List (Pass R Z D)) (M : Fin (N*n) → Fin Q) (y : Pass R Z D) : Bool :=
  (List.finRange R).any fun i => (seedsCalled events dev H0 slots M h).contains (y.1 i)

/-- The devices of the passes before call H at most as often as they take steps. -/
theorem length_seedsCalled (M : Fin (N*n) → Fin Q) (h : List (Pass R Z D)) (count : ∀ h, (dev h).steps+1 ≤ 2^a) :
    (seedsCalled events dev H0 slots M h).length ≤ h.length * 2^a := by
  refine Nat.le_trans (length_flatMap_le _ (2^a) _ fun q _ => ?_) (Nat.le_of_eq (by rw [List.length_range]))
  split
  · next y _ =>
    obtain ⟨_,hh,_,_,eq,len,_⟩ := grows (fun g => (dev (h.take q)).next ((dev (h.take q)).held M) g
        (seen (posOf (upTo events q)) y.1 g.sent.length)) ((dev (h.take q)).tells M)
      (hashAt (posOf (upTo events q)) (slotOf (upTo events q) slots) (M,y.2.1) y.1 H0)
      ((dev (h.take q)).decs (upTo events q) M) (dev (h.take q)).steps {}
    have := count (h.take q)
    simp only [Device.ends,endState,eq,List.length_map,List.nil_append]
    omega
  · exact Nat.zero_le _

/-- **The finder of a run's break**, from the memory and the passes' coins: the first pass's at which
    `opensCollision` returns one. -/
def runCollision : Finder ((Fin (N*n) → Fin Q) × List (Pass R Z D)) (Collision (Commits (cut C commit))) := fun w =>
  (List.range w.2.length).findSome? fun p => (stagesOf dev reveal w.2)[p]?.bind
    (opensCollision w.1 H0 commit events (stagesOf dev reveal w.2) C O slots p)

/-- **The run is short.** The run of Core's graph over the declared passes against the strategy the
    devices induce is accepted, although in some pass
    the device loads fewer than K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the distinct
    credited pairs the pass's reads name; or in some pass two reads share a seed, a read has the seed
    of a read of an earlier pass or one an earlier pass's device called H at, or the device calls H at
    a read's seed before the read is named. -/
def runShort (M : Fin (N*n) → Fin Q) (ys : List (Pass R Z D)) : Bool :=
  somePass (fun h M y => clash y.1 || reused h y || calledBefore events dev H0 slots h M y ||
    early y.1 ((dev h).ends y.1 H0 (upTo events h.length) slots (M,y.2.1))) M ys ||
  (runAccepted M H0 commit samples coins events (stagesOf dev reveal ys) C O slots &&
    somePass (fun h M y => loadsFew (dev h) y.1 H0 (upTo events h.length) slots (credit h) K F a e s (M,y.2.1)) M ys)

/-- **A short run has a short pass, or a break.** If the run is short and the finder `runCollision` returns
    nothing, then some pass is short as the count takes
    it (`shortPass`, for the pass's events with the earlier writes and re-keys restated at their head,
    `upTo`), or has the seed of a read of an earlier pass or one an earlier pass's device called H at. ONE execution of Core's graph over the
    passes, each sample coin below `coins`; no assumption (`join_passes`). -/
theorem run_short (M : Fin (N*n) → Fin Q) (ys : List (Pass R Z D)) (lens : ys.length = events.length)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n) (below : ∀ y ∈ ys, y.2.2 < coins)
    (short : runShort events dev H0 commit reveal samples coins C O slots credit K F a e s M ys = true)
    (clean : runCollision events dev H0 commit reveal C O slots (M,ys) = none) :
    somePass (fun h M y => shortPass (dev h) y.1 H0 samples (upTo events h.length) slots (credit h) K F a e s
      ((M,y.2.1),y.2.2) || reused h y || calledBefore events dev H0 slots h M y) M ys = true := by
  simp only [runShort,Bool.or_eq_true,Bool.and_eq_true] at short
  rcases short with seeds | ⟨acc,few⟩
  · obtain ⟨p,mp,hp⟩ := List.any_eq_true.mp seeds
    refine List.any_eq_true.mpr ⟨p,mp,?_⟩
    cases hy : ys[p]? with
    | none => simp [hy] at hp
    | some y =>
      simp only [hy,Bool.or_eq_true] at hp ⊢
      simp only [shortPass,Bool.or_eq_true]
      rcases hp with ((c | r) | l) | e
      · exact .inl (.inl (.inl (.inl c)))
      · exact .inl (.inr r)
      · exact .inr l
      · exact .inl (.inl (.inl (.inr e)))
  · obtain ⟨p,mp,hp⟩ := List.any_eq_true.mp few
    have lt := List.mem_range.mp mp
    refine List.any_eq_true.mpr ⟨p,mp,?_⟩
    obtain ⟨y,hy⟩ : ∃ y, ys[p]? = some y := ⟨ys[p],List.getElem?_eq_getElem lt⟩
    simp only [hy] at hp ⊢
    have len : (ys.take p).length = p := by rw [List.length_take]; omega
    rw [len] at hp ⊢
    cases hc : clash y.1
    rotate_left
    · simp [shortPass,hc]
    cases hr : reused (ys.take p) y
    rotate_left
    · simp
    have at_ : (stagesOf dev reveal ys)[p]? = some ⟨dev (ys.take p),y.1,y.2.1,y.2.2,reveal (ys.take p)⟩ := by
      simp [stagesOf,List.getElem?_mapIdx,hy]
    have nocol := List.findSome?_eq_none_iff.mp clean p mp
    simp only [at_,Option.bind_some] at nocol
    have right := join_passes M H0 commit samples coins events (stagesOf dev reveal ys) C O slots
      (by simp [stagesOf,lens]) reads room
      (fun st m => by
        obtain ⟨q,ltq,rfl⟩ := List.mem_mapIdx.mp m
        exact below _ (List.getElem_mem ltq))
      acc at_ (distinct_of_no_clash hc)
      (fun q st' ltq atq i j eq => by
        have ltq' : q < ys.length := by omega
        simp only [stagesOf,List.getElem?_mapIdx,List.getElem?_eq_getElem ltq',Option.map_some,Option.some.injEq] at atq
        subst atq
        have : reused (ys.take p) y = true := List.any_eq_true.mpr ⟨i,List.mem_finRange i,by
          simp only [List.contains_eq_mem,decide_eq_true_eq,List.mem_flatMap,List.mem_map]
          exact ⟨ys[q],List.mem_take_iff_getElem.mpr ⟨q,by omega,rfl⟩,j,List.mem_finRange j,eq⟩⟩
        rw [hr] at this; cases this)
      nocol
    simp only [shortPass,sampledRight,Bool.or_eq_true,Bool.and_eq_true]
    refine .inl (.inl (.inr ⟨List.all_eq_true.mpr fun j mem => ?_,hp⟩))
    split
    · next h => exact right ⟨j,h⟩ mem
    · rfl

/-- **One pass, counted, as the run counts it**: `pass` for the device of the history h, memory first. -/
theorem pass_bound (h : List (Pass R Z D)) (family : List (Fin (N*n) → Fin Q))
    (whole : Whole (fun σ => credit h σ || decide (σ ∈ (dev h).opens)) family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit h σ = true →
      (dev h).decodes (upTo events h.length) M sent σ = (dev h).decodes (upTo events h.length) M' sent σ)
    (timed : (dev h).Timed) (Y : Nat) (opened : (dev h).opens.length ≤ Y)
    (work : ∀ z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : (dev h).steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w =>
        shortPass (dev h) w.2.1 H0 samples (upTo events h.length) slots (credit h) K F a e s ((w.1,w.2.2.1),w.2.2.2)) *
        (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R) := by
    have one := pass (dev h) H0 samples coins (upTo events h.length) slots family (credit h) whole
      fixed (s := s) timed opened F e work word count digests pos
    have order := reorder (tables R Z) family (tables R D) coins fun z M v c =>
      shortPass (dev h) z H0 samples (upTo events h.length) slots (credit h) K F a e s ((M,v),c)
    refine Nat.le_trans (Nat.le_of_eq (congrArg (· * (D * 2^s * Z)) order)) (Nat.le_trans one
      (Nat.mul_le_mul_right _ ?_))
    have : R * (dev h).steps ≤ R * 2^a := Nat.mul_le_mul_left _ (by have := count; omega)
    exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))) _

/-- **From the runs with no break to every run.** COUNT; break returned, bounded by the success κ of the
    finder `runCollision` (`Finder.charge`). -/
theorem charge_short (family : List (Fin (N*n) → Fin Q)) {A X κ : Nat}
    (unbroken : hits (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)) (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 = true ∧
          ¬Finder.Finds (runCollision events dev H0 commit reveal C O slots) w) * X ≤ A)
    (succeeds : hits (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M))
      (Finder.Finds (runCollision events dev H0 commit reveal C O slots)) ≤ κ) :
    (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)).countP (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2) * X ≤ A + κ * X := by
  let short (w : (Fin (N*n) → Fin Q) × List (Pass R Z D)) : Bool :=
    runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2
  show List.countP short _ * X ≤ _
  rw [← hits.count (event := fun w => short w = true) _ short fun _ => Iff.rfl]
  refine Nat.le_trans (Nat.mul_le_mul_right X (Finder.charge (runCollision events dev H0 commit reveal C O slots) _
    (fun w => short w = true) (Nat.le_refl _) succeeds)) ?_
  rw [Nat.add_mul]
  exact Nat.add_le_add_right unbroken _

/-- **The run's count from the passes' counts, on the runs with no break.** COUNT, as in `headline_of`: the
    executions on which the run is short and the finder `runCollision` returns nothing, with no κ. -/
theorem headline_of_unbroken (family : List (Fin (N*n) → Fin Q)) (Y : Nat)
    (one : ∀ h, (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w =>
        shortPass (dev h) w.2.1 H0 samples (upTo events h.length) slots (credit h) K F a e s ((w.1,w.2.2.1),w.2.2.2)) *
        (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R))
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (count : ∀ h, (dev h).steps+1 ≤ 2^a) :
    hits (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)) (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 = true ∧
          ¬Finder.Finds (runCollision events dev H0 commit reveal C O slots) w) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) := by
  let clean (w : (Fin (N*n) → Fin Q) × List (Pass R Z D)) : Bool :=
    runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 &&
      (runCollision events dev H0 commit reveal C O slots w).isNone
  rw [hits.count _ clean fun w => by simp [clean,Finder.Finds]]
  rcases Nat.eq_zero_or_pos (D * 2^s * Z) with z0 | dpos
  · rw [z0]; exact Nat.zero_le _
  have zpos : 0 < Z := Nat.pos_of_ne_zero fun h => by simp [h] at dpos
  generalize hnum : ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
    (R * 2^a + R * R) * (D * 2^s) * coins = NUM
  generalize hP : events.length = P
  let bad (h : List (Pass R Z D)) (M : Fin (N*n) → Fin Q) (y : Pass R Z D) : Bool :=
    shortPass (dev h) y.1 H0 samples (upTo events h.length) slots (credit h) K F a e s ((M,y.2.1),y.2.2) || reused h y ||
      calledBefore events dev H0 slots h M y
  have one : ∀ h, (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w =>
      shortPass (dev h) w.2.1 H0 samples (upTo events h.length) slots (credit h) K F a e s
        ((w.1,w.2.2.1),w.2.2.2)) ≤ NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) := fun h =>
    (Nat.le_div_iff_mul_le dpos).mpr (by rw [← hnum]; exact one h)
  have two : ∀ h : List (Pass R Z D), h.length < P →
      (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w => reused h w.2) ≤
      family.length * (D^R * coins * (R * ((P-1) * R) * Z^R / Z)) := fun h lt => by
    refine count_rows Prod.mk (fun w : (Fin (N*n) → Fin Q) × Pass R Z D => reused h w.2) _ _ family fun M _ => ?_
    have := count_cols (fun (z : Fin R → Fin Z) (y : (Fin R → Fin D) × Nat) => (z,y)) (fun y => reused h y)
      (tables R Z) (R * ((P-1) * R) * Z^R / Z) ((tables R D).flatMap fun v => (List.range coins).map (Prod.mk v))
      fun y _ => (Nat.le_div_iff_mul_le zpos).mpr (Nat.le_trans
        (reused_rare (R := R) (h.flatMap fun y' => (List.finRange R).map y'.1)) (by
          rw [length_tables]
          refine Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ ?_)
          have : ∀ l : List (Pass R Z D), (l.flatMap fun y' => (List.finRange R).map y'.1).length = l.length * R :=
            fun l => by
              induction l with
              | nil => simp
              | cons y' l ih =>
                rw [List.flatMap_cons,List.length_append,ih,List.length_map,List.length_finRange,List.length_cons,
                  Nat.succ_mul,Nat.add_comm]
          rw [this h]; exact Nat.mul_le_mul_right _ (by omega)))
    rw [length_product,length_tables,List.length_range] at this
    exact this
  have three : ∀ h : List (Pass R Z D), h.length < P →
      (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w =>
        calledBefore events dev H0 slots h w.1 w.2) ≤
      family.length * (D^R * coins * (R * ((P-1) * 2^a) * Z^R / Z)) := fun h lt => by
    refine count_rows Prod.mk (fun w : (Fin (N*n) → Fin Q) × Pass R Z D => calledBefore events dev H0 slots h w.1 w.2)
      _ _ family fun M _ => ?_
    have := count_cols (fun (z : Fin R → Fin Z) (y : (Fin R → Fin D) × Nat) => (z,y))
      (fun y => calledBefore events dev H0 slots h M y)
      (tables R Z) (R * ((P-1) * 2^a) * Z^R / Z) ((tables R D).flatMap fun v => (List.range coins).map (Prod.mk v))
      fun y _ => (Nat.le_div_iff_mul_le zpos).mpr (Nat.le_trans
        (reused_rare (R := R) (seedsCalled events dev H0 slots M h)) (by
          rw [length_tables]
          exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.le_trans
            (length_seedsCalled events dev H0 slots a M h count) (Nat.mul_le_mul_right _ (by omega))))))
    rw [length_product,length_tables,List.length_range] at this
    exact this
  have all := passes_count family (passes R Z D coins) bad
    (NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) +
      family.length * (D^R * coins * (R * ((P-1) * R) * Z^R / Z + R * ((P-1) * 2^a) * Z^R / Z))) P
    fun h lt => Nat.le_trans (Nat.le_trans (count_or _ _ _) (Nat.add_le_add (Nat.le_trans (count_or _ _ _)
      (Nat.add_le_add (one h) (two h lt))) (three h lt))) (Nat.le_of_eq (by
        rw [Nat.add_assoc,← Nat.mul_add,← Nat.mul_add]))
  have len : (passes R Z D coins).length = Z^R * (D^R * coins) := by
    simp only [passes]; rw [length_product,length_product,length_tables,length_tables,List.length_range]
  rw [len] at all
  have runs := List.countP_mono_left (l := family.flatMap fun M => (seqs (passes R Z D coins) P).map (Prod.mk M))
    (p := clean) (q := fun w => somePass bad w.1 w.2) fun w m both => by
      obtain ⟨M,_,m⟩ := List.mem_flatMap.mp m
      obtain ⟨ys,mys,rfl⟩ := List.mem_map.mp m
      obtain ⟨lens,each⟩ := (mem_seqs _).mp mys
      obtain ⟨short,none⟩ := Bool.and_eq_true _ _ ▸ both
      exact run_short events dev H0 commit reveal samples coins C O slots credit K F a e s M ys (lens.trans hP.symm)
        reads room (fun y my => by
          have := each y my
          simp only [passes,List.mem_flatMap,List.mem_map] at this
          obtain ⟨_,_,_,⟨_,_,c,mc,rfl⟩,rfl⟩ := this
          exact List.mem_range.mp mc) short (Option.isNone_iff_eq_none.mp none)
  rcases P with _ | P
  · rw [Nat.le_zero.mp (Nat.le_trans runs (Nat.le_trans all (by simp)))]; simp
  have seeds : (R * ((P+1-1) * R) * Z^R / Z + R * ((P+1-1) * 2^a) * Z^R / Z) * Z ≤ (R * R * P + R * 2^a * P) * Z^R := by
    rw [Nat.add_mul,Nat.add_mul]
    exact Nat.add_le_add
      (Nat.le_trans (Nat.div_mul_le_self ..) (Nat.le_of_eq (by rw [Nat.add_sub_cancel]; ac_rfl)))
      (Nat.le_trans (Nat.div_mul_le_self ..) (Nat.le_of_eq (by rw [Nat.add_sub_cancel]; ac_rfl)))
  have num : NUM + (R * R * P + R * 2^a * P) * (D * 2^s) * coins =
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
        (R * 2^a * (P+1) + R * R * (P+1)) * (D * 2^s) * coins := by
    rw [← hnum,Nat.mul_succ (R*R) P,Nat.mul_succ (R*2^a) P,Nat.add_assoc,← Nat.add_mul,← Nat.add_mul]
    congr 3; omega
  rw [← num]
  generalize R * R * P + R * 2^a * P = W at seeds ⊢
  generalize Z^R * (D^R * coins) = Y at all ⊢
  have hA : NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) * (D * 2^s * Z) ≤ NUM * (family.length * D^R * Z^R) :=
    Nat.div_mul_le_self ..
  generalize NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) = A at all hA ⊢
  generalize R * ((P+1-1) * R) * Z^R / Z + R * ((P+1-1) * 2^a) * Z^R / Z = X at all seeds ⊢
  have eB : family.length * (D^R * coins * X) * (D * 2^s * Z) = family.length * D^R * coins * (D * 2^s) * (X * Z) := by
    ac_rfl
  have eW : family.length * D^R * coins * (D * 2^s) * (W * Z^R) =
      W * (D * 2^s) * coins * (family.length * D^R * Z^R) := by ac_rfl
  calc _ ≤ (P+1) * (Y^(P+1-1) * (A + family.length * (D^R * coins * X))) * (D * 2^s * Z) :=
        Nat.mul_le_mul_right _ (Nat.le_trans runs all)
    _ = (P+1) * Y^(P+1-1) * (A * (D * 2^s * Z) + family.length * D^R * coins * (D * 2^s) * (X * Z)) := by
        rw [← eB,← Nat.add_mul]; ac_rfl
    _ ≤ (P+1) * Y^(P+1-1) * (NUM * (family.length * D^R * Z^R) +
          family.length * D^R * coins * (D * 2^s) * (W * Z^R)) :=
        Nat.mul_le_mul_left _ (Nat.add_le_add hA (Nat.mul_le_mul_left _ seeds))
    _ = _ := by rw [eW,← Nat.add_mul]; ac_rfl

/-- **The run's count from the passes' counts.** If, for every history h of earlier passes, the
    executions of the pass on which it is short (`shortPass`) are at most the given share, then the
    executions on which the run is short (`runShort`) are at most P times it, with the seeds of
    earlier passes counted, and κ more. A COUNT over executions; break returned, bounded by the success κ
    of the finder `runCollision`; no other assumption: R reads a pass, at most n keys, under 2^a steps a
    pass. -/
theorem headline_of (family : List (Fin (N*n) → Fin Q)) (Y : Nat) {κ : Nat}
    (one : ∀ h, (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w =>
        shortPass (dev h) w.2.1 H0 samples (upTo events h.length) slots (credit h) K F a e s ((w.1,w.2.2.1),w.2.2.2)) *
        (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R))
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (count : ∀ h, (dev h).steps+1 ≤ 2^a)
    (succeeds : hits (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M))
      (Finder.Finds (runCollision events dev H0 commit reveal C O slots)) ≤ κ) :
    (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)).countP (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) + κ * (D * 2^s * Z) :=
  charge_short events dev H0 commit reveal samples coins C O slots credit K F a e s family
    (headline_of_unbroken events dev H0 commit reveal samples coins C O slots credit K F a e s family Y one reads room count)
    succeeds

/-- **The headline on the runs with no break.** COUNT, as in `headline`: the executions on which the run is
    short and the finder `runCollision` returns nothing are at most the share, with no κ. -/
theorem headline_unbroken (family : List (Fin (N*n) → Fin Q))
    (whole : ∀ h, Whole (fun σ => credit h σ || decide (σ ∈ (dev h).opens)) family)
    (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit h σ = true →
      (dev h).decodes (upTo events h.length) M sent σ = (dev h).decodes (upTo events h.length) M' sent σ)
    (timed : ∀ h, (dev h).Timed)
    (Y : Nat) (opened : ∀ h, (dev h).opens.length ≤ Y)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : ∀ h, (dev h).steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    hits (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)) (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 = true ∧
          ¬Finder.Finds (runCollision events dev H0 commit reveal C O slots) w) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) :=
  headline_of_unbroken events dev H0 commit reveal samples coins C O slots credit K F a e s family Y (fun h =>
    pass_bound events dev H0 samples coins slots credit K F a e s h family (whole h) (fixed h) (timed h) Y (opened h)
      (work h) word (count h) digests pos) reads room count

/-- **The headline: an accepted run forces every pass's traffic.** Declared: the events of each of the
    P passes (any writes, re-keys and reads: R reads a pass, at most n keys in the run) of N blocks,
    and the pairs credited in each pass. The execution: x = (M, y_1 … y_P), M the memory, a K-bit word
    for each (block, key) pair of the run, of a family whole on every pass's credited pairs; y_p the
    coins of pass p: its reads' seeds, each uniform among Z, their digests (H at each read's seed and
    encoding), and its own sample coin, uniform below `coins`. The prover in pass p, after the passes
    h = (y_1 … y_{p−1}), is the staged device `dev h` with its writer, any functions of h: it carries
    `(dev h).held M`, one of 2^space values, any function of the memory and of everything before the
    pass, into the pass, and then takes its steps, each chosen from all it has seen (what it carried,
    the memory's answers, decode and H answers, the words it put out, the seeds of the reads it has
    named): a load; a forward call; a decode call of a pair of `opens` and a word, answered with the
    pair's data if the word is the pair's and by `away`, fixed outside the count, if not; H at any
    seed and word; or its next word, in the order of the pass's events with the earlier writes and
    re-keys restated at their head (`upTo`): a write's data and salt (the writer's, `prior`, for a
    write of an earlier pass), a read's block and digest. Inside the pass it keeps all it gets.
    The run is ONE run of Core's graph over the passes (`passGraph`) against ONE strategy, the one the
    devices induce (`inducedRun`), checked with the execution's scheme (`schemeRun`).
    A COUNT over executions: those on which the run is short (`runShort`: accepted
    although in some pass the device loads fewer than
    K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the distinct credited pairs the pass's reads
    name; or a pass's seeds clash, repeat an earlier pass's, or are called, in the pass or an earlier
    one, before their read is named) are at most a share
    P·[(1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·(Y+1)·2^-s + R·P·(2^a + R)/Z], Y at least
    #opens of every pass, and κ executions more. On every
    other execution an accepted run loads at least K·d − … bits in every pass.
    By kind. Hardware: the state outside the audited memory is `space` bits at each pass boundary; the
    device learns of the memory only by loads, decode calls and at most F forward calls a pass (`work`);
    it takes fewer than 2^a steps a pass. Idealized primitive, the codec's permutation: the family is
    whole on the credited pairs and those of `opens` (`whole`), and a decode call away from the pair's
    word is answered by a function fixed outside the count; error (R+1)·(Y+1)·2^-s a pass. Idealized primitive, H a random
    function: R/D for its digests and R·P·(2^a + R)/Z for its seeds, a pass; in a pass the device's
    calls at an earlier pass's seed are answered by H0, fixed outside the count (`headline_charged`: the
    count for a device answered there by the run's H, each such call a load).
    No assumption: the sample, error (1 − (e+1)/R)^samples·(1 + R^samples/coins) a pass. Break returned;
    bounded by the finder's success κ (`succeeds`): the executions on which `runCollision` returns a
    collision of the commitment opened. On the data, `fixed`: in each pass, what a decode
    of a credited pair of `opens` returns does not vary over the family; `under_rules` derives it, and
    `whole`, from both resealing rules. Of the writer, `timed`: whether a write is the writer's does not vary with the memory, which holds of the run's writer (`timed_of_run`). A write carries one block, a word below Q (`Device.dataWord`), so a decode of any pair returns a block (`decodes_lt`). Proof: a short run has a short pass (`run_short`, ONE execution); fix
    what came before a pass, count the pass (`pass`), sum (`passes_count`). -/
theorem headline (family : List (Fin (N*n) → Fin Q))
    (whole : ∀ h, Whole (fun σ => credit h σ || decide (σ ∈ (dev h).opens)) family)
    (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit h σ = true →
      (dev h).decodes (upTo events h.length) M sent σ = (dev h).decodes (upTo events h.length) M' sent σ)
    (timed : ∀ h, (dev h).Timed)
    (Y : Nat) {κ : Nat} (opened : ∀ h, (dev h).opens.length ≤ Y)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : ∀ h, (dev h).steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b)
    (succeeds : hits (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M))
      (Finder.Finds (runCollision events dev H0 commit reveal C O slots)) ≤ κ) :
    (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)).countP (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) + κ * (D * 2^s * Z) :=
  charge_short events dev H0 commit reveal samples coins C O slots credit K F a e s family
    (headline_unbroken events dev H0 commit reveal samples coins C O slots credit K F a e s family whole fixed timed Y
      opened reads room work word count digests pos) succeeds

end

end Constructions.ForcedReads
