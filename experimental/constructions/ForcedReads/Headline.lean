import constructions.ForcedReads.Pass

/-! The headline: an accepted run of the passes forces every pass's memory traffic, off a stated share
    of executions. The headline is ONE run of Core's graph over the declared passes against the
    prover the devices induce (`Join`): a short run has a short pass (`run_short`), and the passes
    are counted one at a time (`Passes`), each by `pass` (`headline_unbroken`) or, under the resealing
    rules, by `pass` on each class of memories `under_rules` gives (`Resealed`). -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

section
variable {N n R Z Q D k Load space b : Nat}
variable (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
  (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat)
  (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat) (samples coins C O : Nat) (slots : 0 < N*n)
  (credit : List (Pass R Z D) → Fin (N*n) → Bool) (K F a e s : Nat)

/-- The passes of an execution: pass p's device is `dev` of the coins of the passes before it. -/
def stagesOf (ys : List (Pass R Z D)) : List (Stage N n R Z Q D k Load space b) :=
  ys.mapIdx fun p y => ⟨dev (ys.take p),y.1,y.2.1,y.2.2,reveal (ys.take p)⟩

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
  have := count_flatMap (fun q => match h[q]? with
    | some y => ((dev (h.take q)).ends y.1 H0 (upTo events q) slots (M,y.2.1)).hashed.map (·.1.2.1)
    | none => []) (fun _ => true) (2^a) (List.range h.length) fun q _ => ?_
  · simpa [seedsCalled] using this
  rw [List.countP_true]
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
    `findPassBreak` returns one. -/
def findBreak : Finder ((Fin (N*n) → Fin Q) × List (Pass R Z D)) (Collision (Commits (cut C commit))) := fun w =>
  (List.range w.2.length).findSome? fun p => (stagesOf dev reveal w.2)[p]?.bind
    (findPassBreak w.1 H0 commit events (stagesOf dev reveal w.2) C O slots p)

/-- **The run is short.** The run of Core's graph over the declared passes against the prover the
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

/-- **A short run has a short pass, or a break.** If the run is short and the finder `findBreak` returns
    nothing, then some pass is short as the count takes
    it (`shortPass`, for the pass's events with the earlier writes and re-keys restated at their head,
    `upTo`), or has the seed of a read of an earlier pass or one an earlier pass's device called H at. ONE execution of Core's graph over the
    passes, each sample coin below `coins`; no assumption (`join_passes`). -/
theorem run_short (M : Fin (N*n) → Fin Q) (ys : List (Pass R Z D)) (lens : ys.length = events.length)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n) (below : ∀ y ∈ ys, y.2.2 < coins)
    (short : runShort events dev H0 commit reveal samples coins C O slots credit K F a e s M ys = true)
    (clean : findBreak events dev H0 commit reveal C O slots (M,ys) = none) :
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

/-- **From the runs with no break to every run.** COUNT; break returned, bounded by the success κ of the
    finder `findBreak` (`Finder.charge`). -/
theorem charge_short (family : List (Fin (N*n) → Fin Q)) {A X κ : Nat}
    (unbroken : hits (product family (seqs (passes R Z D coins) events.length)) (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 = true ∧
          ¬Finder.Finds (findBreak events dev H0 commit reveal C O slots) w) * X ≤ A)
    (succeeds : hits (product family (seqs (passes R Z D coins) events.length))
      (Finder.Finds (findBreak events dev H0 commit reveal C O slots)) ≤ κ) :
    (product family (seqs (passes R Z D coins) events.length)).countP (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2) * X ≤ A + κ * X := by
  let short (w : (Fin (N*n) → Fin Q) × List (Pass R Z D)) : Bool :=
    runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2
  show List.countP short _ * X ≤ _
  rw [← hits.count (event := fun w => short w = true) _ short fun _ => Iff.rfl]
  refine Nat.le_trans (Nat.mul_le_mul_right X (Finder.charge (findBreak events dev H0 commit reveal C O slots) _
    (fun w => short w = true) (Nat.le_refl _) succeeds)) ?_
  rw [Nat.add_mul]
  exact Nat.add_le_add_right unbroken _

/-- Seeds of a pass among t given ones, which may depend on the memory, are few. COUNT. -/
private theorem seeds_rare (family : List (Fin (N*n) → Fin Q)) (T : (Fin (N*n) → Fin Q) → List (Fin Z)) {t : Nat}
    (few : ∀ M, (T M).length ≤ t) : (product family (passes R Z D coins)).countP (fun w =>
      (List.finRange R).any fun i => (T w.1).contains (w.2.1 i)) * Z ≤ R * t * coins * (family.length * D^R * Z^R) :=
  Nat.le_trans (share_rows Prod.mk _ _ _ fun M _ => share_cols Prod.mk _ (tables R Z) (product (tables R D) (List.range coins))
    fun _ _ => Nat.le_trans (reused_rare (T M)) (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left R (few M))))
    (Nat.le_of_eq (by rw [product_size,length_tables,length_tables,List.length_range]; ac_rfl))

/-- **The run's count from the passes' counts, on the runs with no break.** If, for every history h of earlier
    passes, the executions of the pass on which it is short (`shortPass`) are at most the given share, then the
    executions on which the run is short (`runShort`) and the finder `findBreak` returns nothing are at most
    P times it, with the seeds of earlier passes counted. A COUNT over executions; no other assumption:
    R reads a pass, at most n keys, under 2^a steps a pass. -/
theorem headline_of_unbroken (family : List (Fin (N*n) → Fin Q)) (Y : Nat)
    (one : ∀ h, (product family (passes R Z D coins)).countP (fun w =>
        shortPass (dev h) w.2.1 H0 samples (upTo events h.length) slots (credit h) K F a e s ((w.1,w.2.2.1),w.2.2.2)) *
        (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R))
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (count : ∀ h, (dev h).steps+1 ≤ 2^a) :
    hits (product family (seqs (passes R Z D coins) events.length)) (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 = true ∧
          ¬Finder.Finds (findBreak events dev H0 commit reveal C O slots) w) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) := by
  let clean (w : (Fin (N*n) → Fin Q) × List (Pass R Z D)) : Bool :=
    runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 &&
      (findBreak events dev H0 commit reveal C O slots w).isNone
  rw [hits.count _ clean fun w => by simp [clean,Finder.Finds]]
  let bad (h : List (Pass R Z D)) (M : Fin (N*n) → Fin Q) (y : Pass R Z D) : Bool :=
    shortPass (dev h) y.1 H0 samples (upTo events h.length) slots (credit h) K F a e s ((M,y.2.1),y.2.2) || reused h y ||
      calledBefore events dev H0 slots h M y
  have runs := List.countP_mono_left (l := product family (seqs (passes R Z D coins) events.length))
    (p := clean) (q := fun w => somePass bad w.1 w.2) fun w m both => by
      obtain ⟨M,_,m⟩ := List.mem_flatMap.mp m
      obtain ⟨ys,mys,rfl⟩ := List.mem_map.mp m
      obtain ⟨lens,each⟩ := (mem_seqs _).mp mys
      obtain ⟨short,none⟩ := Bool.and_eq_true _ _ ▸ both
      exact run_short events dev H0 commit reveal samples coins C O slots credit K F a e s M ys lens
        reads room (fun y my => by
          have := each y my
          simp only [passes,product,List.mem_flatMap,List.mem_map] at this
          obtain ⟨_,_,_,⟨_,_,c,mc,rfl⟩,rfl⟩ := this
          exact List.mem_range.mp mc) short (Option.isNone_iff_eq_none.mp none)
  generalize events.length = P at runs ⊢
  have len : (passes R Z D coins).length = Z^R * (D^R * coins) := by
    simp only [passes]; rw [product_size,product_size,length_tables,length_tables,List.length_range]
  have all := passes_count family (passes R Z D coins) bad
    ((((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
      (R * 2^a * P + R * R * P) * (D * 2^s) * coins) * (family.length * D^R * Z^R)) (D * 2^s * Z) P fun h lt => by
    obtain ⟨p,rfl⟩ : ∃ p, P = p+1 := ⟨P-1,by omega⟩
    have two := seeds_rare (R := R) (D := D) coins family (fun _ => h.flatMap fun y' => (List.finRange R).map y'.1) (t := p * R) fun _ => by
      simp only [List.length_flatMap,List.length_map,List.length_finRange,sum_const]
      exact Nat.mul_le_mul_right _ (by omega)
    have three := seeds_rare (R := R) (D := D) coins family (fun M => seedsCalled events dev H0 slots M h) (t := p * 2^a) fun M =>
      Nat.le_trans (length_seedsCalled events dev H0 slots a M h count) (Nat.mul_le_mul_right _ (by omega))
    have seeds := Nat.mul_le_mul_right (D * 2^s) (Nat.add_le_add two three)
    refine Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans (count_or _ _ _) (Nat.add_le_add_right (count_or _ _ _) _))) ?_
    refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_trans (Nat.add_le_add (one h) seeds) (Nat.le_of_eq ?_))
    · rw [Nat.add_assoc,Nat.add_mul,← Nat.add_mul _ _ Z]; congr 1; ac_rfl
    · generalize (coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins = X
      simp only [Nat.add_mul,Nat.mul_add,Nat.mul_one]; ac_rfl
  rw [len] at all
  exact Nat.le_trans (Nat.mul_le_mul_right _ runs) (Nat.le_trans all (Nat.le_of_eq (by ac_rfl)))

/-- **The headline on the runs with no break: an accepted run forces every pass's traffic.** Declared: the events of each of the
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
    The run is ONE run of Core's graph over the passes (`passGraph`) against ONE prover, the one the
    devices induce (`inducedRun`), checked with the execution's scheme (`schemeRun`).
    A COUNT over executions: those on which the run is short (`runShort`: accepted
    although in some pass the device loads fewer than
    K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the distinct credited pairs the pass's reads
    name; or a pass's seeds clash, repeat an earlier pass's, or are called, in the pass or an earlier
    one, before their read is named) are at most a share
    P·[(1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·(Y+1)·2^-s + R·P·(2^a + R)/Z], Y at least
    #opens of every pass, the finder `findBreak` returning nothing. On every
    other execution an accepted run loads at least K·d − … bits in every pass, or the finder returns a break.
    By kind. Hardware: the state outside the audited memory is `space` bits at each pass boundary; the
    device learns of the memory only by loads, decode calls and at most F forward calls a pass (`work`);
    it takes fewer than 2^a steps a pass. Idealized primitive, the codec's permutation: the family is
    whole on the credited pairs and those of `opens` (`whole`), and a decode call away from the pair's
    word is answered by a function fixed outside the count; error (R+1)·(Y+1)·2^-s a pass. Idealized primitive, H a random
    function: R/D for its digests and R·P·(2^a + R)/Z for its seeds, a pass; in a pass the device's
    calls at an earlier pass's seed are answered by H0, fixed outside the count (`headline_charged`: the
    count for a device answered there by the run's H, each such call a load).
    No assumption: the sample, error (1 − (e+1)/R)^samples·(1 + R^samples/coins) a pass. Break returned:
    a collision of the commitment opened; `charge_short` adds the executions with one, at most κ. On the data, `fixed`: in each pass, what a decode
    of a credited pair of `opens` returns does not vary over the family; `under_rules` derives it, and
    `whole`, from both resealing rules. Of the writer, `timed`: whether a write is the writer's does not vary with the memory, which holds of the run's writer (`timed_of_run`). A write carries one block, a word below Q (`Device.dataWord`), so a decode of any pair returns a block (`decodes_lt`). Proof: a short run has a short pass (`run_short`, ONE execution); fix
    what came before a pass, count the pass (`pass`), sum (`passes_count`). -/
theorem headline_unbroken (family : List (Fin (N*n) → Fin Q))
    (whole : ∀ h, Whole (fun σ => credit h σ || decide (σ ∈ (dev h).opens)) family)
    (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit h σ = true →
      (dev h).decodes (upTo events h.length) M sent σ = (dev h).decodes (upTo events h.length) M' sent σ)
    (timed : ∀ h, (dev h).Timed)
    (Y : Nat) (opened : ∀ h, (dev h).opens.length ≤ Y)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : ∀ h, (dev h).steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    hits (product family (seqs (passes R Z D coins) events.length)) (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2 = true ∧
          ¬Finder.Finds (findBreak events dev H0 commit reveal C O slots) w) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) :=
  headline_of_unbroken events dev H0 commit reveal samples coins C O slots credit K F a e s family Y (fun h =>
    pass (dev h) H0 samples coins (upTo events h.length) slots family (credit h) (whole h) (fixed h) (timed h) (opened h) F e
      (work h) word (count h) digests pos) reads room count

end

end Constructions.ForcedReads
