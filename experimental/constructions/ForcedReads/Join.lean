import constructions.ForcedReads.Script

/-! The join over passes: the devices of a run of passes as ONE prover on Core's graph over the
    passes (`passGraph`), and what its accepted run fixes in every pass: pass p's device puts out the
    pass's words, and the execution's scheme is what the verifier checks with. ONE execution
    throughout. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution Verity.PoUS


/-! The devices of a run of passes. -/

/-- Pass p's events as the count takes them: the writes and re-keys of the passes before it, restated
    at their head, then its own. Its key numbers are the run's. -/
def upTo (passes : List (List Event)) (p : Nat) : List Event :=
  (passes.take p).flatten.filter (· != .read) ++ passes.getD p []

/-- The pass in which key number u is drawn. -/
def passOf (passes : List (List Event)) (u : Nat) : Nat :=
  (List.range passes.length).findIdx fun p => u < keyCount (passes.take (p+1)).flatten

/-- A pass of an execution: its device, its reads' seeds and digests, its sample coin, and the words
    opened after the coin (any function of the execution and the coin). -/
structure Stage (N n R Z Q D k Load space b : Nat) where
  dev : Device (N*n) R Z Q D k Load space b
  z : Fin R → Fin Z
  v : Fin R → Fin D
  coin : Nat
  reveal : Oracles (N*n) Q R D → Nat → List Nat

section
variable {N n R Z Q D k Load space b : Nat}
variable (M : Fin (N*n) → Fin Q) (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat) (samples coins : Nat)
  (passes : List (List Event)) (sts : List (Stage N n R Z Q D k Load space b)) (C O : Nat) (slots : 0 < N*n)

/-- The words pass p's device puts out on the memory M, as the prover's words in the pass: the block
    each read names, its digest, and the openings, O bits a word. -/
def Stage.messages (st : Stage N n R Z Q D k Load space b) (events : List Event) : PassMessages where
  d := sent st.dev st.z H0 events slots (M,st.v)
  blk := named st.dev st.z H0 events slots (M,st.v)
  sd := seedOf st.z
  coin := st.coin
  reveal := fun coin => (st.reveal (M,st.v) coin).map (· % 2^O)

/-- The passes with their devices' words. -/
def passMessages : List (List Event × PassMessages) :=
  passes.mapIdx fun p es => (es,((sts[p]?).map fun st => st.messages M H0 O slots (upTo passes p)).getD {})

/-- The data and the salt of the write that drew key number u: those of the device of the pass that
    made the write. -/
def dataRun (u : Nat) : Nat :=
  ((sts[passOf passes u]?).map fun st => dataAt st.dev st.z H0 (upTo passes (passOf passes u)) slots (M,st.v) u).getD 0
def saltRun (u : Nat) : Nat :=
  ((sts[passOf passes u]?).map fun st => saltAt st.dev st.z H0 (upTo passes (passOf passes u)) slots (M,st.v) u).getD 0

/-- H as the verifier checks with it in an execution of the passes: at a seed of a read, `hashOf` of
    the first pass that has a read with the seed; at any other seed, H0. -/
def hashRun (c : Fin Z × Fin Q) : Fin D :=
  match sts[sts.findIdx fun st => (List.finRange R).any fun i => st.z i == c.1]? with
  | some st => hashOf st.dev st.z H0
      (upTo passes (sts.findIdx fun st => (List.finRange R).any fun i => st.z i == c.1)) slots (M,st.v) c
  | none => H0 c

/-- **The scheme of an execution**: what the verifier checks with. H is `hashRun`. The codec at the
    key of a slot is a permutation that carries the data committed at the write the slot's key is a
    key of to the memory's word there (the one point of the key's permutation that the check touches;
    a transposition holds the rest). -/
def schemeRun (W : Widths) : Scheme where
  codec :=
    { encode := fun σ B => if h : σ < N*n then
        swap (dataRun M H0 passes sts slots (origin passes.flatten (σ % n))) (M ⟨σ,h⟩) B else B
      decode := fun σ E => if h : σ < N*n then
        swap (dataRun M H0 passes sts slots (origin passes.flatten (σ % n))) (M ⟨σ,h⟩) E else E
      decode_encode := fun σ B => by split <;> simp [swap_swap]
      encode_decode := fun σ E => by split <;> simp [swap_swap] }
  hash s w := if h : s < Z ∧ w < Q then (hashRun M H0 passes sts slots (⟨s,h.1⟩,⟨w,h.2⟩)).val else 0
  commit := cut C commit
  sample := fun coin n => baseDigits n samples coin
  widths := W

/-- **The prover the devices induce** on an execution, ONE prover for the run of the passes: at a
    write it commits, in C bits, to the data and salt of the device of the write's pass; at a read of
    pass p it names the block and answers with the digest that pass p's device put out; after pass
    p's sample coin it sends that pass's openings. -/
def inducedRun : Strategy :=
  scripted (passWidths (Widths.least N (N*n) Z D C O coins) passes)
    (passAnswer (fun u => cut C commit (dataRun M H0 passes sts slots u) (saltRun M H0 passes sts slots u))
      (passMessages M H0 passes sts O slots) 0)

/-- The verifier's coins in an execution: each key (its slot's word) and each read's seed, and after
    each pass its sample coin. -/
def coinsRun (i : Nat) : Nat := (passCoins (slotWord N n) (passMessages M H0 passes sts O slots) []).getD i 0

/-- **The run is accepted**: Core's graph over the passes, run against the prover the devices induce,
    under the execution's coins and with the execution's scheme, gives the verdict accept. -/
def runAccepted : Bool :=
  decide (passVerdict (schemeRun M H0 commit samples passes sts C slots (Widths.least N (N*n) Z D C O coins)) passes
    (inducedRun M H0 commit coins passes sts C O slots) (coinsRun M H0 passes sts O slots) = some [true])

/-- **The finder of pass p's break**: among the words opened, against the data and salt committed for the
    pass's reads. -/
def findPassBreak (p : Nat) (st : Stage N n R Z Q D k Load space b) : Option (Collision (Commits (cut C commit))) :=
  findOpenedBreak
    (fun i => dataRun M H0 passes sts slots (origin passes.flatten (keyRead st.dev st.z H0 (upTo passes p) slots (M,st.v) i)))
    (fun i => saltRun M H0 passes sts slots (origin passes.flatten (keyRead st.dev st.z H0 (upTo passes p) slots (M,st.v) i)))
    (cut C commit) R ((st.reveal (M,st.v) st.coin).map (· % 2^O))

theorem flatten_at (p : Nat) :
    passes.flatten = (passes.take p).flatten ++ (passes.getD p [] ++ (passes.drop (p+1)).flatten) := by
  conv => lhs; rw [← List.take_append_drop p passes]
  rw [List.flatten_append]
  congr 1
  cases h : passes[p]? with
  | none =>
    have := List.getElem?_eq_none_iff.mp h
    simp [List.getD_eq_getElem?_getD,h,List.drop_eq_nil_of_le this,List.drop_eq_nil_of_le (Nat.le_succ_of_le this)]
  | some es =>
    obtain ⟨lt,eq⟩ := List.getElem?_eq_some_iff.mp h
    rw [List.drop_eq_getElem_cons lt,eq]
    simp [List.getD_eq_getElem?_getD,h]

theorem keyCount_upTo (p : Nat) : keyCount (upTo passes p) ≤ keyCount passes.flatten := by
  rw [flatten_at passes p]
  simp only [upTo,keyCount,List.countP_append,List.countP_filter]
  have : (passes.take p).flatten.countP (fun x => x != Event.read && x != Event.read) =
      (passes.take p).flatten.countP (· != Event.read) := by congr 1; funext x; simp
  omega

/-- **The join over passes.** If the run of the prover the devices induce on Core's graph over the
    passes is accepted, then in every pass where the finder `findPassBreak` returns nothing, every read the
    pass's coin samples carries the pass's device's digest, and that digest is H of the encoding of the
    slot the read names. ONE execution, each coin below `coins`, the pass's seeds distinct and those of
    no read of an earlier pass. No assumption: each pass has R reads, the run at most n writes and
    re-keys; the wire carries every value at the least widths (`Widths.least`); break returned: the finder's. -/
theorem join_passes (lens : sts.length = passes.length) (reads : ∀ es ∈ passes, es.count .read = R)
    (room : keyCount passes.flatten ≤ n) (below : ∀ st ∈ sts, st.coin < coins)
    (ok : runAccepted M H0 commit samples coins passes sts C O slots = true)
    {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st)
    (distinct : Function.Injective st.z) (fresh : ∀ q st', q < p → sts[q]? = some st' → ∀ i j, st'.z j ≠ st.z i)
    (free : findPassBreak M H0 commit passes sts C O slots p st = none)
    (i : Fin R) (mem : i.val ∈ baseDigits R samples st.coin) :
    st.dev.right st.z H0 (upTo passes p) slots (M,st.v) i = true := by
  have pN : 0 < N := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have pn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have pD : 0 < D := (st.v i).pos
  have maps : (passMessages M H0 passes sts O slots).map (·.1) = passes := by
    apply List.ext_getElem?
    intro q
    simp only [passMessages,List.getElem?_map,List.getElem?_mapIdx]
    cases passes[q]? <;> rfl
  have wires : ∀ q ∈ passMessages M H0 passes sts O slots, q.1.count .read ≤ R ∧
      (∀ r, r < R → InWidth (Widths.least N (N*n) Z D C O coins).index [q.2.blk r]) ∧
      (∀ r, r < R → InWidth (Widths.least N (N*n) Z D C O coins).seed [q.2.sd r]) ∧
      (∀ r, InWidth (Widths.least N (N*n) Z D C O coins).digest [q.2.d r]) ∧ InWidth (Widths.least N (N*n) Z D C O coins).coin [q.2.coin] ∧
      InWidth (Widths.least N (N*n) Z D C O coins).opening (q.2.reveal q.2.coin) := fun q m => by
    obtain ⟨p',lt,rfl⟩ := List.mem_mapIdx.mp m
    have at' : sts[p']? = some sts[p'] := List.getElem?_eq_getElem (lens ▸ lt)
    simp only [at',Option.map_some,Option.getD_some]
    exact ⟨Nat.le_of_eq (reads _ (List.getElem_mem lt)),fun r _ => fits_width (Nat.mod_lt _ pN),
      fun r lt => fits_width (by simp [Stage.messages,seedOf,lt]),fun r => fits_width (Nat.mod_lt _ pD),
      fits_width (below _ (List.getElem_mem _)),fits_cut O _⟩
  have follows := follows_passes (W := Widths.least N (N*n) Z D C O coins) (R := R)
    (fun u => cut C commit (dataRun M H0 passes sts slots u) (saltRun M H0 passes sts slots u)) (slotWord N n) _
    (coinsRun M H0 passes sts O slots) (fun u => fits_cut C [commit _ _]) (fun j k => fits_width (slotWord_lt slots j k))
    (passMessages M H0 passes sts O slots) [] [] 0 (fun _ => rfl)
    (fun i w h => by simp [coinsRun,List.getD_eq_getElem?_getD,h]) wires
  rw [(List.flatMap_map (f := fun q : List Event × PassMessages => q.1) (g := wturns (Widths.least N (N*n) Z D C O coins))
    (l := passMessages M H0 passes sts O slots)).symm,maps] at follows
  have acc := (List.cons.inj (Option.some.inj ((follows_verdict _ _ _ _ _ follows).symm.trans (of_decide_eq_true ok)))).1
  have lt : p < passes.length := lens ▸ (List.getElem?_eq_some_iff.mp at_).1
  have opens := view_passes _ (slotWord N n) _ (origin passes.flatten) (passMessages M H0 passes sts O slots) [] [] {}
    (by funext u; rw [List.flatMap_def,maps]; rfl) ⟨rfl,by simp,by simp⟩ (by rw [maps]; exact acc) p passes[p]
    (st.messages M H0 O slots (upTo passes p)) (by simp [passMessages,List.getElem?_mapIdx,List.getElem?_eq_getElem lt,at_])
  have state : ∀ blk : Nat → Nat, passes[p].foldl (track blk)
      (drawn (((passMessages M H0 passes sts O slots).take p).flatMap (·.1)) [],[]) =
      (upTo passes p).foldl (track blk) ([],[]) := fun blk => by
    rw [List.flatMap_def,List.map_take,maps]
    show _ = ((passes.take p).flatten.filter (· != .read) ++ passes.getD p []).foldl (track blk) ([],[])
    rw [List.foldl_append,track_writes]
    simp [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem lt]
  have len : ((upTo passes p).foldl (track (named st.dev st.z H0 (upTo passes p) slots (M,st.v))) ([],[])).2.length = R := by
    rw [← state,length_tracked]; simpa using reads _ (List.getElem_mem lt)
  simp only [Stage.messages] at opens
  rw [state,len] at opens
  obtain ⟨r,B,s,E,rd,checks,memB,memS⟩ := opened_checks _ _ _ _ opens i.val mem
  have under : ((upTo passes p).foldl (track (named st.dev st.z H0 (upTo passes p) slots (M,st.v))) ([],[])).2[i.val]? =
      some (keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val) := by
    unfold keyUnder
    rw [List.getElem?_eq_getElem (by rw [len]; exact i.is_lt)]; rfl
  simp only [scriptReads,List.getElem?_mapIdx,under,Option.map_some,Option.some.injEq] at rd
  subst rd
  obtain ⟨⟨cm,h⟩,-⟩ := (Read.checks_iff _ _ _ _ _).mp checks
  by_cases e : B = dataRun M H0 passes sts slots (origin passes.flatten
      (keyRead st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val))
  · subst e
    have key : keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val =
        keyUnder (upTo passes p) (fun _ => named st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val) i.val :=
      keyUnder_congr _ _ _ _ rfl
    have slot : (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).slot (posOf (upTo passes p))
        (slotOf (upTo passes p) slots) i =
        ⟨slotWord N n (named st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val)
          (keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val),slotWord_lt slots _ _⟩ := by
      apply Fin.ext
      simp only [Had.slot,slotOf,posOf,key,named,slotWord,Nat.mod_mod]
    have keyMod : slotWord N n (named st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val)
        (keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val) % n =
        keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val := by
      have := keyUnder_lt (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val pn
        (Nat.le_trans (keyCount_upTo passes p) room)
      unfold slotWord
      rw [Nat.mul_add_mod_self_right,Nat.mod_mod,Nat.mod_eq_of_lt this]
    have first : (List.finRange R).find? (fun i' => st.z i' == st.z i) = some i := by
      cases f : (List.finRange R).find? (fun i' => st.z i' == st.z i) with
      | none => exact absurd (by simp) (List.find?_eq_none.mp f i (List.mem_finRange i))
      | some i' =>
        have := List.find?_some f
        rw [distinct (beq_iff_eq.mp this)]
    have pass : (sts.findIdx fun st' => (List.finRange R).any fun i' => st'.z i' == st.z i) = p := by
      obtain ⟨ltp,eq⟩ := List.getElem?_eq_some_iff.mp at_
      refine (List.findIdx_eq ltp).mpr ⟨?_,fun q ltq => ?_⟩
      · rw [eq]; exact List.any_eq_true.mpr ⟨i,List.mem_finRange i,by simp⟩
      · refine Bool.eq_false_iff.mpr fun yes => ?_
        obtain ⟨j,_,hj⟩ := List.any_eq_true.mp yes
        exact fresh q _ ltq (List.getElem?_eq_getElem _) i j (beq_iff_eq.mp hj)
    simp only [schemeRun,hashRun,seedOf,slotWord_lt slots,↓reduceDIte,keyMod,keyRead,swap,↓reduceIte,i.is_lt,
      Fin.is_lt,and_self,Fin.eta,pass,at_,hashOf,first,slot] at h
    simp only [Device.right,digestRight,decide_eq_true_eq]
    exact h
  · have : (findPassBreak M H0 commit passes sts C O slots p st).isSome = true :=
      findOpenedBreak_isSome i.is_lt memB memS e cm.symm
    simp [free] at this

/-- At a seed of pass p that no earlier pass has, the run's H is pass p's. ONE execution. -/
theorem hashRun_first {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st) (c : Fin Z × Fin Q)
    {i : Fin R} (own : st.z i = c.1) (before : ∀ q st', q < p → sts[q]? = some st' → ∀ j, st'.z j ≠ c.1) :
    hashRun M H0 passes sts slots c = hashOf st.dev st.z H0 (upTo passes p) slots (M,st.v) c := by
  obtain ⟨ltp,eq⟩ := List.getElem?_eq_some_iff.mp at_
  have pass : (sts.findIdx fun st' => (List.finRange R).any fun i' => st'.z i' == c.1) = p := by
    refine (List.findIdx_eq ltp).mpr ⟨?_,fun q ltq => ?_⟩
    · rw [eq]; exact List.any_eq_true.mpr ⟨i,List.mem_finRange i,by simp [own]⟩
    · refine Bool.eq_false_iff.mpr fun yes => ?_
      obtain ⟨j,_,hj⟩ := List.any_eq_true.mp yes
      exact before q _ ltq (List.getElem?_eq_getElem _) j (beq_iff_eq.mp hj)
  unfold hashRun
  simp only [pass,at_]

/-- At a seed no other pass has, the run's H is pass p's. ONE execution; no assumption. -/
theorem hashRun_only {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st) (c : Fin Z × Fin Q)
    (other : ∀ q st', q ≠ p → sts[q]? = some st' → ∀ j, st'.z j ≠ c.1) :
    hashRun M H0 passes sts slots c = hashOf st.dev st.z H0 (upTo passes p) slots (M,st.v) c := by
  obtain ⟨ltp,eq⟩ := List.getElem?_eq_some_iff.mp at_
  by_cases own : ∃ i, st.z i = c.1
  · obtain ⟨i,hi⟩ := own
    exact hashRun_first M H0 passes sts slots at_ c hi fun q st' lt hq => other q st' (Nat.ne_of_lt lt) hq
  · have no : (sts.findIdx fun st' => (List.finRange R).any fun i' => st'.z i' == c.1) = sts.length :=
      List.findIdx_eq_length.mpr fun st' m' => Bool.eq_false_iff.mpr fun yes => by
        obtain ⟨j,_,hj⟩ := List.any_eq_true.mp yes
        obtain ⟨q,ltq,rfl⟩ := List.getElem_of_mem m'
        by_cases qp : q = p
        · subst qp; exact own ⟨j,by rw [← eq]; exact beq_iff_eq.mp hj⟩
        · exact other q _ qp (List.getElem?_eq_getElem ltq) j (beq_iff_eq.mp hj)
    have miss : (List.finRange R).find? (fun i => st.z i == c.1) = Option.none :=
      List.find?_eq_none.mpr fun i _ hi => own ⟨i,beq_iff_eq.mp hi⟩
    unfold hashRun
    simp [no,hashOf,miss]

/-- **H answered as one function over the passes.** On an execution on which pass p's seeds are
    distinct, its device made no early call and no later pass's read has a seed it called H at (the
    seed events `runShort` counts), every answer the device got from H is the value of `hashRun`, the
    function the verifier checks the run with, but at the seed of an earlier pass's read. ONE
    execution; no assumption. At an earlier read's seed the device is answered by H0; `charged`
    answers it there by the run's H (`answers_are_hashRun_charged`). -/
theorem answers_are_hashRun {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st)
    (distinct : Function.Injective st.z)
    (none : early st.z (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)) = false)
    (later : ∀ q st', p < q → sts[q]? = some st' → ∀ j,
      ∀ e ∈ (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).hashed, st'.z j ≠ e.1.2.1) :
    ∀ e ∈ (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).hashed,
      (∀ q st', q < p → sts[q]? = some st' → ∀ j, st'.z j ≠ e.1.2.1) → e.2 = hashRun M H0 passes sts slots e.1.2 := by
  intro e m earlier
  rw [answers_are_hashOf st.dev st.z H0 (upTo passes p) slots distinct (M,st.v) none e m,
    hashRun_only M H0 passes sts slots at_ e.1.2 fun q st' ne hq j =>
      (Nat.lt_or_gt_of_ne ne).elim (fun lt => earlier q st' lt hq j) (fun gt => later q st' gt hq j e m)]

end

/-- One pass alone: its run is accepted and the finder `findPassBreak` returns nothing. The execution
    is x = ((M, v), coin). -/
def acceptedNoCollision {N n R Z Q D k Load space b : Nat} (dev : Device (N*n) R Z Q D k Load space b)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat)
    (reveal : Oracles (N*n) Q R D → Nat → List Nat) (samples coins : Nat) (events : List Event) (C O : Nat)
    (slots : 0 < N*n) (x : Oracles (N*n) Q R D × Nat) : Bool :=
  runAccepted x.1.1 H0 commit samples coins [events] [⟨dev,z,x.1.2,x.2,reveal⟩] C O slots &&
    (findPassBreak x.1.1 H0 commit [events] [⟨dev,z,x.1.2,x.2,reveal⟩] C O slots 0 ⟨dev,z,x.1.2,x.2,reveal⟩).isNone

end Constructions.ForcedReads
