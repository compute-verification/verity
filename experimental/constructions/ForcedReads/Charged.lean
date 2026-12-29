import constructions.ForcedReads.Runs
import constructions.ForcedReads.Earlier

/-! H at an earlier pass's seed, answered by the run's H. A pass's device `charged` loads where the
    device it runs calls H at an earlier read's seed; the device it runs then gets, at every call, the
    value of `hashRun` of the run with `charged` in the pass. ONE execution. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

section
variable {N n R Z Q D k Load space b J : Nat}
variable (M : Fin (N*n) → Fin Q) (H0 : Fin Z × Fin Q → Fin D) (passes : List (List Event)) (slots : 0 < N*n)
  {Load' : Nat} (sts : List (Stage N n R Z Q D k Load' space b))
  (sd : Fin J → Option (Fin Z)) (sl : (Fin (N*n) → Fin Q) → Fin J → Fin (N*n)) (dg : Fin J → Fin D)

/-- `sd`, `sl`, `dg` list the reads of the passes before p: each entry is the seed of such a read, the
    slot it names on M and its digest, and every such read's seed is an entry. -/
def Lists (p : Nat) : Prop :=
  (∀ j s, sd j = some s → ∃ q st i, q < p ∧ sts[q]? = some st ∧ st.z i = s ∧
    sl M j = (st.dev.ends st.z H0 (upTo passes q) slots (M,st.v)).slot (posOf (upTo passes q))
      (slotOf (upTo passes q) slots) i ∧ dg j = st.v i) ∧
  (∀ q st, q < p → sts[q]? = some st → ∀ i, ∃ j, sd j = some (st.z i))

/-- No two reads of the passes before p share a seed. -/
def Apart (p : Nat) : Prop :=
  ∀ q q' st st' i i', q < p → q' < p → sts[q]? = some st → sts[q']? = some st' → st.z i = st'.z i' → q = q' ∧ i = i'

/-- **The run's H at an earlier read's seed** is that read's digest at the word of its slot, H0 at any
    other word, when the entries list the earlier reads and their seeds are apart. ONE execution. -/
theorem earlier_table {p : Nat} (lists : Lists M H0 passes slots sts sd sl dg p) (apart : Apart sts p)
    (c : Fin Z × Fin Q) (j : Fin J) (at_ : earlierAt sd c = some j) :
    hashRun M H0 passes sts slots c = if c.2 = M (sl M j) then dg j else H0 c := by
  have hj : sd j = some c.1 := by have := List.find?_some at_; simpa using this
  obtain ⟨q,st,i,lt,hq,hz,hsl,hdg⟩ := lists.1 j c.1 hj
  rw [hashRun_first M H0 passes sts slots hq c hz fun q' st' lt' hq' i' eq =>
    Nat.ne_of_lt lt' (apart q' q st' st i' i (Nat.lt_trans lt' lt) lt hq' hq (eq.trans hz.symm)).1]
  have find : (List.finRange R).find? (fun i' => st.z i' == c.1) = some i := by
    cases f : (List.finRange R).find? (fun i' => st.z i' == c.1) with
    | none => exact absurd (by simp [hz]) (List.find?_eq_none.mp f i (List.mem_finRange i))
    | some i' =>
      have := List.find?_some f
      rw [(apart q q st st i' i lt lt hq hq ((beq_iff_eq.mp this).trans hz.symm)).2]
  simp only [hashOf,find,hsl,hdg]

/-- **Every answer is the run's H** (what `answers_are_hashRun` leaves open). In the run `sts`, pass p's
    device is `charged` of `st.dev`, with entries that list the earlier reads, whose seeds are apart.
    On an execution on which pass p's seeds are distinct, `st.dev` answered at earlier reads' seeds by
    the run's H makes no early call, and no later pass's read has a seed it called H at, every answer
    `st.dev` gets is `hashRun` of `sts`. ONE execution; b > 0. -/
theorem answers_are_hashRun_charged {p : Nat} {st : Stage N n R Z Q D k Load space b} (pos : 0 < b)
    (sts : List (Stage N n R Z Q D k (Load + J*Q) space b))
    (at_ : sts[p]? = some ⟨st.dev.charged sd sl dg H0 (posOf (upTo passes p)),st.z,st.v,st.coin,st.reveal⟩)
    (lists : Lists M H0 passes slots sts sd sl dg p) (apart : Apart sts p) (distinct : Function.Injective st.z)
    (none : early st.z (st.dev.endsEarlier sd sl dg H0 st.z (upTo passes p) slots (M,st.v)) = false)
    (later : ∀ q st', p < q → sts[q]? = some st' → ∀ j,
      ∀ e ∈ (st.dev.endsEarlier sd sl dg H0 st.z (upTo passes p) slots (M,st.v)).hashed, st'.z j ≠ e.1.2.1) :
    ∀ e ∈ (st.dev.endsEarlier sd sl dg H0 st.z (upTo passes p) slots (M,st.v)).hashed,
      e.2 = hashRun M H0 passes sts slots e.1.2 := by
  intro e m
  have m' := m
  unfold Device.endsEarlier at m'
  rcases hashed_from _ _ _ _ _ {} e m' with m' | ⟨pre,c,rest,sent,rfl⟩
  · simp at m'
  cases ha : earlierAt sd c with
  | some j =>
    rw [charged_answer st.dev sd sl dg H0 st.z (upTo passes p) slots pos (M,st.v) pre c ha]
    exact (earlier_table M H0 passes slots sts sd sl dg lists apart c j ha).symm
  | none =>
    have plain : hashEarlier st.dev sd sl dg H0 st.z (upTo passes p) slots (M,st.v) pre c =
        hashAt (posOf (upTo passes p)) (slotOf (upTo passes p) slots) (M,st.v) st.z H0 pre c := by
      simp [hashEarlier,withExtra,earlierCall,ha]
    rw [plain] at m ⊢
    have fst : (hashAt (posOf (upTo passes p)) (slotOf (upTo passes p) slots) (M,st.v) st.z H0 pre c).1.2 = c := by
      unfold hashAt; split <;> rfl
    rw [fst,hashRun_only M H0 passes sts slots at_ c fun q st' ne hq i eq => ?_]
    · simp only
      unfold hashAt hashOf
      cases hr : resolve (posOf (upTo passes p)) st.z pre c.1 with
      | none =>
        cases hf : (List.finRange R).find? (fun i => st.z i == c.1) with
        | none => rfl
        | some i =>
          exfalso
          have : early st.z (st.dev.endsEarlier sd sl dg H0 st.z (upTo passes p) slots (M,st.v)) = true :=
            List.any_eq_true.mpr ⟨i,List.mem_finRange i,
              List.any_eq_true.mpr ⟨(Option.none,c),List.mem_map.mpr ⟨_,m,by simp [hashAt,hr]⟩,
                by simpa using List.find?_some hf⟩⟩
          rw [none] at this; cases this
      | some i =>
        obtain ⟨named,eq⟩ := resolve_some hr
        have first : (List.finRange R).find? (fun i' => st.z i' == c.1) = some i := by
          cases f : (List.finRange R).find? (fun i' => st.z i' == c.1) with
          | none => exact absurd (by simp [eq]) (List.find?_eq_none.mp f i (List.mem_finRange i))
          | some i' =>
            have := List.find?_some f
            rw [distinct ((beq_iff_eq.mp this).trans eq.symm)]
        have slot : ((st.dev.charged sd sl dg H0 (posOf (upTo passes p))).ends st.z H0 (upTo passes p) slots
            (M,st.v)).slot (posOf (upTo passes p)) (slotOf (upTo passes p) slots) i =
            slotOf (upTo passes p) slots i (pre.getD (posOf (upTo passes p) i) 0) := by
          unfold Had.slot
          rw [(charged_run st.dev sd sl dg H0 st.z (upTo passes p) slots (M,st.v)).1]
          rw [show (st.dev.endsEarlier sd sl dg H0 st.z (upTo passes p) slots (M,st.v)).sent = pre ++ rest from sent,
            List.getD_eq_getElem?_getD,List.getD_eq_getElem?_getD,List.getElem?_append_left named]
        simp only [first,slot]
    · rcases Nat.lt_or_gt_of_ne ne with lt | gt
      · obtain ⟨j,hj⟩ := lists.2 q st' lt hq i
        have := List.find?_eq_none.mp ha j (List.mem_finRange j)
        simp [hj,eq] at this
      · exact later q st' gt hq i _ m (by rw [eq,fst])

end

/-! The run in which every pass's device is `charged`, with the entries of the passes before it. -/

section
variable {N n R Z Q D k Load space b : Nat}
variable (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
  (H0 : Fin Z × Fin Q → Fin D) (slots : 0 < N*n) (digests : 0 < D)

/-- The seeds of the reads of the passes h, pass-major, R a pass: entry j is read j mod R of pass j / R. -/
def histSeeds (h : List (Pass R Z D)) (j : Fin (events.length * R)) : Option (Fin Z) :=
  if hi : j.val % R < R then (h[j.val / R]?).map fun y => y.1 ⟨j.val % R,hi⟩ else none

def histDigests (h : List (Pass R Z D)) (j : Fin (events.length * R)) : Fin D :=
  if hi : j.val % R < R then ((h[j.val / R]?).map fun y => y.2.1 ⟨j.val % R,hi⟩).getD ⟨0,digests⟩ else ⟨0,digests⟩

/-- **The charged devices.** The device of the passes h is `charged` of `dev h`, with the earlier reads
    as entries: their seeds, their digests, and the slots they name, by the charged devices of the
    passes before. One more value of `Load` for each (earlier read, word), P·R·Q in all. -/
def chargedFam (h : List (Pass R Z D)) : Device (N*n) R Z Q D k (Load + events.length * R * Q) space b :=
  (dev h).charged (histSeeds events h) (fun M j =>
      if hq : j.val / R < h.length then
        if hi : j.val % R < R then
          ((chargedFam (h.take (j.val / R))).ends h[j.val/R].1 H0 (upTo events (j.val/R)) slots (M,h[j.val/R].2.1)).slot
            (posOf (upTo events (j.val/R))) (slotOf (upTo events (j.val/R)) slots) ⟨j.val % R,hi⟩
        else ⟨0,slots⟩
      else ⟨0,slots⟩)
    (histDigests events digests h) H0 (posOf (upTo events h.length))
termination_by h.length
decreasing_by simp; omega

/-- The slots the earlier reads name, by the charged devices of the passes before. -/
def histSlots (h : List (Pass R Z D)) (M : Fin (N*n) → Fin Q) (j : Fin (events.length * R)) : Fin (N*n) :=
  if hq : j.val / R < h.length then
    if hi : j.val % R < R then
      ((chargedFam events dev H0 slots digests (h.take (j.val / R))).ends h[j.val/R].1 H0 (upTo events (j.val/R)) slots
        (M,h[j.val/R].2.1)).slot (posOf (upTo events (j.val/R))) (slotOf (upTo events (j.val/R)) slots) ⟨j.val % R,hi⟩
    else ⟨0,slots⟩
  else ⟨0,slots⟩

theorem chargedFam_eq (h : List (Pass R Z D)) :
    chargedFam events dev H0 slots digests h = (dev h).charged (histSeeds events h) (histSlots events dev H0 slots digests h)
      (histDigests events digests h) H0 (posOf (upTo events h.length)) := by
  rw [chargedFam]; rfl

variable (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat)

theorem stagesOf_get {ys : List (Pass R Z D)} {q : Nat} (lt : q < ys.length) :
    (stagesOf (chargedFam events dev H0 slots digests) reveal ys)[q]? =
      some ⟨chargedFam events dev H0 slots digests (ys.take q),ys[q].1,ys[q].2.1,ys[q].2.2,reveal (ys.take q)⟩ := by
  simp [stagesOf,List.getElem?_mapIdx,List.getElem?_eq_getElem lt]

/-- The entries of pass p list the reads of the passes before it. ONE execution. -/
theorem hist_lists (M : Fin (N*n) → Fin Q) {ys : List (Pass R Z D)} (lens : ys.length = events.length) {p : Nat}
    (lp : p < ys.length) :
    Lists M H0 events slots (stagesOf (chargedFam events dev H0 slots digests) reveal ys) (histSeeds events (ys.take p))
      (histSlots events dev H0 slots digests (ys.take p)) (histDigests events digests (ys.take p)) p := by
  refine ⟨fun j s hj => ?_,fun q st lt hq i => ?_⟩
  · unfold histSeeds at hj
    split at hj
    · next hi =>
      cases hy : (ys.take p)[j.val / R]? with
      | none => simp [hy] at hj
      | some y =>
        obtain ⟨lt',eq⟩ := List.getElem?_eq_some_iff.mp hy
        have lq : j.val / R < p := by have := lt'; simp at this; omega
        have yq : y = ys[j.val / R] := by rw [← eq,List.getElem_take]
        subst yq
        simp only [hy,Option.map_some,Option.some.injEq] at hj
        refine ⟨_,_,⟨j.val % R,hi⟩,lq,stagesOf_get events dev H0 slots digests reveal (by omega),hj,?_,?_⟩
        · simp only [histSlots,lt',hi,↓reduceDIte,List.take_take,Nat.min_eq_left (Nat.le_of_lt lq),List.getElem_take]
        · simp [histDigests,hi,hy]
    · simp at hj
  · obtain ⟨lt',rfl⟩ := stagesOf_at (chargedFam events dev H0 slots digests) reveal hq
    have r0 : 0 < R := Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
    have jl : q * R + i.val < events.length * R := by
      have : (q+1) * R ≤ events.length * R := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.succ_mul] at this; have := i.isLt; omega
    have dv : (q * R + i.val) / R = q := by
      rw [Nat.add_comm,Nat.add_mul_div_right _ _ r0,Nat.div_eq_of_lt i.isLt,Nat.zero_add]
    have md : (q * R + i.val) % R = i.val := by
      rw [Nat.add_comm,Nat.add_mul_mod_self_right,Nat.mod_eq_of_lt i.isLt]
    refine ⟨⟨q * R + i.val,jl⟩,?_⟩
    have tk : (ys.take p)[q]? = some ys[q] := by
      rw [List.getElem?_take_of_lt lt]; exact List.getElem?_eq_getElem lt'
    simp [histSeeds,dv,md,i.isLt,tk]

/-- The reads of the passes before p are apart when no such pass's seeds clash or repeat an earlier
    pass's: the seed events `runShort` counts. ONE execution. -/
theorem hist_apart {ys : List (Pass R Z D)} {p : Nat}
    (fresh : ∀ q (lq : q < ys.length), q < p → clash ys[q].1 = false ∧ reused (ys.take q) ys[q] = false) :
    Apart (stagesOf (chargedFam events dev H0 slots digests) reveal ys) p := by
  have stage : ∀ {q st}, (stagesOf (chargedFam events dev H0 slots digests) reveal ys)[q]? = some st →
      ∃ lq : q < ys.length, st.z = ys[q].1 := fun hq => by
    obtain ⟨lq,rfl⟩ := stagesOf_at (chargedFam events dev H0 slots digests) reveal hq
    exact ⟨lq,rfl⟩
  have sep : ∀ q q' (lq : q < ys.length) (lq' : q' < ys.length) i i', q < q' → q' < p → ys[q].1 i ≠ ys[q'].1 i' :=
    fun q q' lq lq' i i' lt lt' eq => by
      have := (fresh q' lq' lt').2
      simp only [reused,List.any_eq_false,List.contains_eq_mem,decide_eq_true_eq] at this
      refine this i' (List.mem_finRange _) (List.mem_flatMap.mpr ⟨ys[q],?_,List.mem_map.mpr ⟨i,List.mem_finRange _,eq⟩⟩)
      exact List.mem_iff_getElem.mpr ⟨q,by simp; omega,by simp⟩
  intro q q' st st' i i' lq lq' hq hq' eq
  obtain ⟨l1,z1⟩ := stage hq
  obtain ⟨l2,z2⟩ := stage hq'
  rw [z1,z2] at eq
  rcases Nat.lt_trichotomy q q' with lt | rfl | gt
  · exact absurd eq (sep q q' l1 l2 i i' lt lq')
  · exact ⟨rfl,distinct_of_no_clash (fresh q l1 lq).1 eq⟩
  · exact absurd eq.symm (sep q' q l2 l1 i' i gt lq)

/-- **Every answer is the run's H, in the charged run.** In pass p of the run of the charged devices,
    `dev` of the passes before, answered at earlier reads' seeds by the run's H, gets at every call the
    value of `hashRun`, the H the verifier checks the run with; `charged` puts out the words it puts out
    (`charged_run`). Off the seed events: the seeds of the passes up to p do not clash or repeat an
    earlier pass's, and `dev` made no early call and called H at no later pass's seed. ONE execution;
    b > 0. -/
theorem charged_answers (pos : 0 < b) (M : Fin (N*n) → Fin Q) {ys : List (Pass R Z D)} (lens : ys.length = events.length)
    {p : Nat} (lp : p < ys.length)
    (fresh : ∀ q (lq : q < ys.length), q < p → clash ys[q].1 = false ∧ reused (ys.take q) ys[q] = false)
    (distinct : Function.Injective ys[p].1)
    (none : early ys[p].1 ((dev (ys.take p)).endsEarlier (histSeeds events (ys.take p))
      (histSlots events dev H0 slots digests (ys.take p)) (histDigests events digests (ys.take p)) H0 ys[p].1
      (upTo events p) slots (M,ys[p].2.1)) = false)
    (later : ∀ q (lq : q < ys.length), p < q → ∀ j, ∀ e ∈ ((dev (ys.take p)).endsEarlier (histSeeds events (ys.take p))
      (histSlots events dev H0 slots digests (ys.take p)) (histDigests events digests (ys.take p)) H0 ys[p].1
      (upTo events p) slots (M,ys[p].2.1)).hashed, ys[q].1 j ≠ e.1.2.1) :
    ∀ e ∈ ((dev (ys.take p)).endsEarlier (histSeeds events (ys.take p))
      (histSlots events dev H0 slots digests (ys.take p)) (histDigests events digests (ys.take p)) H0 ys[p].1
      (upTo events p) slots (M,ys[p].2.1)).hashed,
      e.2 = hashRun M H0 events (stagesOf (chargedFam events dev H0 slots digests) reveal ys) slots e.1.2 := by
  have len : (ys.take p).length = p := by simp; omega
  refine answers_are_hashRun_charged M H0 events slots _ _ _ (st := ⟨dev (ys.take p),ys[p].1,ys[p].2.1,ys[p].2.2,
    reveal (ys.take p)⟩) pos _ ?_ (hist_lists events dev H0 slots digests reveal M lens lp)
    (hist_apart events dev H0 slots digests reveal fresh) distinct none fun q st' lt hq j e m => ?_
  · rw [stagesOf_get events dev H0 slots digests reveal lp,chargedFam_eq,len]
  · obtain ⟨lq,rfl⟩ := stagesOf_at (chargedFam events dev H0 slots digests) reveal hq
    exact later q lq lt j e m

/-- **The headline, for a device that also queries H at earlier passes' seeds.** The headline's count
    for the charged devices, read off `dev`: each pass's device is `dev` of the passes before, answered
    by the run's H at every seed (`charged_answers`), each call at an earlier read's seed charged as a
    load of b bits (`charged_run`). The bound is the headline's; its loads are `dev`'s loads and its
    calls at earlier reads' seeds; F bounds `dev`'s forward calls answered so; the seed events are the
    charged devices', and so is the finder's success κ. A COUNT over executions; the headline's
    hypotheses, on `dev`. -/
theorem headline_charged (commit : Nat → Nat → Nat) (samples coins C O : Nat)
    (credit : List (Pass R Z D) → Fin (N*n) → Bool) (K F a e s : Nat)
    (family : List (Fin (N*n) → Fin Q))
    (whole : ∀ h, Whole (fun σ => credit h σ || decide (σ ∈ (dev h).opens)) family)
    (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit h σ = true →
      (dev h).decodes (upTo events h.length) M sent σ = (dev h).decodes (upTo events h.length) M' sent σ)
    (timed : ∀ h, (dev h).Timed)
    (Y : Nat) {κ : Nat} (opened : ∀ h, (dev h).opens.length ≤ Y)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (work : ∀ h z x, (callsEarlier (dev h) (histSeeds events h) (histSlots events dev H0 slots digests h)
      (histDigests events digests h) H0 z (upTo events h.length) slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : ∀ h, (dev h).steps+1 ≤ 2^a) (pos : 0 < b)
    (succeeds : hits (product family (seqs (passes R Z D coins) events.length))
      (Finder.Finds (findBreak events (chargedFam events dev H0 slots digests) H0 commit reveal C O slots)) ≤ κ) :
    (product family (seqs (passes R Z D coins) events.length)).countP (fun w =>
        runShort events (chargedFam events dev H0 slots digests) H0 commit reveal samples coins C O slots credit
          K F a e s w.1 w.2) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) + κ * (D * 2^s * Z) :=
  charge_short events _ H0 commit reveal samples coins C O slots credit K F a e s family (headline_unbroken events
    (chargedFam events dev H0 slots digests) H0 commit reveal samples coins C O slots credit K F a e s family (fun h => by rw [chargedFam_eq]; exact whole h)
    (fun h M m M' m' => by rw [chargedFam_eq]; exact fixed h M m M' m')
    (fun h => by rw [chargedFam_eq]; exact timed h) Y (fun h => by rw [chargedFam_eq]; exact opened h) reads room
    (fun h z x => by
      rw [chargedFam_eq,(charged_run (dev h) _ _ _ H0 z (upTo events h.length) slots x).2.2.2]
      exact work h z x)
    word (fun h => by rw [chargedFam_eq]; exact count h) digests pos) succeeds

end

end Constructions.ForcedReads
