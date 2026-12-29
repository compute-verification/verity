import constructions.ForcedReads.Rules
import constructions.ForcedReads.Join

/-! The writer of a pass, in a run of passes.

    A pass's writer (`Device.prior`) stands for the prover at the earlier writes. In a run it is the
    run's (`RunWriter`): the data and salt the device of the write's pass put out. Then the count's
    decode call is the inverse of the codec the verifier checks with (`writers_agree`), and the data of
    every write of the run is fixed before its key (`run_data_before_key`), from the hardware
    hypothesis on each pass's device alone (`run_causal`). ONE execution, or one pair. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

/-! Key numbers over a run's events. -/

theorem writeKey_filter : ∀ (a b : List Event) (u : Nat),
    writeKey (a.filter (· != .read) ++ b) u = writeKey (a ++ b) u
  | [], _, _ => rfl
  | .write _ :: _, _, 0 | .rekey _ :: _, _, 0 => rfl
  | .write _ :: a, b, u+1 | .rekey _ :: a, b, u+1 | .read :: a, b, u => by simpa [writeKey] using writeKey_filter a b u

theorem writeKey_append : ∀ (a b : List Event) (u : Nat), u < keyCount a → writeKey (a ++ b) u = writeKey a u
  | [], _, _, lt => by simp [keyCount] at lt
  | .write _ :: _, _, 0, _ | .rekey _ :: _, _, 0, _ => rfl
  | .write _ :: a, b, u+1, lt | .rekey _ :: a, b, u+1, lt | .read :: a, b, u, lt => by simpa [writeKey] using writeKey_append a b u (by simpa [keyCount] using lt)

theorem origins_filter : ∀ (a b : List Event) (ks : List (Nat × Nat)) (o : List Nat),
    origins (a.filter (· != .read) ++ b) ks o = origins (a ++ b) ks o
  | [], _, _, _ => rfl
  | .write _ :: a, b, _, _ | .rekey _ :: a, b, _, _ | .read :: a, b, _, _ => by simpa [origins] using origins_filter a b _ _

theorem length_origins : ∀ (es : List Event) (ks : List (Nat × Nat)) (o : List Nat),
    (origins es ks o).length = o.length + keyCount es
  | [], _, _ => rfl
  | .write _ :: es, _, o | .rekey _ :: es, _, o => by rw [origins,length_origins es]; simp [keyCount]; omega
  | .read :: es, ks, o => by rw [origins,length_origins es]; simp [keyCount]

theorem origin_append (a b : List Event) {u : Nat} (lt : u < keyCount a) : origin (a ++ b) u = origin a u := by
  unfold origin
  rw [origins_append a b [] [] rfl]
  obtain ⟨r,h⟩ := origins_prefix b (drawn a []) (origins a [] [])
  have len := length_origins a [] []
  rw [h,List.getD_eq_getElem?_getD,List.getElem?_append_left (by rw [len]; simpa using lt),
    ← List.getD_eq_getElem?_getD]

/-- The keys drawn when so many words are out are among the events' keys. -/
theorem keysBy_le : ∀ (es : List Event) (ℓ : Nat), keysBy es ℓ ≤ keyCount es
  | [], _ => Nat.le_refl _
  | .write _ :: es, ℓ => by
    have := keysBy_le es (ℓ-2); simp only [keysBy,keyCount,List.countP_cons] at this ⊢; split <;> simp <;> omega
  | .rekey _ :: es, ℓ => by
    have := keysBy_le es ℓ; simp only [keysBy,keyCount,List.countP_cons] at this ⊢; simp; omega
  | .read :: es, ℓ => by
    have := keysBy_le es (ℓ-2); simp only [keysBy,keyCount,List.countP_cons] at this ⊢; split <;> simp <;> omega

section
variable (passes : List (List Event))

theorem keyCount_take_succ (p : Nat) :
    keyCount (passes.take (p+1)).flatten = keyCount (passes.take p).flatten + keyCount (passes.getD p []) := by
  rw [List.take_add_one,List.flatten_append]
  cases h : passes[p]? <;> simp [keyCount,List.getD_eq_getElem?_getD,h]

theorem keyCount_take_mono {a b : Nat} (le : a ≤ b) :
    keyCount (passes.take a).flatten ≤ keyCount (passes.take b).flatten := by
  induction b with
  | zero => rw [Nat.le_zero.mp le]; exact Nat.le_refl _
  | succ b ih =>
    rcases Nat.lt_or_eq_of_le le with lt | rfl
    · exact Nat.le_trans (ih (by omega)) (by rw [keyCount_take_succ]; omega)
    · exact Nat.le_refl _

theorem keyCount_take_le (a : Nat) : keyCount (passes.take a).flatten ≤ keyCount passes.flatten := by
  have := keyCount_take_mono passes (Nat.le_max_left a passes.length)
  rwa [List.take_of_length_le (Nat.le_max_right a passes.length)] at this

theorem keyCount_upTo_eq (p : Nat) : keyCount (upTo passes p) = keyCount (passes.take (p+1)).flatten := by
  rw [keyCount_take_succ]
  simp only [upTo,keyCount,List.countP_append,List.countP_filter]
  congr 2; funext x; simp

/-- A key drawn by the end of a pass is, in the pass's events as the count takes them, a key of the
    write it is a key of in the run's, and drawn by a write there if it is in the run. -/
theorem origin_upTo {p u : Nat} (lt : u < keyCount (upTo passes p)) :
    origin (upTo passes p) u = origin passes.flatten u ∧ writeKey (upTo passes p) u = writeKey passes.flatten u := by
  have lt' : u < keyCount ((passes.take p).flatten ++ passes.getD p []) := by
    rw [keyCount_upTo_eq,keyCount_take_succ] at lt
    simpa [keyCount,List.countP_append] using lt
  rw [flatten_at passes p,← List.append_assoc,origin_append _ _ lt',writeKey_append _ _ _ lt']
  exact ⟨by unfold origin upTo; rw [origins_filter],writeKey_filter _ _ _⟩

/-- The pass of a key: the keys drawn before it are at most the key's number, and a key of the run
    is drawn by its end. -/
theorem passOf_ge (u : Nat) : keyCount (passes.take (passOf passes u)).flatten ≤ u := by
  cases h : passOf passes u with
  | zero => simp [keyCount]
  | succ q =>
    have := List.not_of_lt_findIdx (p := fun p => decide (u < keyCount (passes.take (p+1)).flatten))
      (xs := List.range passes.length) (i := q) (by unfold passOf at h; omega)
    simpa using this

theorem passOf_lt {u : Nat} (lt : u < keyCount passes.flatten) :
    passOf passes u < passes.length ∧ u < keyCount (passes.take (passOf passes u + 1)).flatten := by
  have pos : 0 < passes.length := Nat.pos_of_ne_zero fun h => by
    rw [List.length_eq_zero_iff.mp h] at lt; simp [keyCount] at lt
  have ex : ∃ x ∈ List.range passes.length, decide (u < keyCount (passes.take (x+1)).flatten) = true :=
    ⟨passes.length-1,List.mem_range.mpr (by omega),by
      rw [List.take_of_length_le (by omega)]; simpa using lt⟩
  have small := List.findIdx_lt_length_of_exists ex
  have := List.findIdx_getElem (w := small)
  rw [List.length_range] at small
  exact ⟨small,by simpa [passOf] using this⟩

theorem passOf_eq {p u : Nat} (lt : p < passes.length) (ge : keyCount (passes.take p).flatten ≤ u)
    (drawn : u < keyCount (passes.take (p+1)).flatten) : passOf passes u = p := by
  refine (List.findIdx_eq (by simpa using lt)).mpr ⟨by simpa using drawn,fun j ltj => ?_⟩
  have := keyCount_take_mono passes (show j+1 ≤ p by omega)
  simp; omega

theorem count_upTo {p : Nat} (lt : p < passes.length) : (upTo passes p).count .read = passes[p].count .read := by
  have none : ((passes.take p).flatten.filter (· != .read)).count .read = 0 :=
    List.count_eq_zero.mpr fun m => by simpa using (List.mem_filter.mp m).2
  rw [upTo,List.count_append,none]
  simp [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem lt]

end

section
variable {N n R Z Q D k Load space b : Nat}
variable (H0 : Fin Z × Fin Q → Fin D) (passes : List (List Event)) (sts : List (Stage N n R Z Q D k Load space b))
  (slots : 0 < N*n)

/-- **Each pass's writer is the run's.** At a write of an earlier pass, the writer of pass p gives the
    data and salt that the device of the write's pass put out (`dataRun`, `saltRun`); at a write of
    the pass itself, none: the data is the device's word. A writer is any function, so this
    restricts no device: it says which writer a pass of the run has. -/
def RunWriter : Prop :=
  ∀ (p : Nat) (st : Stage N n R Z Q D k Load space b), sts[p]? = some st → ∀ (M : Fin (N*n) → Fin Q) (u : Nat),
    st.dev.prior M u = if u < keyCount (passes.take p).flatten ∧ writeKey passes.flatten u = true then
      some (dataRun M H0 passes sts slots u,saltRun M H0 passes sts slots u) else none

/-- The writer of a pass writes the same on two memories when the run does at the earlier passes' writes. -/
private theorem prior_fixed {H0 : Fin Z × Fin Q → Fin D} {passes : List (List Event)} {sts : List (Stage N n R Z Q D k Load space b)}
    {slots : 0 < N*n} (writer : RunWriter H0 passes sts slots) {p : Nat} {st : Stage N n R Z Q D k Load space b}
    (at_ : sts[p]? = some st) {M M' : Fin (N*n) → Fin Q} {u : Nat}
    (same : u < keyCount (passes.take p).flatten → writeKey passes.flatten u = true →
      dataRun M H0 passes sts slots u = dataRun M' H0 passes sts slots u ∧ saltRun M H0 passes sts slots u = saltRun M' H0 passes sts slots u) :
    st.dev.prior M u = st.dev.prior M' u := by
  rw [writer p st at_ M u,writer p st at_ M' u]
  split
  · next c => rw [(same c.1 c.2).1,(same c.1 c.2).2]
  · rfl

/-- **In a run, data is fixed before its key.** The data and salt committed at any write of the run do
    not vary with the words under the write's own key or any key drawn after it, whatever each pass's
    device carried in of the words under the keys drawn before its pass. ONE pair of executions, the
    passes' coins the same. Hardware: `Hardware` of each pass's device, with the keys drawn before its
    pass. Each pass's writer is the run's. No other assumption: R reads a pass, at most n keys, and
    no pass's events, as the count takes them, begin with a read. -/
theorem run_data_before_key
    (hard : ∀ (p : Nat) (st : Stage N n R Z Q D k Load space b), sts[p]? = some st → st.dev.Hardware (upTo passes p) (keyCount (passes.take p).flatten))
    (writer : RunWriter H0 passes sts slots) (reads : ∀ es ∈ passes, es.count .read = R)
    (room : keyCount passes.flatten ≤ n) (starts : ∀ p, (upTo passes p).head? ≠ some .read) :
    ∀ u : Nat, u < keyCount passes.flatten → writeKey passes.flatten u = true →
      ∀ M M' : Fin (N*n) → Fin Q, (∀ σ : Fin (N*n), σ.val % n < u → M σ = M' σ) →
        dataRun M H0 passes sts slots u = dataRun M' H0 passes sts slots u ∧
          saltRun M H0 passes sts slots u = saltRun M' H0 passes sts slots u := by
  intro u
  induction u using Nat.strongRecOn with
  | _ u ih =>
    intro lt wk M M' same
    obtain ⟨small,drawn⟩ := passOf_lt passes lt
    have ge := passOf_ge passes u
    unfold dataRun saltRun
    cases hs : sts[passOf passes u]? with
    | none => simp
    | some st =>
      have inPass : u < keyCount (upTo passes (passOf passes u)) := by rw [keyCount_upTo_eq]; exact drawn
      have causal : st.dev.Causal (upTo passes (passOf passes u)) (keyCount (passes.take (passOf passes u)).flatten) :=
        ⟨hard _ st hs,fun A A' u' sm => prior_fixed writer hs fun lt' wk' =>
          ih u' (by omega) (Nat.lt_of_lt_of_le lt' (keyCount_take_le passes _)) wk' A A' sm⟩
      exact data_before_key st.dev st.z H0 (upTo passes (passOf passes u)) slots causal
        ((count_upTo passes small).trans (reads _ (List.getElem_mem small)))
        (Nat.le_trans (keyCount_upTo passes _) room) (starts _)
        ((origin_upTo passes inPass).2.trans wk) M M' (fun _ => ge) st.v same

/-- **In a run every pass's device is `Causal`**, given `Hardware` of each: its writer, the run's,
    writes data fixed before its key. -/
theorem run_causal
    (hard : ∀ (p : Nat) (st : Stage N n R Z Q D k Load space b), sts[p]? = some st → st.dev.Hardware (upTo passes p) (keyCount (passes.take p).flatten))
    (writer : RunWriter H0 passes sts slots) (reads : ∀ es ∈ passes, es.count .read = R)
    (room : keyCount passes.flatten ≤ n) (starts : ∀ p, (upTo passes p).head? ≠ some .read)
    {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st) :
    st.dev.Causal (upTo passes p) (keyCount (passes.take p).flatten) :=
  ⟨hard p st at_,fun M M' u same => prior_fixed writer at_ fun lt wk =>
    run_data_before_key H0 passes sts slots hard writer reads room starts u (Nat.lt_of_lt_of_le lt (keyCount_take_le passes _)) wk M M' same⟩

/-- A write's data in a run is a block: a word below Q, read modulo Q. -/
theorem dataRun_mod (M : Fin (N*n) → Fin Q) (u : Nat) :
    dataRun M H0 passes sts slots u % Q = dataRun M H0 passes sts slots u := by
  unfold dataRun
  cases sts[passOf passes u]? <;> simp [dataAt,Device.dataWord]

/-- **The count's decode is the run's codec.** In every pass, what a decode call made when the device
    has put out some of its words returns at a pair's word (`Device.decodes`) is the data the run's
    codec carries to that word (`schemeRun`: the data of the device of the pass that made the write).
    ONE execution. Each pass's writer is the run's; `written`: every key of the run is a key of a
    write's data (no re-key of a block never written). -/
theorem writers_agree (M : Fin (N*n) → Fin Q) (writer : RunWriter H0 passes sts slots)
    (lens : sts.length = passes.length)
    (written : ∀ u, u < keyCount passes.flatten → writeKey passes.flatten (origin passes.flatten u) = true)
    {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st)
    (sent : List Nat) (σ : Fin (N*n)) (B : Nat)
    (pre : sent <+: (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).sent)
    (dec : st.dev.decodes (upTo passes p) M sent σ = some B) :
    B = dataRun M H0 passes sts slots (origin passes.flatten (σ.val % n)) := by
  have ltp : p < passes.length := lens ▸ (List.getElem?_eq_some_iff.mp at_).1
  unfold Device.decodes at dec
  split at dec
  rotate_left
  · cases dec
  next c =>
  have inPass : σ.val % n < keyCount (upTo passes p) := Nat.lt_of_lt_of_le c.2 (keysBy_le _ _)
  have inRun : σ.val % n < keyCount passes.flatten := Nat.lt_of_lt_of_le inPass (keyCount_upTo passes p)
  have le := origin_le passes.flatten (σ.val % n)
  have wk := written _ inRun
  rw [(origin_upTo passes inPass).1] at dec
  generalize origin passes.flatten (σ.val % n) = o at dec le wk ⊢
  simp only [Device.dataWord,writer p st at_ M o,wk,and_true,Option.some.injEq] at dec
  subst dec
  by_cases old : o < keyCount (passes.take p).flatten
  · simp [old,dataRun_mod]
  · have own : passOf passes o = p := passOf_eq passes ltp (by omega) (by rw [← keyCount_upTo_eq]; omega)
    have wk' : writeKey (upTo passes p) o = true := ((origin_upTo passes (by omega)).2).trans wk
    have out : writeAt (upTo passes p) o + 2 ≤ sent.length := by
      rcases Nat.lt_or_ge (writeAt (upTo passes p) o + 1) sent.length with h | h
      · exact h
      · have := keysBy_write (upTo passes p) o sent.length wk' h; omega
    obtain ⟨t,ht⟩ := pre
    simp only [old,↓reduceIte,dataRun,own,at_,Option.map_some,Option.getD_some,dataAt,Device.dataWord,
      writer p st at_ M o,wk,and_true,← ht]
    rw [List.getD_eq_getElem?_getD,List.getD_eq_getElem?_getD,List.getElem?_append_left (by omega)]

end

end Constructions.ForcedReads
