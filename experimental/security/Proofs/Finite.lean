module

public import verity.math.Sums
public import verity.protocols.Message
public import security.Definitions.Finite

@[expose] public section

namespace Verity
variable {Run : Type}
namespace hits
theorem restrict (runs : List Run) (event : Run → Prop) :
    hits runs event = hits runs (fun w => w ∈ runs ∧ event w) := by
  apply List.countP_congr
  intro w mem
  simp [mem]

theorem count (runs : List Run) {event : Run → Prop} (test : Run → Bool)
    (agrees : ∀ w, event w ↔ test w = true) :
    hits runs event = runs.countP test := by
  unfold hits
  congr 1
  funext w
  apply Bool.eq_iff_iff.mpr
  simpa only [decide_eq_true_eq] using agrees w

theorem sumBy (runs : List Run) (event : Run → Prop) [DecidablePred event] :
    hits runs event = runs.sumBy (fun x => if event x then 1 else 0) := by
  rw [count _ (fun x => decide (event x)) (by simp), ← List.sumBy_indicator]
  simp only [decide_eq_true_eq]

theorem mono (runs : List Run) {a b : Run → Prop} (sub : ∀ w, a w → b w) :
    hits runs a ≤ hits runs b := by
  apply List.countP_mono_left
  simpa only [decide_eq_true_eq] using fun w (_ : w ∈ runs) => sub w

/-- Count raw choices through a decoder. Distinct raw inputs that decode
    to the same value keep their full multiplicity. -/
theorem of_decode {A : Type} {raw : List Run} {values : List A} {decode : Run → Option A}
    (law : raw.map decode = values.map some) {event : Run → Prop} {property : A → Prop}
    (step : ∀ x ∈ raw, ∀ a ∈ values, decode x = some a → event x → property a) :
    hits raw event ≤ hits values property := by
  classical
  let good := fun y : Option A => ∃ a, y = some a ∧ property a
  have count : hits raw (fun x => good (decode x)) = hits values property := by
    have h := congrArg (fun l => hits l good) law
    simp only [hits,List.countP_map] at h
    refine h.trans ?_
    apply List.countP_congr
    intro a _
    simp [good]
  rw [← count,restrict raw event]
  refine mono _ ?_
  rintro x ⟨hx,yes⟩
  have m := List.mem_map_of_mem (f := decode) hx
  rw [law] at m
  obtain ⟨a,ha,eq⟩ := List.mem_map.mp m
  exact ⟨a,eq.symm,step x hx a ha eq.symm yes⟩

theorem split (runs : List Run) {a b c : Run → Prop} (cover : ∀ w, a w → b w ∨ c w) :
    hits runs a ≤ hits runs b + hits runs c := by
  apply Nat.le_trans (mono runs cover)
  unfold hits
  induction runs with
  | nil => simp
  | cons w ws ih =>
    simp only [List.countP_cons, decide_eq_true_eq]
    by_cases hb : b w <;> by_cases hc : c w <;> simp [hb,hc] at ih ⊢ <;> omega

theorem union {I : Type} (runs : List Run) (indices : List I)
    (event : I → Run → Prop) (η : I → Nat)
    (small : ∀ i ∈ indices, hits runs (event i) ≤ η i) :
    hits runs (fun w => ∃ i ∈ indices, event i w) ≤ (indices.map η).sum := by
  induction indices with
  | nil => simp [hits]
  | cons i is ih =>
    rw [List.forall_mem_cons] at small
    simp only [List.map_cons, List.sum_cons]
    exact Nat.le_trans (split runs (fun w h => by simpa using h))
      (Nat.add_le_add small.1 (ih small.2))

/-- A second check may depend on the first transcript. Its bound must
    hold for every surviving prefix on the full list of fresh choices.
    An inactive suffix gets the full length, hence no extra credit. -/
theorem sequential {R : Type} (runs : List Run) (fresh : List R)
    (first : Run → Prop) (one : Run × R → Prop) {k l : Nat}
    (before : hits runs first ≤ k)
    (requires : ∀ w, one w → first w.1)
    (after : ∀ x, first x → hits fresh (fun y => one (x,y)) ≤ l) :
    hits (runs.flatMap fun x => fresh.map (Prod.mk x)) one ≤ k * l := by
  classical
  refine Nat.le_trans ?_ (Nat.mul_le_mul_right l before)
  clear before
  induction runs with
  | nil => simp [hits]
  | cons x xs ih =>
    have step : hits fresh (fun y => one (x,y)) ≤ (if first x then l else 0) := by
      split
      · exact after x ‹_›
      · have absent (y : R) : ¬one (x,y) := fun yes => ‹¬first x› (requires _ yes)
        simp [hits,absent]
    unfold hits at *
    rw [List.flatMap_cons,List.countP_append,List.countP_map,List.countP_cons,
      Nat.add_mul,Nat.add_comm]
    by_cases hx : first x <;> simpa [Function.comp_def,hx] using Nat.add_le_add ih step
end hits
end Verity
namespace Verity.Accounting

variable {W A B : Type} {E : W → Prop} {f : W → A} {g : W → B} {n m : Nat}

theorem possibilities.pair (left : possibilities E f n) (right : possibilities E g m) :
    possibilities E (fun w => (f w,g w)) (n*m) := by
  obtain ⟨xs,bx,hx⟩ := left
  obtain ⟨ys,by',hy⟩ := right
  refine ⟨xs.flatMap (fun x => ys.map (Prod.mk x)),?_,?_⟩
  · have size (zs : List A) :
        (zs.flatMap fun x => ys.map (Prod.mk x)).length = zs.length * ys.length := by
      induction zs with
      | nil => simp
      | cons _ _ ih => simp [ih,Nat.succ_mul,Nat.add_comm]
    rw [size]
    exact Nat.mul_le_mul bx by'
  · exact fun w h => List.mem_flatMap.mpr ⟨_,hx w h,List.mem_map_of_mem (hy w h)⟩

/-- For counting success we list distinct worlds. Several worlds may
    yield the same observation, but at most one of them can be good if
    the observation determines the world on the event. -/
theorem possibilities.count (h : possibilities E f n) (worlds : List W) (unique : worlds.Nodup)
    (inject : ∀ u v, E u → E v → f u = f v → u = v) :
    hits worlds E ≤ n := by
  classical
  obtain ⟨xs,b,mem⟩ := h
  let good := worlds.filter fun w => decide (E w)
  have isGood {w : W} (hw : w ∈ good) : E w := of_decide_eq_true (List.mem_filter.mp hw).2
  have nd : good.Nodup := unique.sublist List.filter_sublist
  have distinct : (good.map f).Nodup := by
    apply List.pairwise_map.mpr
    exact nd.imp_of_mem fun hu hv ne eq => ne (inject _ _ (isGood hu) (isGood hv) eq)
  have sub : good.map f ⊆ xs := by
    intro a ha
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp ha
    exact mem _ (isGood hw)
  have size := distinct.length_le_of_subset sub
  rw [List.length_map] at size
  unfold hits
  rw [List.countP_eq_length_filter]
  exact Nat.le_trans size b

/-- Two descriptions of one observation on the same runs.
    No probabilistic independence is required. -/
theorem possibilities.min_bits (left : possibilities E f (2^n)) (right : possibilities E f (2^m)) :
    possibilities E f (2^(min n m)) := by
  rw [Nat.min_def]
  split <;> assumption

theorem possibilities.restrict (h : possibilities E f n) {D : W → Prop}
    (sub : ∀ w, D w → E w) : possibilities D f n := by
  obtain ⟨xs,b,mem⟩ := h
  exact ⟨xs,b,fun w ok => mem w (sub w ok)⟩

theorem possibilities.map (h : possibilities E f n) (read : A → B)
    (same : ∀ w, E w → g w = read (f w)) : possibilities E g n := by
  obtain ⟨xs,b,mem⟩ := h
  exact ⟨xs.map read, by simpa using b, fun w ok => List.mem_map.mpr ⟨_,mem w ok,(same w ok).symm⟩⟩

section
variable {I Y : Type} {index : W → I} {out : W → Y} {N M : Nat}

/-- Each choice permits its own set of observations. Charge the choice
    itself by taking the union, even if the sets have different sizes. -/
theorem possibilities.sum_choices (labels : List I) (used : ∀ w, E w → index w ∈ labels)
    (cost : I → Nat)
    (each : ∀ i, possibilities (fun w => E w ∧ index w = i) out (cost i)) :
    possibilities E out (labels.map cost).sum := by
  let codes := fun i => (each i).choose
  have size (xs : List I) : (xs.flatMap codes).length ≤ (xs.map cost).sum := by
    induction xs with
    | nil => simp
    | cons i xs ih =>
      rw [List.flatMap_cons,List.length_append,List.map_cons,List.sum_cons]
      exact Nat.add_le_add (each i).choose_spec.1 ih
  exact ⟨labels.flatMap codes,size labels,fun w hw => List.mem_flatMap.mpr
    ⟨_,used w hw,(each (index w)).choose_spec.2 w ⟨hw,rfl⟩⟩⟩

theorem possibilities.by_choice (choices : possibilities E index N)
    (each : ∀ i, (∃ w, E w ∧ index w = i) →
      possibilities (fun w => E w ∧ index w = i) out M) :
    possibilities E out (N*M) := by
  obtain ⟨labels,bound,used⟩ := choices
  have fixed (i : I) : possibilities (fun w => E w ∧ index w = i) out M := by
    by_cases hit : ∃ w, E w ∧ index w = i
    · exact each i hit
    · exact ⟨[],Nat.zero_le _,fun w hw => False.elim (hit ⟨w,hw⟩)⟩
  obtain ⟨xs,len,mem⟩ := possibilities.sum_choices labels used (fun _ => M) fixed
  refine ⟨xs,Nat.le_trans len ?_,mem⟩
  simpa only [List.map_const',List.sum_replicate_nat] using Nat.mul_le_mul_right M bound
end

theorem patterns (E : W → Prop) (v : W → Fin m → A) (budget : Nat)
    (each : ∀ i, possibilities E (fun w => v w i) budget) :
    possibilities E v (budget^m) := by
  induction m with
  | zero =>
    have eq (x y : Fin 0 → A) : x = y := funext fun i => Fin.elim0 i
    exact ⟨[Fin.elim0],by simp,fun w _ => List.mem_singleton.mpr (eq (v w) _)⟩
  | succ m ih =>
    have tail := ih (fun w i => v w i.succ) (fun i => each i.succ)
    rw [Nat.pow_succ]
    apply (tail.pair (each 0)).map (fun p => Fin.cases p.2 p.1)
    intro w _
    funext i
    cases i using Fin.cases <;> rfl

theorem bits (E : W → Prop) (v : W → Bits m) : possibilities E v (2^m) := by
  apply patterns
  intro i
  exact ⟨[false,true],by decide,fun w _ => by cases h : v w i <;> simp [h]⟩

/-- Any target can be recovered from b bits exactly when at most 2^b
    distinct targets occur. The same decoder must work across all runs.
    The witness bits may vary. Unused codes may fail. -/
theorem recovery_iff {W A : Type} (E : W → Prop) (target : W → A) (b : Nat) :
    (∃ decode : BitVec b → Option A, ∀ w, E w → ∃ a, decode a = some (target w)) ↔
      possibilities E target (2 ^ b) := by
  constructor
  · rintro ⟨decode, covers⟩
    let codes := List.finRange (2 ^ b)
    refine ⟨codes.filterMap (fun i => decode (BitVec.ofFin i)), ?_, ?_⟩
    · exact Nat.le_trans (List.length_filterMap_le _ _) (by simp [codes])
    · intro w hw
      obtain ⟨a, ha⟩ := covers w hw
      exact List.mem_filterMap.mpr ⟨a.toFin, by simp [codes], by simpa using ha⟩
  · rintro ⟨xs, bound, covers⟩
    refine ⟨fun a => xs[a.toNat]?, ?_⟩
    intro w hw
    obtain ⟨i, hi, eq⟩ := List.mem_iff_getElem.mp (covers w hw)
    refine ⟨BitVec.ofFin ⟨i, Nat.lt_of_lt_of_le hi bound⟩, ?_⟩
    simpa [List.getElem?_eq_getElem hi] using eq

end Verity.Accounting
