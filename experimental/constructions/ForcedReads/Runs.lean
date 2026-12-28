import constructions.ForcedReads.Headline
import constructions.ForcedReads.Writers

/-! The headline's hypotheses read off the run of passes: each pass's device is `Causal` for every
    history (`history_causal`), the seed hypothesis of `answers_are_hashRun` is no call before
    (`later_of_calledBefore`), and no pass's events begin with a read when the run's do not
    (`upTo_starts`), and each pass's device is `Timed` (`timed_of_run`). ONE execution, or one pair. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Verity.PoUS

/-- No pass's events, as the count takes them, begin with a read when the run's events do not. -/
theorem upTo_starts {passes : List (List Event)} (h : passes.flatten.head? ≠ some .read) (p : Nat) :
    (upTo passes p).head? ≠ some .read := by
  intro bad
  unfold upTo at bad
  have split : passes.flatten = (passes.take p).flatten ++ (passes.drop p).flatten := by
    rw [← List.flatten_append,List.take_append_drop]
  cases hf : (passes.take p).flatten.filter (· != .read) with
  | cons a l =>
    rw [hf] at bad
    have mem : a ∈ (passes.take p).flatten.filter (· != .read) := hf ▸ List.mem_cons_self
    simp only [List.cons_append,List.head?_cons,Option.some.injEq] at bad
    subst bad
    have := (List.mem_filter.mp mem).2
    simp at this
  | nil =>
    rw [hf,List.nil_append] at bad
    apply h
    rw [split]
    cases ht : (passes.take p).flatten with
    | cons x xs =>
      have mem : x ∈ (passes.take p).flatten := ht ▸ List.mem_cons_self
      have := List.filter_eq_nil_iff.mp hf x mem
      simp only [bne_iff_ne,ne_eq,Decidable.not_not] at this
      simp [this]
    | nil =>
      rw [List.nil_append]
      cases hd : passes.drop p with
      | nil =>
        have : passes.length ≤ p := List.drop_eq_nil_iff.mp hd
        simp [List.getD_eq_getElem?_getD,List.getElem?_eq_none this] at bad
      | cons es rest =>
        have at_ : passes[p]? = some es := by rw [← List.head?_drop,hd]; rfl
        simp only [List.getD_eq_getElem?_getD,at_,Option.getD_some] at bad
        simp [List.flatten_cons,List.head?_append,bad]

section
variable {N n R Z Q D k Load space b : Nat}
variable (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
  (H0 : Fin Z × Fin Q → Fin D) (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat) (slots : 0 < N*n)

/-- Pass p of an execution is the device of the coins before it, with pass p's coins. -/
theorem stagesOf_at {ys : List (Pass R Z D)} {p : Nat} {st : Stage N n R Z Q D k Load space b}
    (at_ : (stagesOf dev reveal ys)[p]? = some st) :
    ∃ lt : p < ys.length, st = ⟨dev (ys.take p),ys[p].1,ys[p].2.1,ys[p].2.2,reveal (ys.take p)⟩ := by
  simp only [stagesOf,List.getElem?_mapIdx] at at_
  cases hy : ys[p]? with
  | none => simp [hy] at at_
  | some y =>
    obtain ⟨lt,rfl⟩ := List.getElem?_eq_some_iff.mp hy
    simp only [hy,Option.map_some,Option.some.injEq] at at_
    exact ⟨lt,at_.symm⟩

/-- **Every pass's device is `Causal`, for every history**, given `Hardware` of each and that in every
    execution each pass's writer is the run's: what `under_rules` asks to give the headline's `fixed`.
    ONE pair of executions; no other assumption: R reads a pass, at most n keys, and the run's events
    do not begin with a read. -/
theorem history_causal
    (hard : ∀ h : List (Pass R Z D), (dev h).Hardware (upTo events h.length) (keyCount (events.take h.length).flatten))
    (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots) (reads : ∀ es ∈ events, es.count .read = R)
    (room : keyCount events.flatten ≤ n) (starts : events.flatten.head? ≠ some .read) (zpos : 0 < Z) (dpos : 0 < D)
    (h : List (Pass R Z D)) :
    (dev h).Causal (upTo events h.length) (keyCount (events.take h.length).flatten) := by
  let y : Pass R Z D := (fun _ => ⟨0,zpos⟩,fun _ => ⟨0,dpos⟩,0)
  have at_ : (stagesOf dev reveal (h ++ [y]))[h.length]? =
      some ⟨dev h,y.1,y.2.1,y.2.2,reveal h⟩ := by
    simp [stagesOf]
  exact run_causal H0 events (stagesOf dev reveal (h ++ [y])) slots
    (fun p st hp => by
      obtain ⟨lt,rfl⟩ := stagesOf_at dev reveal hp
      have := hard ((h ++ [y]).take p)
      rwa [List.length_take,Nat.min_eq_left (Nat.le_of_lt lt)] at this)
    (writer _) reads room (upTo_starts starts) at_

/-- **`answers_are_hashRun`'s seed hypothesis is no call before.** If no later pass of an execution
    has a seed at which the device of an earlier pass called H (`calledBefore` false), then no later
    pass's read has a seed pass p's device called H at. ONE execution; no assumption. -/
theorem later_of_calledBefore (M : Fin (N*n) → Fin Q) (ys : List (Pass R Z D)) {p : Nat}
    {st : Stage N n R Z Q D k Load space b} (at_ : (stagesOf dev reveal ys)[p]? = some st)
    (none : ∀ (q : Nat) (lq : q < ys.length), p < q → calledBefore events dev H0 slots (ys.take q) M ys[q] = false) :
    ∀ q st', p < q → (stagesOf dev reveal ys)[q]? = some st' → ∀ j,
      ∀ e ∈ (st.dev.ends st.z H0 (upTo events p) slots (M,st.v)).hashed, st'.z j ≠ e.1.2.1 := by
  obtain ⟨lp,rfl⟩ := stagesOf_at dev reveal at_
  intro q st' pq hq j e m eq
  obtain ⟨lq,rfl⟩ := stagesOf_at dev reveal hq
  have no := none q lq pq
  simp only [calledBefore,List.any_eq_false,List.contains_eq_mem,decide_eq_true_eq] at no
  refine no j (List.mem_finRange j) ?_
  simp only [seedsCalled,List.mem_flatMap,List.mem_range,List.length_take]
  refine ⟨p,by omega,?_⟩
  have hp : (ys.take q)[p]? = some ys[p] := by rw [List.getElem?_take_of_lt pq]; exact List.getElem?_eq_getElem lp
  rw [hp,List.take_take,Nat.min_eq_left (Nat.le_of_lt pq)]
  exact List.mem_map.mpr ⟨e,m,eq.symm⟩

/-- **The run's writer is `Timed`.** ONE execution: a write is the writer's when it is of an earlier
    pass, which the events say. -/
theorem timed_of_runWriter (H0 : Fin Z × Fin Q → Fin D) (passes : List (List Event))
    (sts : List (Stage N n R Z Q D k Load space b)) (slots : 0 < N*n) (writer : RunWriter H0 passes sts slots)
    {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st) : st.dev.Timed := by
  intro M M' u
  rw [writer p st at_ M u,writer p st at_ M' u]
  split <;> rfl

/-- **Every pass's device of a run is `Timed`, for every history**, when in every execution each
    pass's writer is the run's. ONE execution; no other assumption. -/
theorem timed_of_run (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
    (H0 : Fin Z × Fin Q → Fin D) (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat)
    (slots : 0 < N*n) (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots) (zpos : 0 < Z)
    (dpos : 0 < D) (h : List (Pass R Z D)) : (dev h).Timed := by
  let y : Pass R Z D := (fun _ => ⟨0,zpos⟩,fun _ => ⟨0,dpos⟩,0)
  have at_ : (stagesOf dev reveal (h ++ [y]))[h.length]? = some ⟨dev h,y.1,y.2.1,y.2.2,reveal h⟩ := by
    simp [stagesOf]
  exact timed_of_runWriter H0 events _ slots (writer _) at_

end

end Constructions.ForcedReads
