module

public import security.Proofs.Complexity
public import security.Proofs.Correspondence

/-! Exact conditional cost of reproducing the whole evaluated trace.
    Count one gate per distinct bit function that is unavailable as a
    wire, over the specified family E. The same rewiring serves all of E. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity
open CircuitDescription
variable {Op : Nat → Type} {W I O : Type} {u : Nat}
  {eval : ∀ {a}, Op a → (Fin a → Bool) → Bool} {E : W → Prop}
  {available : W → I → Bool} {y : W → O → Bool}

namespace fits

theorem restrict (small : available ⟶[eval, E, u] y) {F : W → Prop}
    (sub : ∀ w, F w → E w) : available ⟶[eval, F, u] y := by
  obtain ⟨q,cost,feed,read,ok⟩ := small
  exact ⟨q,cost,feed,read,fun w h => ok w (sub w h)⟩

/-- Each distinct output function needs a gate or a wire carrying
    that function. List the only input wires that can supply one. -/
theorem lower_except (small : available ⟶[eval, E, u] y) (positions : List O)
    (different : DistinctOn E y positions) (wires : List I)
    (only : ∀ g ∈ positions, ∀ i, (∀ w, E w → available w i = y w g) → i ∈ wires) :
    positions.length ≤ u + wires.length := by
  obtain ⟨q,cost,feed,read,ok⟩ := small
  let sources : List (q.Gate ⊕ I) :=
    q.computedGates.map Sum.inl ++ wires.map Sum.inr
  let values := fun w => Sum.elim (q.evaluate eval (available w ∘ feed)) (available w)
  have supplied : Matches E values y (· ∈ sources) (· ∈ positions) := by
    intro i hi
    have eq w hw : q.evaluate eval (available w ∘ feed) (read i) = y w i :=
      congrFun (ok w hw) i
    cases inp : q.computed (read i) with
    | true =>
      have mem : read i ∈ q.computedGates := List.mem_filter.mpr ⟨List.mem_finRange _,inp⟩
      exact ⟨.inl (read i),List.mem_append_left _ (List.mem_map_of_mem mem),eq⟩
    | false =>
      have wire w hw : available w (feed (read i)) = y w i :=
        (q.evaluate_input eval (available w ∘ feed) _ inp).symm.trans (eq w hw)
      exact ⟨.inr (feed (read i)),List.mem_append_right _
        (List.mem_map_of_mem (only i hi _ wire)),wire⟩
  obtain ⟨r,used,unique,ok⟩ := supplied.assign different
  have sub : r.map Prod.fst ⊆ sources := by
    intro g h
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp h
    exact (ok p hp).1
  rw [← used,List.length_map]
  have bound := unique.length_le_of_subset sub
  simp only [sources,List.length_map,List.length_append] at bound
  exact Nat.le_trans bound (Nat.add_le_add_right cost _)

/-- Each pair of positions must differ somewhere on E. They need
    not all differ on the same input. Inputs and fan-out cost nothing. -/
theorem lower (small : available ⟶[eval, E, u] y) (positions : List O)
    (different : DistinctOn E y positions)
    (missing : ∀ g ∈ positions, ¬∃ i, ∀ w, E w → available w i = y w g) :
    positions.length ≤ u := by
  exact small.lower_except positions different [] fun g h i eq => (missing g h ⟨i,eq⟩).elim

end fits

namespace Complexity
variable (C : CircuitDescription Op) (E : W → Prop) (available : W → I → Bool)
  (τ : W → C.Trace)

private def first (g : C.Gate) : Prop :=
  ∀ h : C.Gate, (∀ w, E w → τ w g = τ w h) → g.val ≤ h.val

open Classical in
/-- This index is mathematical. Finding equality across the input
    family is not a runtime test performed by the verifier. -/
noncomputable def missing : List C.Gate :=
  (List.finRange C.size).filter fun g => decide
    (first C E τ g ∧ ¬∃ i, ∀ w, E w → available w i = τ w g)

private theorem mem_missing (g : C.Gate) :
    g ∈ missing C E available τ ↔
    first C E τ g ∧ ¬∃ i, ∀ w, E w → available w i = τ w g := by
  simp [missing]

private theorem earliest (g : C.Gate) :
    ∃ h : C.Gate, first C E τ h ∧ ∀ w, E w → τ w h = τ w g := by
  induction g using (measure (fun i : C.Gate => i.val)).wf.induction with
  | h g ih =>
    by_cases old : ∃ j : C.Gate, j.val < g.val ∧ ∀ w, E w → τ w j = τ w g
    · obtain ⟨j,lt,same⟩ := old
      obtain ⟨i,hi,eq⟩ := ih j lt
      exact ⟨i,hi,fun w hw => (eq w hw).trans (same w hw)⟩
    exact ⟨g,fun j eq => Nat.le_of_not_gt fun lt =>
      old ⟨j,lt,fun w hw => (eq w hw).symm⟩,fun _ _ => rfl⟩

/-- Retain the earliest copy, redirect each wire to that copy and
    turn all other gates into unpriced inputs. -/
def compact (keep : List C.Gate) (rep : C.Gate → C.Gate)
    (earlier : ∀ g, (rep g).val ≤ g.val) : CircuitDescription Op where
  size := C.size
  gate g := if g ∈ keep then
      match C.gate g with
      | .input => .input
      | .apply op src => .apply op fun i =>
        let h := (src i).castLE (Nat.le_of_lt g.isLt)
        ⟨(rep h).val,Nat.lt_of_le_of_lt (earlier h) (src i).isLt⟩
    else .input
  outputCount := 0
  output := Fin.elim0

private theorem missing_distinct :
    DistinctOn E τ (missing C E available τ) := by
  let keep := missing C E available τ
  have info := mem_missing C E available τ
  have once : keep.Nodup := (List.nodup_finRange _).filter _
  refine List.Pairwise.imp_of_mem ?_ once
  intro a b ha hb ne
  apply Classical.byContradiction
  intro identical
  have same (w) (hw : E w) : τ w a = τ w b :=
    Classical.byContradiction fun diff => identical ⟨w,hw,diff⟩
  exact ne (Fin.ext (Nat.le_antisymm (((info a).mp ha).1 b same)
    (((info b).mp hb).1 a (fun w hw => (same w hw).symm))))

/-- The same representatives work for all projections of this trace.
    Each selected representative needs its own gate or extra bit. -/
theorem missing_lower {J : Type} {k : Nat}
    (eval : ∀ {a}, Op a → (Fin a → Bool) → Bool) (read : J → C.Gate)
    (small : available ⟶[eval,E,u,k] (fun w => τ w ∘ read)) :
    open Classical in
    ((missing C E available τ).filter fun i => decide (∃ j, read j = i)).length ≤ u+k := by
  classical
  let S := (missing C E available τ).filter fun i => decide (∃ j, read j = i)
  by_cases full : Nonempty J
  · let pick i := if h : ∃ j, read j = i then h.choose else Classical.choice full
    have agrees (i) (hi : i ∈ S) : read (pick i) = i := by
      have e := of_decide_eq_true (List.mem_filter.mp hi).2
      unfold pick
      rw [dite_eq_left e]
      exact e.choose_spec
    obtain ⟨msg,recover⟩ := project eval E small pick
    have distinct : DistinctOn E (fun w => (τ w ∘ read) ∘ pick) S := by
      apply List.Pairwise.imp_of_mem _ (List.Pairwise.filter _ (missing_distinct C E available τ))
      intro i j hi hj sep
      simpa only [Function.comp_apply,agrees i hi,agrees j hj] using sep
    have lower := recover.lower_except _ distinct ((List.finRange k).map Sum.inr) (by
      intro i hi j same
      cases j with
      | inr j => exact List.mem_map_of_mem (List.mem_finRange j)
      | inl j =>
        apply False.elim
        apply ((mem_missing C E available τ i).mp (List.mem_filter.mp hi).1).2
        exact ⟨j,fun w hw => by simpa only [Function.comp_apply,agrees i hi, joint,
          Sum.elim_inl] using same w hw⟩)
    simpa [S] using lower
  have no (g) : ¬∃ j, read j = g := fun ⟨i,_⟩ => full ⟨i⟩
  suffices S = [] from by change S.length ≤ _; simp [this]
  exact List.filter_eq_nil_iff.mpr (by simp [no])

/-- When every input is available, only computed gates can represent
    a function still needed for replay. -/
theorem missing_sublist
    (raw : ∀ g, C.computed g = false → ∃ i, ∀ w, E w → available w i = τ w g) :
    (missing C E available τ).Sublist C.computedGates := by
  classical
  have same : (missing C E available τ).filter C.computed = missing C E available τ := by
    rw [List.filter_eq_self]
    exact fun g h => Bool.eq_true_of_ne_false fun hg =>
      ((mem_missing C E available τ g).mp h).2 (raw g hg)
  rw [← same]
  exact List.Sublist.filter _ (List.filter_sublist)

/-- Available includes the raw inputs. Constants can be included by
    the caller. Each operation produces one bit at unit cost. The wire
    argument fills unused input slots, including on empty circuits. -/
theorem trace_iff (wire : C.Gate → I) (eval : ∀ {a}, Op a → (Fin a → Bool) → Bool)
    (valid : ∀ w, E w → ∀ g, C.correctAt eval (τ w) g)
    (raw : ∀ g, C.computed g = false → ∃ i, ∀ w, E w → available w i = τ w g) :
    available ⟶[eval, E, u] τ ↔ (missing C E available τ).length ≤ u := by
  classical
  let keep := missing C E available τ
  have info := mem_missing C E available τ
  constructor
  · intro small
    exact small.lower keep (missing_distinct C E available τ) (fun g h => ((info g).mp h).2)
  intro budget
  let rep := fun g => (earliest C E τ g).choose
  have best (g) : first C E τ (rep g) := (earliest C E τ g).choose_spec.1
  have same (g) : ∀ w, E w → τ w (rep g) = τ w g := (earliest C E τ g).choose_spec.2
  have earlier (g) := best g g (same g)
  let q := compact C keep rep earlier
  have cost : q.computedGates.length ≤ u := by
    apply Nat.le_trans _ budget
    apply List.Nodup.length_le_of_subset ((List.nodup_finRange q.size).filter q.computed)
    intro g h
    have op := (List.mem_filter.mp h).2
    change C.Gate at g
    by_cases use : g ∈ keep
    · exact use
    · simp [q,computed,compact,use] at op
  have source (g) : ∃ i, first C E τ g → g ∉ keep → ∀ w, E w → available w i = τ w g := by
    by_cases h : ∃ i, ∀ w, E w → available w i = τ w g
    · exact ⟨h.choose,fun _ _ => h.choose_spec⟩
    exact ⟨wire g,fun fg out => (out ((info _).mpr ⟨fg,h⟩)).elim⟩
  let feed := fun g => (source g).choose
  refine ⟨q,cost,feed,rep,fun w hw => ?_⟩
  let out := q.evaluate eval (available w ∘ feed)
  have good (g : C.Gate) (fg : first C E τ g) : out g = τ w g := by
    induction g using (measure (fun i : C.Gate => i.val)).wf.induction with
    | h g ih =>
      by_cases use : g ∈ keep
      · have left := q.evaluate_correct eval (available w ∘ feed) g
        have right := valid w hw g
        cases e : C.gate g with
        | input => exact (((info _).mp use).2 (raw g (by simp [computed,e]))).elim
        | apply op src =>
          simp only [q,correctAt,compact,use,ite_true,e] at left right
          refine left.trans (Eq.trans (congrArg (eval op) ?_) right.symm)
          funext i
          let j := (src i).castLE (Nat.le_of_lt g.isLt)
          exact (ih (rep j) (Nat.lt_of_le_of_lt (earlier j) (src i).isLt)
            (best j)).trans (same j w hw)
      exact (q.evaluate_input eval (available w ∘ feed) g
        (by simp [q,computed,compact,use])).trans ((source g).choose_spec fg use w hw)
  exact funext fun g => (good (rep g) (best g)).trans (same g w hw)

/-- Count the missing functions even if an original input has been
    removed. In this case their number alone need not suffice to replay. -/
theorem missing_le {J : Type} (eval : ∀ {a}, Op a → (Fin a → Bool) → Bool)
    {full : W → J → Bool} (recover : full ⟶[eval, E, u] τ)
    (lost : List J)
    (reuse : ∀ j, j ∉ lost → ∃ i, ∀ w, E w → available w i = full w j) :
    (missing C E available τ).length ≤ u + lost.length := by
  apply recover.lower_except _ (missing_distinct C E available τ)
  intro g hg j same
  apply Classical.byContradiction
  intro out
  obtain ⟨i,hi⟩ := reuse j out
  exact ((mem_missing C E available τ g).mp hg).2
    ⟨i,fun w hw => (hi w hw).trans (same w hw)⟩

/-- Replacing all but k of a decoder's input wires costs at most k
    gates when recovering the entire trace. Every raw input must remain
    available. The same exceptional wires must work throughout E. -/
theorem drop_wires {J : Type} (wire : C.Gate → I) (eval : ∀ {a}, Op a → (Fin a → Bool) → Bool)
    (valid : ∀ w, E w → ∀ g, C.correctAt eval (τ w) g)
    (raw : ∀ g, C.computed g = false → ∃ i, ∀ w, E w → available w i = τ w g)
    {full : W → J → Bool} (recover : full ⟶[eval, E, u] τ)
    (lost : List J)
    (reuse : ∀ j, j ∉ lost → ∃ i, ∀ w, E w → available w i = full w j) :
    available ⟶[eval, E, u + lost.length] τ := by
  rw [trace_iff C E available τ wire eval valid raw]
  exact missing_le C E available τ eval recover lost reuse

/-- Separate the savings attributable to declared bits from the
    savings already available by removing duplicate or constant gates.
    Count one representative for each new function supplied by D. -/
theorem savings {J : Type} (declared : W → J → Bool) :
    open Classical in
    (missing C E available τ).length =
      (missing C E (fun w => Sum.elim (available w) (declared w)) τ).length +
      (missing C E available τ).countP
        (fun g => decide (∃ j, ∀ w, E w → declared w j = τ w g)) := by
  classical
  let supplied := fun g => decide (∃ j, ∀ w, E w → declared w j = τ w g)
  let both := fun w => Sum.elim (available w) (declared w)
  have keep : missing C E both τ =
      (missing C E available τ).filter (fun g => decide ¬supplied g = true) := by
    unfold missing
    rw [List.filter_filter]
    apply List.filter_congr
    intro g _
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true,decide_eq_true_eq,supplied]
    constructor
    · rintro ⟨fg,h⟩
      exact ⟨fun ⟨j,e⟩ => h ⟨.inr j,e⟩,⟨fg,fun ⟨i,e⟩ => h ⟨.inl i,e⟩⟩⟩
    · rintro ⟨d,⟨fg,h⟩⟩
      refine ⟨fg,?_⟩
      rintro ⟨i|j,e⟩
      · exact h ⟨i,e⟩
      · exact d ⟨j,e⟩
  rw [keep,← List.countP_eq_length_filter,Nat.add_comm]
  exact List.length_eq_countP_add_countP supplied

/-- For the whole trace, one bit of arbitrary advice trades for one
    Boolean gate. To attain the bound, send the first k missing functions.
    This need not hold for a projection of the trace. -/
theorem trace_advice_iff (wire : C.Gate → I) {k : Nat}
    (eval : ∀ {a}, Op a → (Fin a → Bool) → Bool)
    (valid : ∀ w, E w → ∀ g, C.correctAt eval (τ w) g)
    (raw : ∀ g, C.computed g = false → ∃ i, ∀ w, E w → available w i = τ w g) :
    available ⟶[eval, E, u, k] τ ↔ available ⟶[eval, E, u+k] τ := by
  classical
  constructor
  · rintro ⟨msg,h⟩
    have small := drop_wires C E available τ wire eval valid raw h
      ((List.finRange k).map Sum.inr) (by
        rintro (i|j) out
        · exact ⟨i,fun _ _ => rfl⟩
        · exact (out (List.mem_map_of_mem (List.mem_finRange j))).elim)
    simpa using small
  rw [trace_iff C E available τ wire eval valid raw]
  intro budget
  let m := missing C E available τ
  let msg (w : W) (i : Fin k) := if h : i.val < m.length then τ w m[i.val] else false
  refine ⟨msg, (trace_iff C E _ τ (Sum.inl ∘ wire) eval valid (by
    intro g hg
    obtain ⟨i,same⟩ := raw g hg
    exact ⟨.inl i,same⟩)).mpr ?_⟩
  have paid := savings C E available τ msg
  rw [List.countP_eq_length_filter] at paid
  have once : (m.take k).Nodup :=
    ((List.nodup_finRange _).filter _).sublist (List.take_sublist _ _)
  have enough := once.length_le_of_subset (l₂ := m.filter fun g =>
    @decide (∃ j, ∀ w, E w → msg w j = τ w g) (Classical.propDecidable _)) (by
      intro g hg
      obtain ⟨j,rfl⟩ := List.mem_iff_get.mp hg
      have hj := j.isLt
      simp only [List.length_take] at hj
      have lt : j.val < m.length := by omega
      simp only [List.mem_filter,decide_eq_true_eq]
      refine ⟨List.take_subset k m hg,
        ⟨⟨j.val, by omega⟩,fun w _ => ?_⟩⟩
      simp [msg,lt])
  rw [List.length_take] at enough
  unfold Complexity.joint
  unfold m at enough
  omega

/-- Distinctness and dependence can be checked on just one subset F,
    e.g. all salts at one fixed private input. The same actual sources
    must carry the declared bits throughout the larger family E. -/
theorem across_inputs {J : Type} (declared : W → J → Bool)
    (F : W → Prop) (sub : ∀ w, F w → E w) (positions : List J)
    (matchAll : Matches E τ declared (fun _ => True) (· ∈ positions))
    (novel : ∀ j ∈ positions, ¬∃ i, ∀ w, F w → available w i = declared w j)
    (apart : DistinctOn F declared positions) :
    (missing C E (fun w => Sum.elim (available w) (declared w)) τ).length +
        positions.length ≤ (missing C E available τ).length := by
  classical
  have matched : Matches E τ declared (· ∈ missing C E available τ) (· ∈ positions) := by
    intro j hj
    obtain ⟨g,_,eq⟩ := matchAll j hj
    obtain ⟨h,early,same⟩ := earliest C E τ g
    have onE (w) (hw : E w) := (same w hw).trans (eq w hw)
    refine ⟨h,(mem_missing C E available τ h).mpr ⟨early,?_⟩,onE⟩
    rintro ⟨i,hi⟩
    exact novel j hj ⟨i,fun w hw => (hi w (sub w hw)).trans (onE w (sub w hw))⟩
  obtain ⟨r,used,once,reads⟩ := matched.assign (by
    unfold DistinctOn at *
    exact apart.imp fun ⟨w,hw,ne⟩ => ⟨w,sub w hw,ne⟩)
  rw [savings C E available τ declared,List.countP_eq_length_filter]
  apply Nat.add_le_add_left
  rw [← used,List.length_map,← List.length_map (f := Prod.fst)]
  apply once.length_le_of_subset
  intro g h
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp h
  exact List.mem_filter.mpr ⟨(reads p hp).1,
    decide_eq_true ⟨p.2,fun w hw => ((reads p hp).2 w hw).symm⟩⟩

/-- For finite examples, exhibit precisely the first positions of
    the missing functions. This avoids optimizing over all decoders. -/
theorem price [Nonempty I] (eval : ∀ {a}, Op a → (Fin a → Bool) → Bool)
    (valid : ∀ w, E w → ∀ g, C.correctAt eval (τ w) g)
    (raw : ∀ g, C.computed g = false → ∃ i, ∀ w, E w → available w i = τ w g)
    (rest : List C.Gate) (once : rest.Nodup)
    (exactly : ∀ g, g ∈ rest ↔
      (∀ h : C.Gate, (∀ w, E w → τ w g = τ w h) → g.val ≤ h.val) ∧
      ¬∃ i, ∀ w, E w → available w i = τ w g) :
    available ⟶[eval, E, u] τ ↔ rest.length ≤ u := by
  rw [trace_iff C E available τ (fun _ => Classical.choice ‹Nonempty I›) eval valid raw]
  have uniq : (missing C E available τ).Nodup := (List.nodup_finRange _).filter _
  have eq (g) := (mem_missing C E available τ g).trans (exactly g).symm
  rw [Nat.le_antisymm (uniq.length_le_of_subset fun g => (eq g).mp)
    (once.length_le_of_subset fun g => (eq g).mpr)]

end Complexity
end Verity
