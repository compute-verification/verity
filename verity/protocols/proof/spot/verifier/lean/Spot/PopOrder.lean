/-
`Slots.popOk`, the run's `population-order` check, decided from the ranges. `popOk` is stated on `Slots.layout`'s
population, and `layout` builds the input class too, a proof block per root input gate, which `popOk` never reads.
`popOkRanges` reads only the query's ranges (`Partition.evaluate`) and its units' gates (`Partition.unitGates`): the
strata's segments (`Draw.strataOf`, as `layout` reads them) chain `0, 1, …, n - 1` (`chain_iff`), and each of those units
has gates. `popOk_eq_popOkRanges` is the equality, so `popOk` runs as `popOkRanges` in every module compiled after this
one (`Run.run`'s two-stage checks among them), and `popOk` itself is unchanged. A module that calls `popOk`
without this one among its imports runs it as stated, off the layout. `popTiles`, the one-stage variant's check (`Run.run`,
`OneStageZk.popHeld`), asks only that the segments tile `0, 1, …, n - 1` in any order (`tilesTo`), and `popTiles_iff` is
its statement off the layout: the population is the `n` units in some order.
-/
module

public import Spot.Slots

/-!
# The run's `population-order` check, decided from the ranges

`chain` and `segsOf`, the population's segments in slot order; `popOkRanges`, `Slots.popOk` read off the query's ranges
and unit gates with no proof block built; the lemmas up to `popOk_of` that tie the two; and `popOk_eq_popOkRanges`,
the `@[csimp]` equality under which `popOk` runs as `popOkRanges`; and `tilesTo` and `popTiles`, the check that the
segments tile the population in any order, with `popTiles_iff`. `Spot.Run` and `Spot.OneStageZkStatement` import it.
-/

@[expose] public section

namespace Spot.Slots

open Lean (Json)
open Flock (V)

/-- Segments `[lo, hi)`, read in order, are `a, a + 1, …, b - 1`: each nonempty one starts where the last ended, and the
last ends at `b`. -/
def chain : List (Nat × Nat) → Nat → Nat → Bool
  | [], a, b => a == b
  | (lo, hi) :: ss, a, b => if hi ≤ lo then chain ss a b else lo == a && chain ss hi b

/-- The units of segments `[lo, hi)`, in order. -/
def segUnits (ss : List (Nat × Nat)) : List Nat := ss.flatMap fun s => List.range' s.1 (s.2 - s.1)

/-- The population's segments, in slot order: each stratum's ranges (`Draw.strataOf`), stratum by stratum. -/
def segsOf (rs : Array Flock.TemplateQuery.TRange) : List (Nat × Nat) :=
  (Flock.Draw.strataOf (rs.map fun r => (r.template, r.first, r.count))).toList.flatMap (·.2.toList)

/-- `popOk` from the ranges, with no proof block and no input gate built: the query's ranges and unit gates are
defined, its strata's segments chain `0, 1, …, n - 1`, and every one of those units has its gates. -/
def popOkRanges (p : Program) (query : Json) (n : Nat) : Bool :=
  match Partition.evaluate p query with
  | .error _ => false
  | .ok rs =>
    match Partition.unitGates p query with
    | .error _ => false
    | .ok gs => chain (segsOf rs) 0 n && decide (n ≤ gs.size)

theorem chain_le : ∀ (ss : List (Nat × Nat)) (a b : Nat), chain ss a b = true → a ≤ b := by
  intro ss
  induction ss with
  | nil => intro a b h; simp [chain] at h; omega
  | cons s ss ih =>
    intro a b h
    obtain ⟨lo, hi⟩ := s
    simp only [chain] at h
    split at h
    · exact ih a b h
    · simp only [Bool.and_eq_true, beq_iff_eq] at h
      have := ih hi b h.2
      omega

theorem chain_iff : ∀ (ss : List (Nat × Nat)) (a m : Nat),
    chain ss a (a + m) = true ↔ segUnits ss = List.range' a m := by
  intro ss
  induction ss with
  | nil =>
    intro a m
    simp only [chain, segUnits, List.flatMap_nil, beq_iff_eq]
    constructor
    · intro h; have : m = 0 := by omega
      subst this; rfl
    · intro h
      have := congrArg List.length h
      simp at this
      omega
  | cons s ss ih =>
    intro a m
    obtain ⟨lo, hi⟩ := s
    simp only [chain, segUnits, List.flatMap_cons] at ih ⊢
    split
    · rename_i hle
      have : hi - lo = 0 := by omega
      rw [this, List.range'_zero, List.nil_append]
      exact ih a m
    · rename_i hlt
      simp only [Bool.and_eq_true, beq_iff_eq]
      constructor
      · rintro ⟨hlo, hc⟩
        subst hlo
        have hle := chain_le ss hi (lo + m) hc
        have e : lo + m = hi + (lo + m - hi) := by omega
        rw [e] at hc
        rw [(ih hi (lo + m - hi)).1 hc]
        have := @List.range'_append lo (hi - lo) (lo + m - hi) 1
        simp only [Nat.one_mul] at this
        rw [show lo + (hi - lo) = hi by omega, show hi - lo + (lo + m - hi) = m by omega] at this
        exact this
      · intro h
        have hk : 0 < hi - lo := by omega
        have hlen := congrArg List.length h
        simp only [List.length_append, List.length_range'] at hlen
        have hm : hi - lo ≤ m := by omega
        have split := @List.range'_append a (hi - lo) (m - (hi - lo)) 1
        simp only [Nat.one_mul] at split
        rw [show hi - lo + (m - (hi - lo)) = m by omega] at split
        rw [← split] at h
        have hlo : lo = a := by
          obtain ⟨k, hk'⟩ : ∃ k, hi - lo = k + 1 := ⟨hi - lo - 1, by omega⟩
          rw [hk', List.range'_succ, List.range'_succ] at h
          simp only [List.cons_append, List.cons.injEq] at h
          exact h.1
        subst hlo
        refine ⟨rfl, ?_⟩
        have hrest := List.append_cancel_left h
        rw [show lo + (hi - lo) = hi by omega] at hrest
        rw [show lo + m = hi + (m - (hi - lo)) by omega]
        exact (ih hi (m - (hi - lo))).2 hrest

theorem mapM_ok {α β γ ε : Type} (f : α → Except ε β) (g : β → γ) (h : α → γ) :
    ∀ (l : List α), (∀ x ∈ l, ∃ b, f x = .ok b ∧ g b = h x) → ∃ bs, l.mapM f = .ok bs ∧ bs.map g = l.map h := by
  intro l
  induction l with
  | nil => intro _; exact ⟨[], rfl, rfl⟩
  | cons a l ih =>
    intro hl
    obtain ⟨b, hb, hgb⟩ := hl a (by simp)
    obtain ⟨bs, hbs, hgbs⟩ := ih (fun x hx => hl x (by simp [hx]))
    refine ⟨b :: bs, ?_, ?_⟩
    · rw [List.mapM_cons, hb, hbs]; rfl
    · simp [hgb, hgbs]

theorem mapM_err {α β ε : Type} (f : α → Except ε β) :
    ∀ (l : List α), (∃ x ∈ l, ∃ e, f x = .error e) → ∃ e, l.mapM f = .error e := by
  intro l
  induction l with
  | nil => intro ⟨x, hx, _⟩; simp at hx
  | cons a l ih =>
    intro ⟨x, hx, e, he⟩
    rw [List.mapM_cons]
    cases hfa : f a with
    | error e' => exact ⟨e', rfl⟩
    | ok b =>
      have hx' : x ∈ l := by
        rcases List.mem_cons.1 hx with rfl | h
        · rw [hfa] at he; cases he
        · exact h
      obtain ⟨e'', he''⟩ := ih ⟨x, hx', e, he⟩
      refine ⟨e'', ?_⟩
      show (do let bs ← List.mapM f l; pure (b :: bs)) = Except.error e''
      rw [he'']; rfl

theorem flat_toList (ranges : Array (Nat × Nat)) :
    (Array.flatMap (fun x => Array.map (fun x_1 => x.fst + x_1) (Array.range (x.snd - x.fst))) ranges).toList =
      segUnits ranges.toList := by
  simp only [Array.toList_flatMap, Array.toList_map, Array.toList_range, segUnits, List.range'_eq_map_range]

/-- The layout's population, stratum by stratum, where every unit's block is defined and is that unit's. -/
theorem strata_ok {β : Type} (unitOf : β → Option Nat) (G : Nat → V β) (S : Array (String × Array (Nat × Nat)))
    {r : V (Array (Array β))}
    (hr : S.mapM (fun x => Array.mapM G
      (Array.flatMap (fun x => Array.map (fun x_1 => x.fst + x_1) (Array.range (x.snd - x.fst))) x.snd)) = r)
    (hG : ∀ x ∈ S.toList, ∀ u ∈ segUnits x.2.toList, ∃ b, G u = .ok b ∧ unitOf b = some u) :
    ∃ v, r = .ok v ∧ ((v.toList.map Array.toList).flatten).map unitOf =
      (S.toList.flatMap fun x => segUnits x.2.toList).map some := by
  subst hr
  obtain ⟨vs, hvs, hmap⟩ := mapM_ok (fun x => Array.mapM G
      (Array.flatMap (fun x => Array.map (fun x_1 => x.fst + x_1) (Array.range (x.snd - x.fst))) x.snd))
    (fun v => v.toList.map unitOf) (fun x => (segUnits x.2.toList).map some) S.toList (fun x hx => by
      obtain ⟨bs, hbs, hb⟩ := mapM_ok G unitOf some _ (hG x hx)
      refine ⟨bs.toArray, ?_, by simpa using hb⟩
      rw [Array.mapM_eq_mapM_toList, flat_toList, hbs]; rfl)
  refine ⟨vs.toArray, ?_, ?_⟩
  · rw [Array.mapM_eq_mapM_toList, hvs]; rfl
  · rw [List.map_flatten, List.toList_toArray, List.map_map, List.map_flatMap]
    have : (List.map unitOf ∘ Array.toList) = fun v : Array β => v.toList.map unitOf := rfl
    rw [this, hmap, List.flatten_eq_flatMap, List.flatMap_map]
    rfl

theorem strata_err {β : Type} (G : Nat → V β) (S : Array (String × Array (Nat × Nat))) {r : V (Array (Array β))}
    (hr : S.mapM (fun x => Array.mapM G
      (Array.flatMap (fun x => Array.map (fun x_1 => x.fst + x_1) (Array.range (x.snd - x.fst))) x.snd)) = r)
    (hG : ∃ x ∈ S.toList, ∃ u ∈ segUnits x.2.toList, ∃ e, G u = .error e) : ∃ e, r = .error e := by
  subst hr
  obtain ⟨x, hx, u, hu, e, he⟩ := hG
  rw [Array.mapM_eq_mapM_toList]
  obtain ⟨e', he'⟩ := mapM_err G (segUnits x.2.toList) ⟨u, hu, e, he⟩
  obtain ⟨e'', he''⟩ := mapM_err (fun x => Array.mapM G
      (Array.flatMap (fun x => Array.map (fun x_1 => x.fst + x_1) (Array.range (x.snd - x.fst))) x.snd))
    S.toList ⟨x, hx, e', by rw [Array.mapM_eq_mapM_toList, flat_toList, he']; rfl⟩
  exact ⟨e'', by rw [he'']; rfl⟩

theorem segUnits_segsOf (rs : Array Flock.TemplateQuery.TRange) :
    segUnits (segsOf rs) = ((Flock.Draw.strataOf (rs.map fun r => (r.template, r.first, r.count))).toList.flatMap
      fun x => segUnits x.2.toList) := by
  simp only [segsOf, segUnits, List.flatMap_assoc]

/-- Where every segment unit has gates, the layout is defined and its population is those units, in order. -/
theorem layout_ok (p : Program) (query : Json) (rs : Array Flock.TemplateQuery.TRange) (gs : Array (Nat × Nat))
    (h1 : Partition.evaluate p query = .ok rs) (h2 : Partition.unitGates p query = .ok gs)
    (hall : ∀ u ∈ segUnits (segsOf rs), u < gs.size) :
    ∃ l, layout p query = .ok l ∧ (popOf l).map (·.unit) = (segUnits (segsOf rs)).map some := by
  have hG : ∀ x ∈ (Flock.Draw.strataOf (rs.map fun r => (r.template, r.first, r.count))).toList, ∀ u ∈ segUnits x.2.toList,
      u < gs.size := fun x hx u hu => hall u (by rw [segUnits_segsOf]; exact List.mem_flatMap.2 ⟨x, hx, hu⟩)
  unfold layout
  rw [h1, h2]
  simp only [bind, Except.bind]
  split
  · rename_i err heq
    obtain ⟨v, hv, _⟩ := strata_ok (·.unit) _ _ heq (by
      intro x hx u hu
      have hlt := hG x hx u hu
      simp only [Array.getElem?_eq_getElem hlt]
      exact ⟨_, rfl, rfl⟩)
    cases hv
  · rename_i v heq
    obtain ⟨v', hv, hvu⟩ := strata_ok (·.unit) _ _ heq (by
      intro x hx u hu
      have hlt := hG x hx u hu
      simp only [Array.getElem?_eq_getElem hlt]
      exact ⟨_, rfl, rfl⟩)
    cases hv
    refine ⟨_, rfl, ?_⟩
    rw [segUnits_segsOf, ← hvu]
    rfl

/-- Where a segment unit has no gates, the layout is an error. -/
theorem layout_err (p : Program) (query : Json) (rs : Array Flock.TemplateQuery.TRange) (gs : Array (Nat × Nat))
    (h1 : Partition.evaluate p query = .ok rs) (h2 : Partition.unitGates p query = .ok gs) (u : Nat)
    (hu : u ∈ segUnits (segsOf rs)) (hge : gs.size ≤ u) : ∃ e, layout p query = .error e := by
  rw [segUnits_segsOf] at hu
  obtain ⟨x, hx, hux⟩ := List.mem_flatMap.1 hu
  unfold layout
  rw [h1, h2]
  simp only [bind, Except.bind]
  split
  · exact ⟨_, rfl⟩
  · rename_i v heq
    obtain ⟨e, he⟩ := strata_err _ _ heq ⟨x, hx, u, hux, _, by simp only [Array.getElem?_eq_none hge]; rfl⟩
    cases he

theorem popOk_of (p : Program) (query : Json) (n : Nat) (rs : Array Flock.TemplateQuery.TRange) (gs : Array (Nat × Nat))
    (h1 : Partition.evaluate p query = .ok rs) (h2 : Partition.unitGates p query = .ok gs) :
    popOk p query n = (chain (segsOf rs) 0 n && decide (n ≤ gs.size)) := by
  have hc : chain (segsOf rs) 0 n = decide (segUnits (segsOf rs) = List.range n) := by
    have := chain_iff (segsOf rs) 0 n
    rw [Nat.zero_add, ← List.range_eq_range'] at this
    by_cases h : segUnits (segsOf rs) = List.range n
    · simp [this.2 h, h]
    · have : chain (segsOf rs) 0 n = false := by
        cases hh : chain (segsOf rs) 0 n
        · rfl
        · exact absurd (this.1 hh) h
      rw [this]; simp [h]
  rw [hc]
  by_cases hall : ∀ u ∈ segUnits (segsOf rs), u < gs.size
  · obtain ⟨l, hl, hu⟩ := layout_ok p query rs gs h1 h2 hall
    unfold popOk
    rw [hl]
    simp only [hu]
    rw [Bool.eq_iff_iff]
    simp only [decide_eq_true_eq, Bool.and_eq_true]
    rw [List.map_inj_right (fun _ _ h => Option.some.inj h)]
    constructor
    · intro h
      refine ⟨h, ?_⟩
      cases n with
      | zero => exact Nat.zero_le _
      | succ k => exact hall k (by rw [h]; simp)
    · exact fun h => h.1
  · obtain ⟨u, hu, hge⟩ : ∃ u ∈ segUnits (segsOf rs), gs.size ≤ u := by
      simp only [Classical.not_forall, Nat.not_lt] at hall
      obtain ⟨u, hu, h⟩ := hall
      exact ⟨u, hu, h⟩
    obtain ⟨e, he⟩ := layout_err p query rs gs h1 h2 u hu hge
    unfold popOk
    rw [he]
    symm
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    by_cases h : segUnits (segsOf rs) = List.range n
    · right
      have : u < n := by rw [h] at hu; simpa using hu
      omega
    · left; exact h

/-- `popOk` runs as `popOkRanges`: the layout's population is defined and its slot `u` is unit `u` exactly when the
query's strata chain `0, …, n - 1` and every such unit has gates. -/
@[csimp] theorem popOk_eq_popOkRanges : @popOk = @popOkRanges := by
  funext p query n
  unfold popOkRanges
  cases h1 : Partition.evaluate p query with
  | error e => unfold popOk layout; rw [h1]; rfl
  | ok rs =>
    cases h2 : Partition.unitGates p query with
    | error e => unfold popOk layout; rw [h1, h2]; rfl
    | ok gs => exact popOk_of p query n rs gs h1 h2

/-- Segments `[lo, hi)` tile `0, 1, …, n - 1` in some order: read in the order of their starts, they chain `0, …, n - 1`
(`tilesTo_iff`). -/
def tilesTo (ss : List (Nat × Nat)) (n : Nat) : Bool :=
  chain (ss.mergeSort fun a b => decide (a.1 ≤ b.1)) 0 n

/-- **The population's strata tile the registration's `n` units**: the query's ranges and unit gates are defined, its
strata's segments tile `0, 1, …, n - 1` in any order (`tilesTo`), and every one of those units has its gates. So the
layout's population is the `n` units in some order (`popTiles_iff`), slot `v` the unit at place `v` of the strata's
units. The one-stage variant's `population-order` check; the two-stage variant reads `popOk`. -/
def popTiles (p : Program) (query : Json) (n : Nat) : Bool :=
  match Partition.evaluate p query with
  | .error _ => false
  | .ok rs =>
    match Partition.unitGates p query with
    | .error _ => false
    | .ok gs => tilesTo (segsOf rs) n && decide (n ≤ gs.size)

theorem chain_of_perm : ∀ (ts : List (Nat × Nat)) (a m : Nat), ts.Pairwise (fun x y => x.1 ≤ y.1) →
    (segUnits ts).Perm (List.range' a m) → chain ts a (a + m) = true := by
  intro ts
  induction ts with
  | nil =>
    intro a m _ h
    have := h.length_eq
    simp [segUnits] at this
    subst this; simp [chain]
  | cons s ts ih =>
    intro a m hp h
    obtain ⟨lo, hi⟩ := s
    rw [List.pairwise_cons] at hp
    simp only [segUnits, List.flatMap_cons] at h
    simp only [chain]
    split
    · rename_i hle
      rw [show hi - lo = 0 by omega, List.range'_zero, List.nil_append] at h
      exact ih a m hp.2 h
    · rename_i hlt
      have hlo : lo ∈ List.range' a m := h.mem_iff.1 (List.mem_append_left _ (by simp [List.mem_range'_1]; omega))
      have hhi : hi - 1 ∈ List.range' a m := h.mem_iff.1 (List.mem_append_left _ (by simp [List.mem_range'_1]; omega))
      simp only [List.mem_range'_1] at hlo hhi
      have ha : a ∈ List.range' lo (hi - lo) ++ segUnits ts := h.mem_iff.2 (by simp [List.mem_range'_1]; omega)
      have hle : lo ≤ a := by
        rcases List.mem_append.1 ha with ha | ha
        · simp [List.mem_range'_1] at ha; omega
        · obtain ⟨y, hy, hay⟩ := List.mem_flatMap.1 ha
          simp [List.mem_range'_1] at hay
          have := hp.1 y hy
          omega
      have e : lo = a := by omega
      subst e
      have split := @List.range'_append lo (hi - lo) (lo + m - hi) 1
      simp only [Nat.one_mul] at split
      rw [show hi - lo + (lo + m - hi) = m by omega, show lo + (hi - lo) = hi by omega] at split
      rw [← split, List.perm_append_left_iff] at h
      have := ih hi (lo + m - hi) hp.2 h
      rw [show hi + (lo + m - hi) = lo + m by omega] at this
      simp [this]

/-- Segments tile `0, …, n - 1` exactly when their units are those, in some order. -/
theorem tilesTo_iff (ss : List (Nat × Nat)) (n : Nat) : tilesTo ss n = true ↔ (segUnits ss).Perm (List.range n) := by
  have hperm : (segUnits (ss.mergeSort fun a b => decide (a.1 ≤ b.1))).Perm (segUnits ss) :=
    List.Perm.flatMap_right _ (List.mergeSort_perm _ _)
  rw [List.range_eq_range']
  unfold tilesTo
  constructor
  · intro h
    have := (chain_iff _ 0 n).1 (by simpa using h)
    exact hperm.symm.trans (this ▸ List.Perm.refl _)
  · intro h
    have hs := List.pairwise_mergeSort (le := fun a b : Nat × Nat => decide (a.1 ≤ b.1))
      (fun a b c h1 h2 => by simp at h1 h2 ⊢; omega) (fun a b => by simp; omega) ss
    have := chain_of_perm _ 0 n (hs.imp fun h => by simpa using h) (hperm.trans h)
    simpa using this

/-- `popTiles` is its statement read off the layout: the layout is defined and its population's units are `0, …, n - 1`
in some order. -/
theorem popTiles_iff (p : Program) (query : Json) (n : Nat) :
    popTiles p query n = true ↔
      ∃ l, layout p query = .ok l ∧ ((popOf l).map (·.unit)).Perm ((List.range n).map some) := by
  unfold popTiles
  cases h1 : Partition.evaluate p query with
  | error e => simp only [Bool.false_eq_true, false_iff]; unfold layout; rw [h1]; rintro ⟨l, hl, _⟩; cases hl
  | ok rs =>
    cases h2 : Partition.unitGates p query with
    | error e =>
      simp only [Bool.false_eq_true, false_iff]; unfold layout; rw [h1, h2]; rintro ⟨l, hl, _⟩; cases hl
    | ok gs =>
      simp only [Bool.and_eq_true, decide_eq_true_eq, tilesTo_iff]
      constructor
      · rintro ⟨ht, hn⟩
        have hall : ∀ u ∈ segUnits (segsOf rs), u < gs.size := fun u hu => by
          have := (ht.mem_iff.1 hu); simp at this; omega
        obtain ⟨l, hl, hu⟩ := layout_ok p query rs gs h1 h2 hall
        exact ⟨l, hl, hu ▸ ht.map some⟩
      · rintro ⟨l, hl, hp⟩
        by_cases hall : ∀ u ∈ segUnits (segsOf rs), u < gs.size
        · obtain ⟨l', hl', hu⟩ := layout_ok p query rs gs h1 h2 hall
          rw [hl] at hl'; cases hl'
          rw [hu] at hp
          have ht := hp.map (·.getD 0)
          simp only [List.map_map, Function.comp_def, Option.getD_some, List.map_id'] at ht
          refine ⟨ht, ?_⟩
          cases n with
          | zero => exact Nat.zero_le _
          | succ k => exact Nat.succ_le_of_lt (hall k (ht.mem_iff.2 (by simp)))
        · simp only [Classical.not_forall, Nat.not_lt] at hall
          obtain ⟨u, hu, hge⟩ := hall
          obtain ⟨e, he⟩ := layout_err p query rs gs h1 h2 u hu (by omega)
          rw [hl] at he; cases he

/-- `popOk` asks more than `popTiles`: units in order are units in some order. -/
theorem popTiles_of_popOk (p : Program) (query : Json) (n : Nat) (h : popOk p query n = true) :
    popTiles p query n = true := by
  unfold popOk at h
  split at h
  · cases h
  · rename_i l hl
    exact (popTiles_iff p query n).2 ⟨l, hl, by rw [of_decide_eq_true h]⟩

#guard tilesTo [(0, 1), (3, 5), (1, 3)] 5 && !chain [(0, 1), (3, 5), (1, 3)] 0 5
#guard tilesTo [(2, 2), (0, 2)] 2
#guard !tilesTo [(0, 2), (1, 3)] 3
#guard !tilesTo [(0, 1), (2, 3)] 3
#guard !tilesTo [(0, 1), (1, 3)] 2
#guard !tilesTo [(0, 1), (0, 1)] 1

end Spot.Slots
