module

public import Proofs.Properties.Spec.ListWithStep

/-!
# A list's soundness from an entry's where entries have attesters: the move a step makes

The move a step makes among any number of honest parties and the prover (`pick_lifts`): where each party's move in the
list is its move in entry `k` under `k`, or that move is not real and the list's is after entry `k` (`Lifts`), the list
makes the entry's move under `k`, and where the entry makes none, the list makes none or one after entry `k`.
-/

@[expose] public section

namespace Core.Spec.ListWith

open Verity ListSim

/-- The move is an abort. -/
def aborts : Move → Bool
  | .abort .. => true
  | _ => false

/-- A move `b` of the list stands for a move `a` of entry `k`: `b` is `a` under `k`, or `a` is not real and `b`, where
real, is after entry `k` or an abort. -/
def Lifts (k : Nat) (a b : Move) : Prop :=
  (real a = true ∧ b = a.under k) ∨ (real a = false ∧ (real b = true → High k b ∨ aborts b = true))

theorem lifts_real {k : Nat} {a b : Move} (h : Lifts k a b) (ha : real a = true) : real b = true := by
  rcases h with ⟨_, rfl⟩ | ⟨h, _⟩
  · rw [real_under]; exact ha
  · rw [ha] at h; cases h

theorem firstMove_real (L : List (Party × Move)) :
    firstMove L = (L.filter fun y => real y.2).foldl pickNext none := by
  unfold firstMove
  congr 1
  apply List.filter_congr
  intro y _
  rcases y with ⟨_, _ | _ | _ | _ | _ | _⟩ <;> rfl

/-- No party has two moves in `L`. -/
def Distinct (L : List (Party × Move)) : Prop := ∀ a ∈ L, ∀ b ∈ L, a.1 = b.1 → a = b

theorem firstMove_best {L : List (Party × Move)} (h : Distinct L) :
    Best (L.filter fun y => real y.2) (firstMove L) := by
  rw [firstMove_real]
  have hd : ∀ a ∈ [] ++ L.filter (fun y => real y.2), ∀ b ∈ [] ++ L.filter (fun y => real y.2), a.1 = b.1 → a = b :=
    fun a ha b hb => by
      simp only [List.nil_append, List.mem_filter] at ha hb
      exact h a ha.1 b hb.1
  simpa using best_foldl (L.filter fun y => real y.2) [] none hd rfl

theorem distinct_filter {L : List (Party × Move)} (h : Distinct L) (q : Party × Move → Bool) : Distinct (L.filter q) :=
  fun a ha b hb => h a (List.mem_filter.mp ha).1 b (List.mem_filter.mp hb).1

/-- Where the prover asks to move first and its move is real, the step makes it. -/
theorem pickOf_prover {L : List (Party × Move)} (h : Distinct L) {m : Move} (hm : (.prover, m) ∈ L)
    (hr : real m = true) : pickOf true L = some (.prover, m) := by
  unfold pickOf
  have hb := firstMove_best (distinct_filter h fun (p, _) => p == .prover)
  rcases hf : firstMove (L.filter fun (p, _) => p == .prover) with _ | r
  · rw [hf] at hb
    simp only [Best] at hb
    have : (Party.prover, m) ∈ (L.filter fun (p, _) => p == .prover).filter fun y => real y.2 := by
      simp [List.mem_filter, hm, hr]
    rw [hb] at this; cases this
  · rw [hf] at hb
    obtain ⟨hr1, _⟩ := hb
    simp only [List.mem_filter, beq_iff_eq] at hr1
    simp only [ite_true, Option.some_or]
    congr 1
    exact h _ hr1.1.1 _ hm hr1.1.2

theorem distinct_map (ps : List Party) (g : Party → Move) : Distinct (ps.map fun q => (q, g q)) := by
  intro a ha b hb h
  obtain ⟨p, _, rfl⟩ := List.mem_map.mp ha
  obtain ⟨p', _, rfl⟩ := List.mem_map.mp hb
  simp only at h
  subst h; rfl

theorem pickOf_firstMove {L : List (Party × Move)} {f : Bool} (h : f = true → ∀ m, (.prover, m) ∈ L → real m = false) :
    pickOf f L = firstMove L := by
  unfold pickOf
  cases f with
  | false => simp
  | true =>
    have : firstMove (L.filter fun (p, _) => p == .prover) = none := by
      rw [firstMove_real]
      have he : ((L.filter fun (p, _) => p == .prover).filter fun y => real y.2) = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro y hy
        simp only [List.mem_filter, beq_iff_eq] at hy
        obtain ⟨⟨hyL, hyp⟩, hyr⟩ := hy
        rcases y with ⟨q, m⟩
        simp only at hyp hyr
        subst hyp
        rw [h rfl m hyL] at hyr; cases hyr
      rw [he]; rfl
    simp [this]

/-- The moves of the honest parties `hs` by `a`, then the prover's `m`. -/
def movesBy (hs : List Party) (a : Party → Move) (m : Move) : List (Party × Move) :=
  (hs ++ [Party.prover]).map fun q => (q, if q = Party.prover then m else a q)

theorem before_under {k : Nat} {a b : Party × Move} (ha : real a.2 = true) (hb : real b.2 = true) (h : Before a b) :
    Before (a.1, a.2.under k) (b.1, b.2.under k) := by
  unfold Before at h ⊢
  simp only [position_under _ _ ha, position_under _ _ hb]
  rcases h with h | ⟨h1, h2⟩
  · exact .inl (List.cons_lt_cons_iff.mpr (.inr ⟨rfl, h⟩))
  · exact .inr ⟨by rw [h1], h2⟩

theorem before_high {k : Nat} {a b : Party × Move} (ha : real a.2 = true) (hb : real b.2 = true) (h : High k b.2) :
    Before (a.1, a.2.under k) b := by
  left
  simp only [position_under _ _ ha]
  cases hp : b.2.position with
  | nil => exact absurd hp (position_ne_nil _ hb)
  | cons j rest => exact List.cons_lt_cons_iff.mpr (.inl (h j rest hp))

theorem before_asymm {a b : Party × Move} (h1 : Before a b) (h2 : Before b a) : False := by
  rcases h1 with b₁ | ⟨e₁, a₁⟩ <;> rcases h2 with b₂ | ⟨e₂, a₂⟩
  · exact List.lt_asymm b₁ b₂
  · exact List.lt_irrefl _ (e₂ ▸ b₁)
  · exact List.lt_irrefl _ (e₁ ▸ b₂)
  · simp [ahead_asymm a₁] at a₂

/-- Where each party's move in the list stands for its move in entry `k`, the best of the list's real moves is the
best of the entry's under `k` or an abort, and where the entry has none, it is after entry `k` or an abort. -/
theorem best_lifts (k : Nat) (ps : List Party) (gS gL : Party → Move) (h : ∀ q ∈ ps, Lifts k (gS q) (gL q)) :
    (∀ r b, Best ((ps.map fun q => (q, gS q)).filter fun y => real y.2) (some r) →
      Best ((ps.map fun q => (q, gL q)).filter fun y => real y.2) (some b) →
        b = (r.1, r.2.under k) ∨ aborts b.2 = true) ∧
    (Best ((ps.map fun q => (q, gS q)).filter fun y => real y.2) none →
      ∀ y ∈ (ps.map fun q => (q, gL q)).filter fun y => real y.2, High k y.2 ∨ aborts y.2 = true) := by
  refine ⟨fun r b ⟨hr, hall⟩ ⟨hb, hballL⟩ => ?_, fun hn y hy => ?_⟩
  · simp only [List.mem_filter, List.mem_map] at hr
    obtain ⟨⟨p, hp, rfl⟩, hrr⟩ := hr
    simp only at hrr
    have hL : gL p = (gS p).under k := by
      rcases h p hp with ⟨_, h1⟩ | ⟨h1, _⟩
      · exact h1
      · rw [hrr] at h1; cases h1
    have hru : (p, (gS p).under k) ∈ (ps.map fun q => (q, gL q)).filter fun y => real y.2 := by
      simp only [List.mem_filter, List.mem_map]
      exact ⟨⟨p, hp, by rw [hL]⟩, by rw [real_under]; exact hrr⟩
    have hbr := hballL _ hru
    simp only [List.mem_filter, List.mem_map] at hb
    obtain ⟨⟨p', hp', rfl⟩, hyr⟩ := hb
    simp only at hyr
    rcases h p' hp' with ⟨hS', hL'⟩ | ⟨_, hH⟩
    · have hmem : (p', gS p') ∈ (ps.map fun q => (q, gS q)).filter fun y => real y.2 := by
        simp only [List.mem_filter, List.mem_map]; exact ⟨⟨p', hp', rfl⟩, hS'⟩
      rcases hall _ hmem with he | hbf
      · left
        simp only [Prod.mk.injEq] at he
        obtain ⟨rfl, -⟩ := he
        rw [hL']
      · have h1 := before_under (k := k) (a := (p, gS p)) (b := (p', gS p')) hrr hS' hbf
        rw [← hL'] at h1
        rcases hbr with he | h2
        · left; exact he.symm
        · exact (before_asymm h1 h2).elim
    · rcases hH hyr with hH | hab
      · have h1 := before_high (a := (p, gS p)) (b := (p', gL p')) hrr hyr hH
        rcases hbr with he | h2
        · left; exact he.symm
        · exact (before_asymm h1 h2).elim
      · right; exact hab
  · simp only [Best] at hn
    simp only [List.mem_filter, List.mem_map] at hy
    obtain ⟨⟨p', hp', rfl⟩, hyr⟩ := hy
    simp only at hyr ⊢
    rcases h p' hp' with ⟨hS', _⟩ | ⟨_, hH⟩
    · have hmem : (p', gS p') ∈ (ps.map fun q => (q, gS q)).filter fun y => real y.2 := by
        simp only [List.mem_filter, List.mem_map]; exact ⟨⟨p', hp', rfl⟩, hS'⟩
      rw [hn] at hmem; cases hmem
    · exact hH hyr

theorem mem_movesBy_prover {hs : List Party} {a : Party → Move} {m m' : Move}
    (h : (.prover, m') ∈ movesBy hs a m) : m' = m := by
  simp only [movesBy, List.mem_map, List.mem_append, List.mem_singleton, Prod.mk.injEq] at h
  obtain ⟨q, hq, rfl, h2⟩ := h
  simp at h2; exact h2.symm

theorem prover_mem_movesBy (hs : List Party) (a : Party → Move) (m : Move) : (.prover, m) ∈ movesBy hs a m := by
  simp [movesBy]

/-- **The move a step makes, where the list's moves stand for the entry's**: where the entry makes a move, the list
makes it under `k` or an abort; where the entry makes none, the list makes none, one after entry `k` or an abort. -/
theorem pick_lifts (k : Nat) {hs : List Party} (aS aL : Party → Move) (mS mL : Move) (f f' : Bool)
    (ha : ∀ q ∈ hs, Lifts k (aS q) (aL q)) (hm : Lifts k mS mL)
    (hf : (f = true ∧ real mS = true) ↔ (f' = true ∧ real mL = true)) :
    (∀ q mv, pickOf f (movesBy hs aS mS) = some (q, mv) →
      pickOf f' (movesBy hs aL mL) = some (q, mv.under k) ∨
        ∃ q' mv', pickOf f' (movesBy hs aL mL) = some (q', mv') ∧ aborts mv' = true) ∧
    (pickOf f (movesBy hs aS mS) = none → ∀ q mv, pickOf f' (movesBy hs aL mL) = some (q, mv) →
      High k mv ∨ aborts mv = true) := by
  by_cases hpf : f = true ∧ real mS = true
  · obtain ⟨hf1, hr⟩ := hpf
    have hL : mL = mS.under k := by
      rcases hm with ⟨_, h1⟩ | ⟨h1, _⟩
      · exact h1
      · rw [hr] at h1; cases h1
    obtain ⟨hf1', _⟩ := hf.mp ⟨hf1, hr⟩
    have h1 := pickOf_prover (distinct_map _ _) (prover_mem_movesBy hs aS mS) hr
    have h2 := pickOf_prover (distinct_map _ _) (prover_mem_movesBy hs aL mL) (lifts_real hm hr)
    simp only [movesBy] at h1 h2 ⊢
    rw [hf1] at ⊢; rw [hf1']
    refine ⟨fun q mv h => ?_, fun h => ?_⟩
    · rw [h1] at h; cases h; left; rw [h2, hL]
    · rw [h1] at h; cases h
  · have hpf' : ¬ (f' = true ∧ real mL = true) := fun h => hpf (hf.mpr h)
    have e1 : pickOf f (movesBy hs aS mS) = firstMove (movesBy hs aS mS) := by
      refine pickOf_firstMove fun hf1 m hm' => ?_
      rw [mem_movesBy_prover hm']
      cases h : real mS
      · rfl
      · exact absurd ⟨hf1, h⟩ hpf
    have e2 : pickOf f' (movesBy hs aL mL) = firstMove (movesBy hs aL mL) := by
      refine pickOf_firstMove fun hf1 m hm' => ?_
      rw [mem_movesBy_prover hm']
      cases h : real mL
      · rfl
      · exact absurd ⟨hf1, h⟩ hpf'
    rw [e1, e2]
    have hl : ∀ q ∈ hs ++ [Party.prover], Lifts k (if q = Party.prover then mS else aS q)
        (if q = Party.prover then mL else aL q) := by
      intro q hq
      by_cases hqp : q = .prover
      · simp only [hqp, ite_true]; exact hm
      · simp only [hqp, ite_false]
        rcases List.mem_append.mp hq with hq | hq
        · exact ha q hq
        · simp at hq; exact absurd hq hqp
    obtain ⟨b1, b2⟩ := best_lifts k (hs ++ [Party.prover]) _ _ hl
    have bS := firstMove_best (distinct_map (hs ++ [Party.prover]) fun q => if q = Party.prover then mS else aS q)
    have bL := firstMove_best (distinct_map (hs ++ [Party.prover]) fun q => if q = Party.prover then mL else aL q)
    simp only [movesBy] at bS bL ⊢
    refine ⟨fun q mv h => ?_, fun h q mv h' => ?_⟩
    · rw [h] at bS
      rcases hL : firstMove ((hs ++ [Party.prover]).map fun q => (q, if q = Party.prover then mL else aL q)) with
        _ | b
      · rw [hL] at bL
        simp only [Best] at bL
        have hru := bS.1
        simp only [List.mem_filter, List.mem_map] at hru
        obtain ⟨⟨p, hp, hpe⟩, hrr⟩ := hru
        simp only [Prod.mk.injEq] at hpe
        obtain ⟨rfl, hpe⟩ := hpe
        have hmem : (p, if p = Party.prover then mL else aL p) ∈
            ((hs ++ [Party.prover]).map fun q => (q, if q = Party.prover then mL else aL q)).filter
              fun y => real y.2 := by
          simp only [List.mem_filter, List.mem_map]
          refine ⟨⟨p, hp, rfl⟩, lifts_real (hl p hp) ?_⟩
          rw [hpe]; exact hrr
        rw [bL] at hmem; cases hmem
      · rw [hL] at bL
        rcases b1 _ _ bS bL with he | hab
        · left; rw [he]
        · right; exact ⟨b.1, b.2, rfl, hab⟩
    · rw [h] at bS
      rw [h'] at bL
      exact b2 bS _ bL.1

theorem position_inEntry' (a : Move) (k : Nat) (h : inEntry k a = true) : ∃ rest, a.position = k :: rest ∧ rest ≠ [] := by
  rcases a with ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | _ | _ | _ <;>
    simp_all [inEntry, Move.position]

theorem head_le_of_before {a b : Party × Move} {i j : Nat} {r r' : List Nat} (h : Before a b)
    (ha : a.2.position = i :: r) (hb : b.2.position = j :: r') : i ≤ j := by
  rcases h with h | ⟨h, _⟩
  · rw [ha, hb, List.cons_lt_cons_iff] at h; omega
  · rw [ha, hb] at h; cases h; exact le_refl _

theorem before_of_head {a b : Party × Move} {i j : Nat} {r r' : List Nat} (ha : a.2.position = i :: r)
    (hb : b.2.position = j :: r') (h : i < j) : Before a b := by
  left; rw [ha, hb]; exact List.cons_lt_cons_iff.mpr (.inl h)

theorem position_cons {a : Move} (h : real a = true) : ∃ j rest, a.position = j :: rest := by
  cases hp : a.position with
  | nil => exact absurd hp (position_ne_nil _ h)
  | cons j rest => exact ⟨j, rest, rfl⟩

theorem mem_movesBy {hs : List Party} {a : Party → Move} {m : Move} {y : Party × Move} :
    y ∈ movesBy hs a m ↔ (y.1 ∈ hs ∨ y.1 = .prover) ∧ y.2 = if y.1 = .prover then m else a y.1 := by
  rcases y with ⟨p, mv⟩
  simp only [movesBy, List.mem_map, List.mem_append, List.mem_singleton, Prod.mk.injEq]
  constructor
  · rintro ⟨q, hq, rfl, rfl⟩; exact ⟨hq, rfl⟩
  · rintro ⟨hq, rfl⟩; exact ⟨p, hq, rfl, rfl⟩

theorem beats_head {k : Nat} {m : Move} (h : beats k m = true) :
    ∃ i r, m.position = i :: r ∧ (i < k ∨ (i = k ∧ r = [])) := by
  unfold beats at h
  cases hp : m.position with
  | nil => rw [hp] at h; cases h
  | cons i r =>
    rw [hp] at h
    refine ⟨i, r, rfl, ?_⟩
    simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq, List.isEmpty_iff] at h
    exact h

/-- **The move a step makes where a move outside entry `k` comes first**: where some honest party's move is before
entry `k` and the same in the list and in the list as the simulation has it (`aW`), or the prover's move outside entry
`k` is first or before entry `k`, both make one move outside entry `k`, or the list makes an abort. -/
theorem pick_aside (k : Nat) {hs : List Party} (hp : Party.prover ∉ hs) (aL aW : Party → Move) (m : Move) (f : Bool)
    (hq : ∀ q ∈ hs, aL q = aW q ∨
      (real (aW q) = false ∧ (real (aL q) = true → High k (aL q) ∨ aborts (aL q) = true)) ∨
      ((real (aL q) = true → inEntry k (aL q) = true) ∧ (real (aW q) = true → High k (aW q))))
    (hW : ∀ q ∈ hs, real (aW q) = true → ∃ j b, j ≠ k ∧ real b = true ∧ aW q = b.under j)
    (hj : (∃ q ∈ hs, aL q = aW q ∧ real (aL q) = true ∧ ∃ j rest, (aL q).position = j :: rest ∧ j < k) ∨
      (real m = true ∧ inEntry k m = false ∧ (f = true ∨ beats k m = true)))
    (hx : ¬ (real m = true ∧ inEntry k m = true ∧ f = true)) :
    (∃ q mv, pickOf f (movesBy hs aL m) = some (q, mv) ∧ pickOf f (movesBy hs aW m) = some (q, mv) ∧
      inEntry k mv = false ∧ (q ≠ .prover → mv = aW q)) ∨
    ∃ q mv, pickOf f (movesBy hs aL m) = some (q, mv) ∧ aborts mv = true := by
  by_cases hpf : f = true ∧ real m = true
  · left
    refine ⟨.prover, m, ?_, ?_, ?_, fun h => absurd rfl h⟩
    · rw [hpf.1]; exact pickOf_prover (distinct_map _ _) (prover_mem_movesBy hs aL m) hpf.2
    · rw [hpf.1]; exact pickOf_prover (distinct_map _ _) (prover_mem_movesBy hs aW m) hpf.2
    · cases h : inEntry k m
      · rfl
      · exact absurd ⟨hpf.2, h, hpf.1⟩ hx
  have e : ∀ a : Party → Move, pickOf f (movesBy hs a m) = firstMove (movesBy hs a m) := fun a =>
    pickOf_firstMove fun hf1 m' hm' => by
      rw [mem_movesBy_prover hm']
      cases h : real m
      · rfl
      · exact absurd ⟨hf1, h⟩ hpf
  rw [e, e]
  have bL := firstMove_best (distinct_map (hs ++ [Party.prover]) fun q => if q = Party.prover then m else aL q)
  have bW := firstMove_best (distinct_map (hs ++ [Party.prover]) fun q => if q = Party.prover then m else aW q)
  have memF : ∀ (a : Party → Move) (y : Party × Move),
      y ∈ (movesBy hs a m).filter (fun y => real y.2) ↔
        ((y.1 ∈ hs ∨ y.1 = .prover) ∧ y.2 = if y.1 = .prover then m else a y.1) ∧ real y.2 = true := by
    intro a y
    rw [List.mem_filter, mem_movesBy]
  change Best ((movesBy hs aL m).filter fun y => real y.2) (firstMove (movesBy hs aL m)) at bL
  change Best ((movesBy hs aW m).filter fun y => real y.2) (firstMove (movesBy hs aW m)) at bW
  have honest_mem : ∀ (a : Party → Move) q, q ∈ hs → real (a q) = true → (q, a q) ∈ (movesBy hs a m).filter
      (fun y => real y.2) := fun a q hq hr =>
    (memF a _).mpr ⟨⟨.inl hq, by simp [show q ≠ .prover from fun h => hp (h ▸ hq)]⟩, hr⟩
  have prover_mem : ∀ (a : Party → Move), real m = true → (Party.prover, m) ∈ (movesBy hs a m).filter
      (fun y => real y.2) := fun a hr => (memF a _).mpr ⟨⟨.inr rfl, by simp⟩, hr⟩
  generalize hFL : firstMove (movesBy hs aL m) = oL at bL ⊢
  generalize hFW : firstMove (movesBy hs aW m) = oW at bW ⊢
  rcases oL with _ | b
  · exfalso
    simp only [Best] at bL
    rcases hj with ⟨q, hqs, _, hr, _⟩ | ⟨hr, _, _⟩
    · have := honest_mem aL q hqs hr; rw [bL] at this; cases this
    · have := prover_mem aL hr; rw [bL] at this; cases this
  obtain ⟨hbm, hallL⟩ := bL
  by_cases hab : aborts b.2 = true
  · exact .inr ⟨b.1, b.2, rfl, hab⟩
  left
  simp only [Bool.not_eq_true] at hab
  obtain ⟨⟨hb1, hb2⟩, hbr⟩ := (memF aL b).mp hbm
  obtain ⟨i, r, hbi⟩ := position_cons hbr
  -- the simulation's real moves outside the list's are after entry `k` where no honest move is before it
  have finish : b.1 = .prover ∨ (b.1 ∈ hs ∧ aL b.1 = aW b.1) →
      (∀ p ∈ hs, real (aW p) = true → aL p ≠ aW p → Before b (p, aW p)) → inEntry k b.2 = false →
      ∃ q mv, some b = some (q, mv) ∧ oW = some (q, mv) ∧ inEntry k mv = false ∧ (q ≠ .prover → mv = aW q) := by
    intro hwho hout hin
    have hbW : b ∈ (movesBy hs aW m).filter (fun y => real y.2) := by
      refine (memF aW b).mpr ⟨⟨hb1, ?_⟩, hbr⟩
      rcases hwho with h | ⟨_, h⟩
      · rw [hb2]; simp [h]
      · rw [hb2]; by_cases h' : b.1 = .prover <;> simp [h', h]
    have hBW : Best ((movesBy hs aW m).filter fun y => real y.2) (some b) := by
      refine ⟨hbW, fun y hy => ?_⟩
      obtain ⟨⟨hy1, hy2⟩, hyr⟩ := (memF aW y).mp hy
      by_cases hyp : y.1 = .prover
      · refine hallL y ((memF aL y).mpr ⟨⟨hy1, ?_⟩, hyr⟩)
        rw [hy2]; simp [hyp]
      · have hys : y.1 ∈ hs := hy1.resolve_right hyp
        simp only [hyp, ite_false] at hy2
        by_cases heq : aL y.1 = aW y.1
        · refine hallL y ((memF aL y).mpr ⟨⟨hy1, ?_⟩, hyr⟩)
          rw [hy2]; simp [hyp, heq]
        · right
          have := hout y.1 hys (hy2 ▸ hyr) heq
          rcases y with ⟨y1, y2⟩
          simp only at hy2; subst hy2; exact this
    rcases oW with _ | c
    · simp only [Best] at bW; rw [bW] at hbW; cases hbW
    · rw [best_unique bW hBW]
      refine ⟨b.1, b.2, rfl, rfl, hin, fun h => ?_⟩
      rcases hwho with h' | ⟨_, h'⟩
      · exact absurd h' h
      · rw [hb2]; simp [h, h']
  by_cases hE : ∃ q ∈ hs, aL q = aW q ∧ real (aL q) = true ∧ ∃ j rest, (aL q).position = j :: rest ∧ j < k
  · obtain ⟨q0, hq0, he0, hr0, j0, r0, hp0, hj0⟩ := hE
    have hik : i < k := by
      rcases hallL (q0, aL q0) (honest_mem aL q0 hq0 hr0) with h | h
      · rw [← h] at hbi; simp only at hbi; rw [hp0] at hbi; cases hbi; exact hj0
      · have := head_le_of_before (b := (q0, aL q0)) h hbi hp0; omega
    have hin : inEntry k b.2 = false := by
      cases h : inEntry k b.2
      · rfl
      · obtain ⟨rest, hr', _⟩ := position_inEntry' _ _ h
        rw [hbi] at hr'; cases hr'; omega
    refine finish ?_ ?_ hin
    · by_cases hb1p : b.1 = .prover
      · exact .inl hb1p
      · have hbs : b.1 ∈ hs := hb1.resolve_right hb1p
        simp only [hb1p, ite_false] at hb2
        refine .inr ⟨hbs, ?_⟩
        rcases hq b.1 hbs with h | ⟨_, h⟩ | ⟨h, _⟩
        · exact h
        · rcases h (hb2 ▸ hbr) with hH | hA
          · have := hH i r (hb2 ▸ hbi); omega
          · rw [← hb2, hab] at hA; cases hA
        · obtain ⟨rest, hr', _⟩ := position_inEntry' _ _ (h (hb2 ▸ hbr))
          rw [← hb2, hbi] at hr'; cases hr'; omega
    · intro p hps hpr hne
      rcases hq p hps with h | ⟨h, _⟩ | ⟨_, h⟩
      · exact absurd h hne
      · rw [h] at hpr; cases hpr
      · obtain ⟨j, rest, hjp⟩ := position_cons hpr
        exact before_of_head hbi hjp (by have := h hpr j rest hjp; omega)
  · have hN := hj.resolve_left hE
    obtain ⟨hmr, hmin, hfb⟩ := hN
    have hbt : beats k m = true := hfb.resolve_left fun hf => hpf ⟨hf, hmr⟩
    obtain ⟨i', r', hmi, hik⟩ := beats_head hbt
    -- an honest real move the same in both, or in the simulation, is after entry `k`
    have after : ∀ p ∈ hs, real (aW p) = true → (aL p = aW p ∨ High k (aW p)) →
        ∃ j rest, (aW p).position = j :: rest ∧ k < j := by
      intro p hps hpr hc
      obtain ⟨j, c, hjk, hcr, hc'⟩ := hW p hps hpr
      have hpos : (aW p).position = j :: c.position := by rw [hc']; exact position_under _ _ hcr
      refine ⟨j, c.position, hpos, ?_⟩
      rcases hc with h | h
      · by_contra hlt
        exact hE ⟨p, hps, h, h ▸ hpr, j, c.position, h ▸ hpos, by omega⟩
      · exact h j _ hpos
    have hbp : b = (.prover, m) := by
      rcases hallL _ (prover_mem aL hmr) with h | h
      · exact h.symm
      exfalso
      by_cases hb1p : b.1 = .prover
      · have : b = (.prover, m) := by
          rcases b with ⟨b1, b2⟩; simp only at hb1p hb2; subst hb1p; simp at hb2; rw [hb2]
        rw [this] at h
        rcases h with h | ⟨_, h⟩
        · exact List.lt_irrefl _ h
        · simp [ahead_irrefl] at h
      have hbs : b.1 ∈ hs := hb1.resolve_right hb1p
      simp only [hb1p, ite_false] at hb2
      have hle := head_le_of_before (b := (.prover, m)) h hbi hmi
      rcases hq b.1 hbs with he | ⟨_, h2⟩ | ⟨h3, _⟩
      · obtain ⟨j, rest, hjp, hkj⟩ := after b.1 hbs (he ▸ hb2 ▸ hbr) (.inl he)
        rw [← he, ← hb2, hbi] at hjp; cases hjp; omega
      · rcases h2 (hb2 ▸ hbr) with hH | hA
        · have := hH i r (hb2 ▸ hbi); omega
        · rw [← hb2, hab] at hA; cases hA
      · obtain ⟨rest, hr', hne⟩ := position_inEntry' _ _ (h3 (hb2 ▸ hbr))
        rw [← hb2, hbi] at hr'
        cases hr'
        rcases hik with hik | ⟨rfl, rfl⟩
        · omega
        · rcases h with h | ⟨h, _⟩
          · simp only at h; rw [hbi, hmi] at h
            rcases List.cons_lt_cons_iff.mp h with h | ⟨_, h⟩
            · omega
            · exact List.not_lt_nil _ h
          · simp only at h; rw [hbi, hmi] at h; cases h; exact hne rfl
    subst hbp
    refine finish (.inl rfl) ?_ hmin
    intro p hps hpr hne
    have hc : aL p = aW p ∨ High k (aW p) := by
      rcases hq p hps with h | ⟨h, _⟩ | ⟨_, h⟩
      · exact .inl h
      · rw [h] at hpr; cases hpr
      · exact .inr (h hpr)
    obtain ⟨j, rest, hjp, hkj⟩ := after p hps hpr hc
    exact before_of_head hmi hjp (by rcases hik with h | ⟨h, _⟩ <;> omega)

theorem pickOf_none_of {L : List (Party × Move)} {f : Bool} (h : ∀ y ∈ L, real y.2 = false) : pickOf f L = none := by
  have hn : ∀ L' : List (Party × Move), (∀ y ∈ L', real y.2 = false) → firstMove L' = none := by
    intro L' h'
    rw [firstMove_real]
    have : (L'.filter fun y => real y.2) = [] :=
      List.eq_nil_iff_forall_not_mem.mpr fun y hy => by
        rw [List.mem_filter] at hy; rw [h' y hy.1] at hy; cases hy.2
    rw [this]; rfl
  unfold pickOf
  rw [hn L h, hn _ fun y hy => h y (List.mem_filter.mp hy).1]
  cases f <;> rfl

theorem real_of_pickOf {L : List (Party × Move)} (hL : Distinct L) {f : Bool} (h : pickOf f L = none) :
    ∀ y ∈ L, real y.2 = false := by
  intro y hy
  cases hr : real y.2
  · rfl
  · exfalso
    have hb := firstMove_best hL
    have : firstMove L = none := by
      unfold pickOf at h
      cases hf : firstMove L
      · rfl
      · rw [hf] at h; cases f <;> simp_all
    rw [this] at hb
    simp only [Best] at hb
    have hm : y ∈ L.filter fun y => real y.2 := List.mem_filter.mpr ⟨hy, hr⟩
    rw [hb] at hm; cases hm

/-- The move a step makes stays where its real moves only shrink and keep it. -/
theorem pickOf_sub {L L' : List (Party × Move)} (hL : Distinct L) (hL' : Distinct L')
    (hsub : ∀ y ∈ L', real y.2 = true → y ∈ L) {f : Bool} {r : Party × Move} (h : pickOf f L = some r)
    (hr : r ∈ L') : pickOf f L' = some r := by
  by_cases hp : f = true ∧ ∃ m, (Party.prover, m) ∈ L ∧ real m = true
  · obtain ⟨hf, m, hm, hmr⟩ := hp
    rw [hf, pickOf_prover hL hm hmr] at h
    cases h
    rw [hf]; exact pickOf_prover hL' hr hmr
  · have e : pickOf f L = firstMove L := pickOf_firstMove fun hf m hm => by
      cases h' : real m
      · rfl
      · exact absurd ⟨hf, m, hm, h'⟩ hp
    have e' : pickOf f L' = firstMove L' := pickOf_firstMove fun hf m hm => by
      cases h' : real m
      · rfl
      · exact absurd ⟨hf, m, hsub _ hm h', h'⟩ hp
    have hrr : real r.2 = true := by rcases r with ⟨a, b⟩; exact pickOf_real h
    rw [e] at h
    rw [e']
    have b := firstMove_best hL
    rw [h] at b
    have b' := firstMove_best hL'
    rcases hf' : firstMove L' with _ | r'
    · rw [hf'] at b'
      simp only [Best] at b'
      have : r ∈ L'.filter fun y => real y.2 := List.mem_filter.mpr ⟨hr, hrr⟩
      rw [b'] at this; cases this
    · rw [hf'] at b'
      have hr'L : r' ∈ L.filter fun y => real y.2 := by
        obtain ⟨h1, h2⟩ := List.mem_filter.mp b'.1
        exact List.mem_filter.mpr ⟨hsub _ h1 h2, h2⟩
      rcases b.2 r' hr'L with he | h1
      · rw [he]
      · rcases b'.2 r (List.mem_filter.mpr ⟨hr, hrr⟩) with he | h2
        · rw [he]
        · exact (before_asymm h1 h2).elim

/-- **A step where the simulation's moves are the list's but for waits**: where each honest party's move is the
simulation's, or the simulation's is a wait and the list's no move but an abort, the list's step is the simulation's
or ends with the run's bit. -/
theorem step_aside_wait {hs : List Party} (aL aW : Party → Move) (m : Move) (f : Bool)
    (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (run : Run)
    (h : ∀ q ∈ hs, aL q = aW q ∨ (aW q = .wait (some 0) [] ∧ (real (aL q) = true → aborts (aL q) = true))) :
    step send f (movesBy hs aL m) run = step send f (movesBy hs aW m) run ∨
      ∃ R, step send f (movesBy hs aL m) run = .inl R ∧ R.bit = run.bit := by
  have hsub : ∀ y ∈ movesBy hs aW m, real y.2 = true → y ∈ movesBy hs aL m := by
    intro y hy hyr
    obtain ⟨hy1, hy2⟩ := mem_movesBy.mp hy
    refine mem_movesBy.mpr ⟨hy1, ?_⟩
    rw [hy2]
    by_cases hp : y.1 = .prover
    · simp [hp]
    · simp only [hp, ite_false] at hy2 ⊢
      rcases h y.1 (hy1.resolve_right hp) with he | ⟨hw, _⟩
      · rw [he]
      · rw [hy2, hw] at hyr; cases hyr
  have hdL := distinct_map (hs ++ [Party.prover]) fun q => if q = Party.prover then m else aL q
  have hdW := distinct_map (hs ++ [Party.prover]) fun q => if q = Party.prover then m else aW q
  change Distinct (movesBy hs aL m) at hdL
  change Distinct (movesBy hs aW m) at hdW
  have hend : ∀ R, step send f (movesBy hs aL m) run = .inl R → (∀ p mv, pickOf f (movesBy hs aL m) = some (p, mv) →
      aborts mv = true) → R.bit = run.bit := by
    intro R hR hab
    unfold step at hR
    rcases hpk : pickOf f (movesBy hs aL m) with _ | ⟨p, mv⟩
    · rw [hpk] at hR
      simp only at hR
      split at hR
      · cases hR
      · cases hR; rfl
    · rw [hpk] at hR
      have := hab p mv hpk
      rcases mv with _ | _ | _ | _ | _ | _ <;> simp [aborts] at this
      simp only at hR; cases hR; rfl
  rcases hpk : pickOf f (movesBy hs aL m) with _ | ⟨p, mv⟩
  · have hnr := real_of_pickOf hdL hpk
    have hpW : pickOf f (movesBy hs aW m) = none := pickOf_none_of fun y hy => by
      cases hyr : real y.2
      · rfl
      · rw [hnr y (hsub y hy hyr)] at hyr; cases hyr
    have hwt : waiting (movesBy hs aL m) = true → waiting (movesBy hs aW m) = true := by
      unfold waiting
      simp only [List.any_eq_true]
      rintro ⟨y, hy, hyw⟩
      obtain ⟨hy1, hy2⟩ := mem_movesBy.mp hy
      by_cases hp : y.1 = .prover
      · exact ⟨y, mem_movesBy.mpr ⟨hy1, by rw [hy2]; simp [hp]⟩, hyw⟩
      · simp only [hp, ite_false] at hy2
        have hys := hy1.resolve_right hp
        rcases h y.1 hys with he | ⟨hw, _⟩
        · exact ⟨y, mem_movesBy.mpr ⟨hy1, by rw [hy2, he]; simp [hp]⟩, hyw⟩
        · exact ⟨(y.1, aW y.1), mem_movesBy.mpr ⟨hy1, by simp [hp]⟩, by simp [hw]⟩
    by_cases hw : waiting (movesBy hs aL m) = true
    · left
      unfold step
      rw [hpk, hpW]
      simp only [hw, hwt hw, ite_true]
    · right
      unfold step
      rw [hpk]
      simp only [Bool.not_eq_true] at hw
      simp only [hw, Bool.false_eq_true, ite_false]
      exact ⟨_, rfl, rfl⟩
  · by_cases hab : aborts mv = true
    · right
      rcases hst : step send f (movesBy hs aL m) run with R | R
      · exact ⟨R, rfl, hend R hst fun p' mv' h' => by rw [hpk] at h'; cases h'; exact hab⟩
      · exfalso
        unfold step at hst
        rw [hpk] at hst
        rcases mv with _ | _ | _ | _ | _ | _ <;> simp [aborts] at hab
        cases hst
    · left
      have hrr : real mv = true := pickOf_real hpk
      have hmem : (p, mv) ∈ movesBy hs aW m := by
        have hm := pickOf_mem hpk
        obtain ⟨hy1, hy2⟩ := mem_movesBy.mp hm
        refine mem_movesBy.mpr ⟨hy1, ?_⟩
        by_cases hp : p = .prover
        · simp only [hp, ite_true] at hy2 ⊢; exact hy2
        · simp only [hp, ite_false] at hy2 ⊢
          rcases h p (hy1.resolve_right hp) with he | ⟨_, hA⟩
          · rw [hy2, he]
          · simp only [Bool.not_eq_true] at hab
            rw [hy2] at hrr hab
            rw [hA hrr] at hab; cases hab
      have := pickOf_sub hdL hdW hsub hpk hmem
      unfold step
      rw [hpk, this]
      rcases mv with _ | _ | _ | _ | _ | _ <;> rcases p with _ | _ | _ <;> first | rfl | cases hrr

theorem step_of_pick {L L' : List (Party × Move)} {f : Bool} (send : Party → String → Option String → ByteArray → Flock.V ByteArray)
    (run : Run) {r : Party × Move} (h : pickOf f L = some r) (h' : pickOf f L' = some r) :
    step send f L run = step send f L' run := by
  unfold step
  rw [h, h']
  rcases r with ⟨p, mv⟩
  have hrr := pickOf_real h
  rcases mv with _ | _ | _ | _ | _ | _ <;> rcases p with _ | _ | _ <;> first | rfl | cases hrr

/-- A step reads its moves as a set but for parties that have no move. -/
theorem step_congr_done {L L' : List (Party × Move)} (hL : Distinct L) (hL' : Distinct L')
    (h : ∀ y : Party × Move, (∀ b, y.2 ≠ .done b) → (y ∈ L ↔ y ∈ L'))
    (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (f : Bool) (run : Run) :
    step send f L run = step send f L' run := by
  have nd : ∀ y : Party × Move, real y.2 = true → ∀ b, y.2 ≠ .done b := by
    intro y hy b hb; rw [hb] at hy; cases hy
  have hp : pickOf f L = pickOf f L' := by
    rcases hpk : pickOf f L with _ | r
    · symm
      have hn := real_of_pickOf hL hpk
      exact pickOf_none_of fun y hy => by
        cases hyr : real y.2
        · rfl
        · rw [hn y ((h y (nd y hyr)).mpr hy)] at hyr; cases hyr
    · have hrr : real r.2 = true := by rcases r with ⟨a, b⟩; exact pickOf_real hpk
      exact (pickOf_sub hL hL' (fun y hy hyr => (h y (nd y hyr)).mpr hy) hpk
        ((h r (nd r hrr)).mp (pickOf_mem hpk))).symm
  have hw : waiting L = waiting L' := by
    unfold waiting
    rw [Bool.eq_iff_iff]
    simp only [List.any_eq_true]
    have nw : ∀ y : Party × Move, (y.2 matches .wait (some _) _) = true → ∀ b, y.2 ≠ .done b := by
      intro y hy b hb; rw [hb] at hy; cases hy
    constructor
    · rintro ⟨y, hy, hyw⟩; exact ⟨y, (h y (nw y hyw)).mp hy, hyw⟩
    · rintro ⟨y, hy, hyw⟩; exact ⟨y, (h y (nw y hyw)).mpr hy, hyw⟩
  unfold step
  rw [hp, hw]

/-- **The entry's step as the list's honest parties have it**: where the prover is among the entry's parties and every
other is honest in the list, the entry's step is the one where each honest party not in the entry has no move. -/
theorem step_entry {ps hs : List Party} (hP : Party.prover ∈ ps) (hS : ∀ q ∈ ps, q ≠ .prover → q ∈ hs)
    (g : Party → Move) (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (f : Bool) (run : Run) :
    step send f (ps.map fun p => (p, g p)) run =
      step send f (movesBy hs (fun q => if ps.contains q then g q else .done none) (g .prover)) run := by
  refine step_congr_done (distinct_map _ _) (distinct_map _ _) (fun y hy => ?_) send f run
  change y ∈ ps.map (fun p => (p, g p)) ↔ y ∈ movesBy hs _ _
  rw [mem_movesBy]
  rcases y with ⟨p, mv⟩
  simp only [List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨p', hp', rfl, rfl⟩
    by_cases hpp : p' = .prover
    · subst hpp; exact ⟨.inr rfl, by simp⟩
    · exact ⟨.inl (hS p' hp' hpp), by simp [hpp, hp']⟩
  · rintro ⟨hp1, hp2⟩
    by_cases hpp : p = .prover
    · subst hpp; simp only [ite_true] at hp2; exact ⟨_, hP, rfl, hp2.symm⟩
    · simp only [hpp, ite_false] at hp2
      by_cases hc : ps.contains p = true
      · simp only [hc, ite_true] at hp2
        exact ⟨p, List.contains_iff_mem.mp hc, rfl, hp2.symm⟩
      · simp only [hc, Bool.false_eq_true, ite_false] at hp2
        exact absurd hp2 (hy none)
