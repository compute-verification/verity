module

public import constructions.FlockTyped.Extractor

/-! The authenticated positions and caps depend only on the schedule,
initial cap, fold messages and challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

theorem foldl_tails_eq {σ α β γ : Type} (f : σ × List β × List γ → α → σ × List β × List γ) (g : α → β) (h : α → γ)
    (step : ∀ acc a, (f acc a).2.1 = acc.2.1 ++ [g a] ∧ (f acc a).2.2 = acc.2.2 ++ [h a]) :
    ∀ (l : List α) (init : σ × List β × List γ),
      (l.foldl f init).2.1 = init.2.1 ++ l.map g ∧ (l.foldl f init).2.2 = init.2.2 ++ l.map h
  | [], _ => by simp
  | a :: l, init => by
    rw [List.foldl_cons, (foldl_tails_eq f g h step l _).1, (foldl_tails_eq f g h step l _).2, (step init a).1,
      (step init a).2]
    simp

/-- An entry is of the level its index names, with that level's parameters and cap, at one of its positions. -/
theorem mem_entries_pos {Digest : Type} {levels : List (Level × List Digest × List Nat)} {o : Openings Digest} {e : Entry Digest}
    (h : e ∈ entries levels o) : ∃ pos, levels[e.level]? = some (e.lv, e.cap, pos) ∧ e.pos ∈ pos := by
  unfold entries at h
  obtain ⟨⟨⟨lv, cap, pos⟩, l⟩, hz, he⟩ := List.mem_flatMap.mp h
  obtain ⟨⟨p, row, salt, path⟩, hp, rfl⟩ := List.mem_map.mp he
  exact ⟨pos, List.mem_zipIdx_iff_getElem?.mp hz, (List.of_mem_zip hp).1⟩

variable {E : Type} {Digest : Type} {A : Type}

/-- The levels whose paths the verifier checks, even on malformed inputs. -/
def checkedLevels (low : E → Nat) (sch : List Level) (cap : List Digest)
    (folds : List (Fold Digest A)) (c : OpeningCoins E) : List (Level × List Digest × List Nat) :=
  sch.zip ((cap :: ((List.range (sch.length - 1)).zip (folds.zip c.folds)).map fun z => z.2.1.cap).zip
        ((((List.range (sch.length - 1)).zip (folds.zip c.folds)).map fun z =>
          positions low (sch.getD z.1 noLevel) z.2.2.query.queries) ++
          [positions low (sch.getD (sch.length - 1) noLevel) c.query.queries]))

section
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]
  (ω : Nat → E) (pack : Word → E) (low : E → Nat) {Digest : Type}

/-- **The levels the opening's check reads**: the schedule's, under the cap given and then each fold's, at each level
    below the last its fold coins' queries' positions and at the last the last queries'. -/
theorem checkFrom_levels (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest A)) (last : List (Said A)) (word : List A) (c : OpeningCoins E) (o : Openings Digest)
    (start : Carried E A) :
    (checkFrom ω pack low sch S cap basis folds last word c o start).2.2 =
      checkedLevels low sch cap folds c := by
  unfold checkFrom
  dsimp only
  rw [(foldl_tails_eq _ (fun x => x.2.1.cap) (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries)
    (fun acc a => ⟨rfl, rfl⟩) _ _).1, (foldl_tails_eq _ (fun x => x.2.1.cap)
      (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries) (fun acc a => ⟨rfl, rfl⟩) _ _).2]
  rfl
end

/-- Entry zero uses the initial cap. Every later level uses the cap
of the preceding fold, even when the answer lists have wrong lengths. -/
theorem checked_entry (low : E → Nat) (sch : List Level) (cap : List Digest)
    (folds : List (Fold Digest A)) (c : OpeningCoins E) (o : Openings Digest) {e : Entry Digest}
    (he : e ∈ entries (checkedLevels low sch cap folds c) o) :
    e.level < sch.length ∧ e.lv = sch.getD e.level noLevel ∧
      e.cap = (cap :: folds.map (·.cap)).getD e.level [] := by
  obtain ⟨pos, hl, -⟩ := mem_entries_pos he
  unfold checkedLevels at hl
  obtain ⟨hs, hc⟩ := List.getElem?_zip_eq_some.mp hl
  obtain ⟨hcap, -⟩ := List.getElem?_zip_eq_some.mp hc
  refine ⟨(List.getElem?_eq_some_iff.mp hs).1, by simp [List.getD_eq_getElem?_getD, hs], ?_⟩
  cases hj : e.level with
  | zero =>
    rw [hj, List.getElem?_cons_zero] at hcap
    exact (Option.some.inj hcap).symm
  | succ j =>
    rw [hj, List.getElem?_cons_succ, List.getElem?_map] at hcap
    obtain ⟨z, hz, hzc⟩ := Option.map_eq_some_iff.mp hcap
    obtain ⟨-, hf⟩ := List.getElem?_zip_eq_some.mp hz
    obtain ⟨hf1, -⟩ := List.getElem?_zip_eq_some.mp hf
    simp [List.getD_eq_getElem?_getD, hf1, hzc]

end Constructions.FlockTyped
