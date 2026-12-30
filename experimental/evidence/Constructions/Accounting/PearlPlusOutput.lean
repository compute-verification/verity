module

public import Proofs.Properties.Pouw.PearlPlus.Verdict

/-! The pass loader checks a condition that the standalone tile checker
does not. Follow the same record index through the check and the decode. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.PearlPlus
open Lean PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-- Eligibility of at least one cell, before sampling and pricing. -/
def hasCreditedCell (r : UnitRecord) : Prop :=
  let (cr,cc) := r.credited (List.range r.matmul.m) (List.range r.matmul.n)
  cr.isEmpty = false ∧ cc.isEmpty = false

/-- A credited call in a loaded pass has a served output commitment. -/
theorem loaded_output {coins : EpochCoins} {man : Json} {p : Pass} (h : load coins man = .ok p) :
    ∀ i, i < p.records.length → hasCreditedCell p.records[i]! → ∃ root, p.yRoots[i]! = some root :=
  (load_ok h).output

open PouwVerifier.PearlPlus.Words

/- Both loops in Rule.yReason return early on the first error.
A successful return therefore checks every selected column of every row. -/
private theorem columns {α : Type} (Q : α → Prop)
    (f : α → Option (Option String) × Unit → Id (ForInStep (Option (Option String) × Unit)))
    (step : ∀ a, (f a (none, ()) = .yield (none, ()) ∧ Q a) ∨
      ∃ s, f a (none, ()) = .done (some (some s), ())) :
    ∀ (l : List α) (res : Id _), (forIn l (none, ()) f : Id _) = res →
      (res = (none, ()) ∧ ∀ a ∈ l, Q a) ∨ ∃ s, res = (some (some s), ()) := by
  intro l res eq
  subst res
  induction l with
  | nil => exact .inl ⟨rfl, by simp⟩
  | cons a l ih =>
    rw [List.forIn_cons]
    rcases step a with ⟨ok,h⟩ | ⟨why,error⟩
    · rw [ok]
      rcases ih with ⟨ok,all⟩ | bad
      · exact .inl ⟨ok,List.forall_mem_cons.mpr ⟨h,all⟩⟩
      · exact .inr bad
    · rw [error]
      exact .inr ⟨why,rfl⟩

private theorem width_bound (cols : List Nat) (j : Nat) (mem : j ∈ cols) (w : Nat) :
    j < cols.foldl (fun w k => max w (k + 1)) w := by
  have bound (xs : List Nat) (n : Nat) : n ≤ xs.foldl (fun w k => max w (k+1)) n := by
    induction xs generalizing n with
    | nil => exact Nat.le_refl _
    | cons x xs ih => exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
  induction cols generalizing w with
  | nil => cases mem
  | cons a xs ih =>
    rcases List.mem_cons.mp mem with rfl | rest
    · exact Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_max_right _ _)) (bound xs _)
    · exact ih rest _

/-- For each opened real row and tile column the word exists, even
when the expected value is zero. Column j uses local index z in U. -/
theorem output_eq (rows cols : List Nat) (ops : Ops) (ch : Checked)
    (opened : List (Array Nat)) (h : Rule.yReason rows cols ops ch opened = none) :
    ∀ row ∈ opened.zipIdx, ∀ col ∈ cols.zipIdx,
      row.1[col.1]? = some (Pouw.PearlC.unscale ch.u[row.2]![col.2]! ops.a.alpha[row.2]!
        ops.b.alpha[col.2]! <<< 16) := by
  unfold Rule.yReason at h
  dsimp only at h
  simp only [Id.run_bind] at h
  generalize hres : (forIn opened.zipIdx (none, ()) _ : Id (Option (Option String) × Unit)) = res at h
  refine forIn_all' (fun row => ∀ col ∈ cols.zipIdx,
    row.1[col.1]? = some (Pouw.PearlC.unscale ch.u[row.2]![col.2]! ops.a.alpha[row.2]!
      ops.b.alpha[col.2]! <<< 16)) _ ?_ _ _ _ hres ?_
  · intro row g
    split
    · exact .inr ⟨_,_,rfl⟩
    next width =>
      generalize inner : (forIn cols.zipIdx (none, ()) _ : Id (Option (Option String) × Unit)) = state
      have result := columns (fun col : Nat × Nat =>
        col.1 ∈ cols → row.1[col.1]? = some (Pouw.PearlC.unscale ch.u[row.2]![col.2]!
          ops.a.alpha[row.2]! ops.b.alpha[col.2]! <<< 16)) _ (by
            intro col
            split
            · exact .inr ⟨_,rfl⟩
            next want he =>
              split
              · exact .inr ⟨_,rfl⟩
              next same =>
                refine .inl ⟨rfl,fun mem => ?_⟩
                have inside := Nat.lt_of_lt_of_le (width_bound cols col.1 mem 0) (Nat.le_of_not_lt width)
                simp at same
                rw [getElem?_pos row.1 col.1 inside,← yIsTheUnscale.2 _ _ _ _ he,← same]
                rw [getElem!_pos row.1 col.1 inside]
          ) _ _ inner
      rcases result with ⟨rfl,ok⟩ | ⟨why,rfl⟩
      · exact .inl ⟨_,rfl,fun col hc => ok col hc (List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp hc))⟩
      · exact .inr ⟨why,_,rfl⟩
  · intro v hv
    have hv' : res.run.fst = some (some v) := hv
    rw [hv'] at h
    cases h

end Verity.PearlPlus
