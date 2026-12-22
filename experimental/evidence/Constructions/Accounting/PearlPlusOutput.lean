import Proofs.Properties.Pouw.PearlPlus.Verdict

/-! The pass loader checks a condition that the standalone tile checker
does not. Follow the same record index through the check and the decode. -/
set_option autoImplicit false
namespace Verity.PearlPlus
open Lean PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-- Eligibility of at least one cell, before sampling and pricing. -/
def hasCreditedCell (r : UnitRecord) : Prop :=
  let (cr,cc) := r.credited (List.range r.matmul.m) (List.range r.matmul.n)
  cr.isEmpty = false ∧ cc.isEmpty = false

/-- Match the loader's loop over pairs to its later map over calls.
A truncated zip would be insufficient without the length bound. -/
private theorem y_loop {us : List Json} {rs : List UnitRecord} {ys : List (Option ByteArray)}
    (f : Json × UnitRecord → PUnit.{1} → Except Refusal (ForInStep PUnit))
    (g : Json → Except Refusal (Option ByteArray))
    (guard : ∀ u r t, f (u,r) PUnit.unit = .ok t →
      t = .yield PUnit.unit ∧ (hasCreditedCell r → ∀ y, g u = .ok y → ∃ root, y = some root))
    (len : rs.length ≤ us.length) (ok : forIn (us.zip rs) PUnit.unit f = .ok PUnit.unit)
    (roots : us.mapM g = .ok ys) :
    ∀ i, i < rs.length → hasCreditedCell rs[i]! → ∃ root, ys[i]! = some root := by
  induction us generalizing rs ys with
  | nil => simp at len; simp [len]
  | cons u us ih =>
    cases rs with
    | nil => simp
    | cons r rs =>
      rw [List.zip_cons_cons, List.forIn_cons] at ok
      obtain ⟨s,hs,ok⟩ := bind_ok ok
      obtain ⟨rfl,head⟩ := guard u r s hs
      rw [List.mapM_cons] at roots
      obtain ⟨y,hy,h⟩ := bind_ok roots
      obtain ⟨tail,ht,final⟩ := bind_ok h
      cases final
      rintro (_|i) hi credit
      · exact head credit y hy
      · exact ih (by simpa using len) ok ht i (by simpa using hi) credit

/-- A credited call in a loaded pass has a served output commitment. -/
theorem loaded_output {coins : EpochCoins} {man : Json} {p : Pass} (h : load coins man = .ok p) :
    ∀ i, i < p.records.length → hasCreditedCell p.records[i]! → ∃ root, p.yRoots[i]! = some root := by
  -- Follow load_facts in the reference verdict proof, retaining the
  -- two facts it discards about the output roots.
  unfold load at h
  obtain ⟨_,_,h⟩ := bind_ok h
  unfold throwRefusal at h
  split at h
  · cases h
  iterate 2 obtain ⟨_,_,h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  try extract_lets -underBinder at h
  split at h
  case h_2 => cases h
  iterate 3 obtain ⟨_,_,h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  try extract_lets -underBinder at h
  split at h
  case h_2 => cases h
  iterate 2 obtain ⟨_,_,h⟩ := bind_ok h
  split at h
  case h_2 => cases h
  try dsimp (config := { zeta := false }) only at h
  -- Both coin formats reach the same continuation.
  extract_lets -underBinder cj lv jo at h
  generalize hl : lv = live at h
  obtain ⟨opening,h⟩ : ∃ o, jo o = .ok p := by
    split at h <;> split at h <;> first | cases h | obtain ⟨_,_,h⟩ := bind_ok h; exact ⟨_,h⟩
  dsimp (config := { zeta := false }) only [jo] at h
  simp (config := { zeta := false }) only [hl] at h
  generalize hc : cj = claimedJson at h
  split at h
  case h_2 => cases h
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder jc at h
  obtain ⟨claimed,h⟩ : ∃ c, jc c = .ok p := by
    split at h <;> split at h <;> first | cases h | obtain ⟨_,_,h⟩ := bind_ok h; exact ⟨_,h⟩
  dsimp (config := { zeta := false }) only [jc] at h
  extract_lets -underBinder same jsame at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [jsame] at h
  extract_lets -underBinder jw at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [jw] at h
  extract_lets -underBinder ws jws at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [jws] at h
  extract_lets -underBinder jwr at h
  obtain ⟨weightsRoot,h⟩ : ∃ r, jwr r = .ok p := by
    split at h <;> first | cases h | obtain ⟨_,_,h⟩ := bind_ok h; exact ⟨_,h⟩
  dsimp (config := { zeta := false }) only [jwr] at h
  extract_lets -underBinder jsalt at h
  obtain ⟨salt,h⟩ : ∃ s, jsalt s = .ok p := by
    split at h <;> first | cases h | (split at h <;> first | cases h | obtain ⟨_,_,h⟩ := bind_ok h; exact ⟨_,h⟩)
  dsimp (config := { zeta := false }) only [jsalt] at h
  split at h
  · cases h
  -- Keep the length of records, the successful loop and the parsed roots.
  obtain ⟨records,hrecords,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  split at h
  · cases h
  iterate 2 obtain ⟨_,_,h⟩ := bind_ok h
  split at h
  · cases h
  obtain ⟨u0,hy,h⟩ := bind_ok h
  iterate 5 obtain ⟨_,_,h⟩ := bind_ok h
  split at h
  case h_2 => cases h
  obtain ⟨_,hyRoots,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  extract_lets -underBinder pp at h
  split at h
  · cases h
  have hp : pp = p := Except.ok.inj h
  subst hp
  cases u0
  refine y_loop _ _ ?_ ?_ hy hyRoots
  · intro u r t h
    dsimp only at h
    split at h
    · cases h
    next good =>
      cases h
      refine ⟨rfl,?_⟩
      intro credit y got
      cases e : get? u "y" with
      | none =>
        dsimp only [UnitRecord.credited] at good
        exact False.elim (good (by rw [e, credit.1, credit.2]; rfl))
      | some v =>
        simp only [e] at got
        obtain ⟨_,_,got⟩ := bind_ok got
        obtain ⟨_,_,got⟩ := bind_ok got
        cases got
        exact ⟨_,rfl⟩
  · rw [mapM_ok_length hrecords, List.length_zip]
    exact Nat.min_le_left _ _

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
