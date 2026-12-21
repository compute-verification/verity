import security.Proofs.Examples.Coverage

namespace Verity.Example.Chain
open Salted PoUW

/-- Multiply the initial input by the right operands on the public
    links. Prepending j also includes the final product at index j. -/
def multiply (x : Bool) (operand : Nat → Fin 4 → Bool) : List (Fin 4) → Bool
  | [] => x
  | j::past => multiply x operand past && operand past.length j

def intended (τ : Nat → Bits 19) := multiply (τ 0 0) (fun i j => τ i (right j))

private theorem step {links : List (Fin 4)} {i : Nat} {j k : Fin 4} :
    (j::links).reverse[i]? = some k ↔
      links.reverse[i]? = some k ∨ i = links.length ∧ j = k := by
  rw [List.reverse_cons,List.getElem?_append,List.length_reverse,List.getElem?_singleton]
  by_cases early : i < links.length
  · simp only [early,↓reduceIte,Nat.ne_of_lt early,false_and,or_false]
  by_cases last : i = links.length
  · simp [last]
  · have late : i - links.length ≠ 0 := by omega
    simp [early,last,late]

/-- A changed final value has a last incorrect multiplication on its own
    path. Every later multiplication on the path passes the value through.
    This identifies an actual output discrepancy, even if other gates
    elsewhere are incorrect. -/
theorem influence (τ : Nat → Bits 19) (links : List (Fin 4))
    (joined : ∀ i j, links.reverse[i]? = some j → τ (i+1) 0 = τ i (resultGate j))
    (j : Fin 4) (changed : τ links.length (resultGate j) ≠ intended τ (j::links)) :
    ∃ i k, (j::links).reverse[i]? = some k ∧
      τ i (resultGate k) ≠ (τ i 0 && τ i (right k)) ∧
      ∀ m l, i < m → (j::links).reverse[m]? = some l →
        τ m (right l) = true ∧ τ m (resultGate l) = τ m 0 := by
  by_cases eq : τ links.length (resultGate j) = (τ links.length 0 && τ links.length (right j))
  · have one : τ links.length (right j) = true := by
      apply Decidable.byContradiction
      intro h
      simp [intended,multiply,eq,Bool.eq_false_iff.mpr h] at changed
    have before : τ links.length 0 ≠ intended τ links := by
      simpa [eq,intended,multiply,one] using changed
    cases links with
    | nil => exact False.elim (before rfl)
    | cons a past =>
      have less i k (hit : past.reverse[i]? = some k) :=
        joined i k (step.mpr (.inl hit))
      have same := joined past.length a (step.mpr (.inr ⟨rfl,rfl⟩))
      have earlier : τ past.length (resultGate a) ≠ intended τ (a::past) :=
        fun h => before (same.trans h)
      obtain ⟨i,k,hit,bad,pass⟩ := influence τ past less a earlier
      refine ⟨i,k,step.mpr (.inl hit),bad,fun m l later path => ?_⟩
      rcases step.mp path with h | ⟨rfl,rfl⟩
      · exact pass m l later h
      · exact ⟨one,by simpa only [one,Bool.and_true] using eq⟩
  · refine ⟨links.length,j,step.mpr (.inr ⟨rfl,rfl⟩),eq,fun m l later path => ?_⟩
    have lt := (List.getElem?_eq_some_iff.mp path).choose
    simp only [List.length_reverse,List.length_cons] at lt
    omega

/-- The public wiring fixes these dependencies before any values or
    samples arrive. A zero right operand can mask a discrepancy on a
    particular run without changing this list. -/
def dependencies (links : List (Fin 4)) (j : Fin 4) : List (Block links) :=
  List.ofFn fun i => (i, (j::links).reverse[i.val]'(by simp))

theorem depends (links : List (Fin 4)) (j : Fin 4) (i : Fin (links.length+1)) (k : Fin 4) :
    (i,k) ∈ dependencies links j ↔ (j::links).reverse[i.val]? = some k := by
  rw [dependencies,List.mem_ofFn,List.getElem?_eq_getElem (by simp)]
  simp only [Prod.mk.injEq,exists_eq_left,Option.some.injEq]

variable {Run : Type} {r k : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)
    (links : List (Fin 4)) (reg : Run → Option (Bits k))
    (t : Run → Nat → Transcript commit child) (τ : Run → Nat → Bits 19)
    (w : Run) (ok : evidence commit child (reg w) (t w) links = true)
    (support : explained commit child links reg t τ w)

include ok support

/-- Every changed output requires a missed block on its own path.
    The last discrepant result is carried through all later products. -/
theorem downstream (j : Fin 4)
    (change : τ w links.length (resultGate j) ≠ intended (τ w) (j::links)) :
    ∃ b ∈ dependencies links j, errors τ links w b ∧
      b.2 ≠ picked commit child (t w b.1.val) ∧
      τ w b.1.val (resultGate b.2) ≠ (τ w b.1.val 0 && τ w b.1.val (right b.2)) ∧
      ∀ a ∈ dependencies links j, b.1 < a.1 →
        τ w a.1.val (right a.2) = true ∧ τ w a.1.val (resultGate a.2) = τ w a.1.val 0 := by
  obtain ⟨possible,joined⟩ := sampled commit child links reg t τ w ok support
  obtain ⟨i,m,hit,bad,rest⟩ := influence (τ w) links joined j change
  have lt := (List.getElem?_eq_some_iff.mp hit).choose
  simp only [List.length_reverse,List.length_cons] at lt
  have localError : M (τ w i) m := fun h => bad h.2.2
  exact ⟨(⟨i,lt⟩,m),(depends ..).mpr hit,localError,fun e =>
    possible i (by omega) (e ▸ localError),bad,fun a ha later => rest _ _ later ((depends ..).mp ha)⟩

/-- A single exclusion covering the local errors protects every
    retained output simultaneously. No arithmetic work is counted here. -/
theorem retained (D : Block links → Bool) (cover : covers D (errors τ links w)) :
    ∀ j ∈ credited (List.finRange 4) (dependencies links) D,
      τ w links.length (resultGate j) = intended (τ w) (j::links) := by
  intro j hj
  have clear := (List.mem_filter.mp hj).2
  apply Decidable.byContradiction
  intro change
  obtain ⟨b,h,err,_⟩ := downstream commit child links reg t τ w ok support j change
  exact cover b (by simpa using List.all_eq_true.mp clear b h) err

omit ok support in
/-- A match for the last period's declared output becomes a match for
    the full product only on paths justified throughout the family.
    Each run may have different local errors under the common exclusion. -/
theorem match_chain {G : Type} {E : Run → Prop} {actual : Run → G → Bool} {S : G → Prop}
    (D : Block links → Bool)
    (pass : ∀ u, E u → evidence commit child (reg u) (t u) links = true)
    (supports : ∀ u, E u → explained commit child links reg t τ u)
    (cover : ∀ u, E u → covers D (errors τ links u))
    (seen : Matches E actual (fun u j => τ u links.length (resultGate j)) S
      (· ∈ credited (List.finRange 4) (dependencies links) D)) :
    Matches E actual (fun u j => intended (τ u) (j::links)) S
      (· ∈ credited (List.finRange 4) (dependencies links) D) :=
  seen.project id (fun _ h => h) fun j hj u hu =>
    retained commit child links reg t τ u (pass u hu) (supports u hu) D (cover u hu) j hj

/-- If a sampled final result differs, the fault must precede this
    period and the final right operand must be one. -/
theorem inherited :
    let i := links.length
    let j := picked commit child (t w i)
    τ w i (resultGate j) ≠ intended (τ w) (j::links) →
      τ w i (right j) = true ∧
      ∃ m k, links.reverse[m]? = some k ∧
        M (τ w m) k ∧ k ≠ picked commit child (t w m) := by
  intro i j change
  obtain ⟨⟨m,k⟩,hit,bad,miss,_,later⟩ :=
    downstream commit child links reg t τ w ok support j change
  have prior : links.reverse[m.val]? = some k := by
    rcases step.mp ((depends ..).mp hit) with h | ⟨eq,rfl⟩
    · exact h
    · exact False.elim (miss (by change j = picked commit child (t w m.val); rw [eq]))
  have older := (List.getElem?_eq_some_iff.mp prior).choose
  rw [List.length_reverse] at older
  have last := later (Fin.last i,j) ((depends ..).mpr (step.mpr (.inr ⟨rfl,rfl⟩))) older
  exact ⟨last.1,m.val,k,prior,bad,miss⟩

omit ok support in
/-- One joint event for all four outputs in every period. Links are
    newest first, so each earlier history is a suffix. Only the evidence
    up to that output must pass. Unsupported paths are priced separately. -/
theorem any_output (reg : Option (Bits k))
    (t : List (Fin 4) → Nat → Transcript commit child)
    (early : List (Fin 4) → Bits 19)
    (issued : ∀ xs ∈ Audits.sequences (links.length+1), ∀ i j,
      xs[i]? = some j → picked commit child (t xs i) = j) :
    let τ := before early
    hits (Audits.sequences (links.length+1)) (fun xs =>
      ∃ past, past <:+ links ∧
        evidence commit child reg (t xs) past = true ∧
        explained commit child past (fun _ => reg) t τ xs ∧
        ∃ j, τ xs past.length (resultGate j) ≠ intended (τ xs) (j::past)) * 4 ≤
      3 * 4^(links.length+1) := by
  intro τ
  refine sample_bound commit child links t early 1 _ issued ?_
  rintro xs mem ⟨past,sub,pass,good,j,changed⟩
  obtain ⟨possible,joined⟩ := sampled commit child past (fun _ => reg) t τ xs pass good
  obtain ⟨i,k,hit,bad,_⟩ := influence (τ xs) past joined j changed
  have hi := (List.getElem?_eq_some_iff.mp hit).choose
  rw [List.length_reverse,List.length_cons] at hi
  refine ⟨past,sub,Audits.affected_of (M ∘ early) [] _ i ?_ k ?_,possible⟩
  · rw [List.length_take,Audits.length mem,Nat.min_eq_left (Nat.succ_le_succ sub.length_le)]
    exact hi
  · rw [List.nil_append,List.take_take,Nat.min_eq_left (Nat.le_of_lt hi)]
    exact fun correct => bad correct.2.2

end Verity.Example.Chain
