import security.Properties.Period
import verity.protocols.Verity

/-! The component error events can refer to their own verdicts in the
    combined run. No assumptions about independent challenges or aborts. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Party Inputs Protocol Round)
variable {I : Inputs} {n : Nat} {Op : Nat → Type}

private theorem read_true {ids : List Nat} {read : Nat → Option Rounds.Message}
    {xs : List Rounds.Message} (ok : ids.mapM read = some xs)
    (all : Protocol.andBits xs = some [true]) :
    ∀ i ∈ ids, read i = some [true] := by
  unfold Protocol.andBits at all
  split at all <;> try contradiction
  have every := List.all_eq_true.mp (List.cons.inj (Option.some.inj all)).1
  rename_i well
  clear all well
  induction ids generalizing xs with
  | nil => simp
  | cons j js ih =>
    rw [List.mapM_cons] at ok
    cases first : read j <;> cases rest : js.mapM read <;>
      simp [first,rest] at ok
    subst xs
    simp only [List.forall_mem_cons] at every ⊢
    exact ⟨first.trans (congrArg some (eq_of_beq every.1)),ih rest every.2⟩

private theorem size_after (f : Nat → Round I → List Rounds.Message →
    Except String (Option Rounds.Message)) (g : Protocol I) (h m : Rounds.History)
    (eq : g.foldlM (Protocol.step f) h = .ok m) : m.size = h.size + g.length := by
  induction g generalizing h with
  | nil => change (Except.ok h : Except String _) = Except.ok m at eq; cases eq; simp
  | cons r g ih =>
    rw [List.foldlM_cons] at eq
    cases out : r.dispatch (f h.size r) (fun i => h[i]?.join) with
    | error e => simp only [Protocol.step,out,Bind.bind,Except.bind] at eq; contradiction
    | ok x =>
      have step : Protocol.step f h r = .ok (h.push x) := by unfold Protocol.step; rw [out]; rfl
      rw [step] at eq
      rw [ih _ eq,Array.size_push,List.length_cons]
      omega

private def finalRound (v : Party) (ids : List Nat) : Round I :=
  ⟨v,ids,.none,fun _ => Protocol.andBits,true⟩

private theorem shape {g a : Protocol I} {v : Party} (ok : g.conjunction v = .ok a) :
    a = g.unmark ++ [finalRound v g.outputs] := by
  dsimp only [Protocol.conjunction] at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  simpa [finalRound] using (Option.some.inj (congrArg Except.toOption ok)).symm

private theorem unique_output (g : Protocol I) (v : Party) :
    (g.unmark ++ [finalRound v g.outputs]).outputs = [g.unmark.length] := by
  have none : g.unmark.outputs = [] := by
    simp [Protocol.outputs,Protocol.unmark,List.zipIdx_map,List.filterMap_map,
      List.filterMap_eq_nil_iff]
  unfold Protocol.outputs at *
  rw [List.zipIdx_append,List.filterMap_append,none]
  simp [List.zipIdx,finalRound]

private theorem last_true {p v : Party} (diff : p ≠ v) (ids : List Nat)
    (t : RunInputs I n) (h m : Rounds.History)
    (ran : Protocol.step (Program.answer p t.input t.reply) h (finalRound v ids) = .ok m)
    (yes : bit (m[h.size]?.join) = some true) :
    ∀ i ∈ ids, m[i]? = some (some [true]) := by
  let read := fun i : Nat => h[i]?.join
  have decline : (v == p) = false := beq_eq_false_iff_ne.mpr (Ne.symm diff)
  change (do
    let x ← (finalRound v ids).dispatch
      (Program.answer p t.input t.reply h.size (finalRound v ids)) read
    pure (h.push x) : Except String _) = .ok m at ran
  unfold Round.dispatch at ran
  simp only [finalRound,Program.answer,decline,Bool.false_eq_true,ite_false] at ran
  cases found : ids.mapM read with
  | none =>
    rw [found] at ran
    change (Except.ok (h.push none) : Except String _) = .ok m at ran
    cases ran
    simp [bit] at yes
  | some xs =>
    rw [found] at ran
    change (Except.ok (h.push (Protocol.andBits xs)) : Except String _) = .ok m at ran
    cases ran
    rw [Array.getElem?_push_size] at yes
    have good : Protocol.andBits xs = some [true] := by
      change bit (Protocol.andBits xs) = _ at yes
      unfold bit at yes
      split at yes <;> simp_all only [Option.some.injEq,reduceCtorEq]
    intro i hi
    have a := read_true found good i hi
    unfold read at a
    by_cases lt : i < h.size
    · rw [Array.getElem?_push_lt lt]
      simpa [Array.getElem?_eq_getElem lt] using a
    · simp [Array.getElem?_eq_none (Nat.le_of_not_gt lt)] at a

/-- A positive decision in the actual composition entails one true bit
    at every selected child output in this very transcript. -/
theorem all_true {g a : Protocol I} {p v : Party}
    (ok : g.conjunction v = .ok a) (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs I n)
    (yes : (observe eval a p v 0 P t).verdict = some true) :
    ∃ m, Program.play a p t.input t.reply = .ok m ∧
      ∀ i ∈ g.outputs, m[i]? = some (some [true]) := by
  rw [shape ok] at yes ⊢
  unfold observe at yes
  split at yes <;> try contradiction
  rename_i j selected
  split at yes <;> try contradiction
  rename_i m ran
  refine ⟨m,ran,?_⟩
  have diff : p ≠ v := by
    intro eq
    simp [decision,eq,guard] at selected
    contradiction
  have index : j = g.unmark.length := by
    unfold decision at selected
    rw [unique_output] at selected
    simp [diff,guard,finalRound] at selected
    exact selected.symm
  subst j
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  rw [List.foldlM_append] at ran
  cases before : g.unmark.foldlM (Protocol.step (Program.answer p t.input t.reply)) #[] with
  | error e => rw [before] at ran; contradiction
  | ok h =>
    rw [before] at ran
    have size : h.size = g.unmark.length := by simpa using size_after _ _ _ _ before
    apply last_true diff g.outputs t h m
    · change [finalRound v g.outputs].foldlM (Protocol.step (Program.answer p t.input t.reply)) h = .ok m at ran
      simpa using ran
    rw [size]
    exact yes

end Verity.Properties
