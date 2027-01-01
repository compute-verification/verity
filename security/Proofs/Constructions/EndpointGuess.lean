module

public import Proofs.Constructions.EndpointView
public import Proofs.Core.Game.Retry
public import security.Proofs.Transmission

/-! Checking guessed challenges against an adaptive verifier. Only delivered
bits must agree. An offer still pending at interruption is never a guess. -/

@[expose] public section
set_option autoImplicit false

namespace Verity.Endpoint
variable {L V X Y : Type} [DecidableEq L] [DecidableEq V] (a b : L)

private theorem wrong_send {q : Endpoint L V Y} {v w : V} (diff : v ≠ w)
    (ds : List (Delivery L V)) :
    next? b (.send a v q) (⟨b,a,w⟩ :: ds) = none := by
  have eq : history b (⟨b,a,w⟩ :: ds) = none :: history b ds := by simp [history,traffic]
  rw [next?,eq,replay]
  cases replay b q (history b ds) <;> simp [diff]

/-- Run the verifier with a guessed tape, then check the resulting log
against the original verifier. If the tape has enough space, this keeps
exactly those live runs whose delivered challenges match the guess. -/
theorem check_supply (ne : a ≠ b) (stop : Y) (p : Endpoint L V X) (q : Endpoint L V Y)
    (xs : List V)
    (bound : (sentValues b (connect a b p q).1).length ≤ xs.length) :
    let live := (connect a b p q).1
    let trial := (connect a b p (supply stop q xs)).1
    (if (next? b q (trial.map (between a b))).isSome then some trial else none) =
      if sentValues b live <+: xs then some live else none := by
  have empty (r : Endpoint L V Y) : (next? b r []).isSome = true := by
    simp [next?,history,traffic,replay]
  dsimp only
  induction q generalizing p xs with
  | done =>
    cases p <;> simp [supply,connect,empty,sentValues]
  | recv l k ih =>
    cases p <;> simp only [supply,connect,and_true] at bound ⊢
    all_goals try simp only [List.map_nil,empty,ite_true,sentValues,List.filterMap_nil,List.nil_prefix]
    rename_i l' v p
    split
    · rename_i h
      rw [ite_eq_left h] at bound
      obtain ⟨_,h₁,h₂⟩ := h; subst l l'
      simp only [sentValues,List.filterMap_cons,ite_eq_right ne] at bound
      rw [List.map_cons,show between a b (a,v) = ⟨a,b,v⟩ from by simp [between],next?_recv ne.symm]
      simp only [List.filterMap_cons,ite_eq_right ne]
      simpa only [apply_ite,Option.map_some,Option.map_none,sentValues] using
        congrArg (Option.map ((a,v) :: ·)) (ih v p xs bound)
    · simp [empty]
  | send l v q ih =>
    cases p <;> cases xs <;> simp only [supply,connect,and_true] at bound ⊢
    all_goals try simp only [List.map_nil,empty,ite_true,sentValues,List.filterMap_nil,List.nil_prefix]
    · split at bound
      · simp [sentValues] at bound
      · rename_i h
        simp [h]
    · rename_i l' k w xs
      split
      · rename_i h
        rw [ite_eq_left h] at bound
        obtain ⟨_,h₁,h₂⟩ := h; subst l l'
        simp only [sentValues,List.filterMap_cons,ite_true,List.length_cons,
          Nat.succ_le_succ_iff] at bound
        rw [List.map_cons,show between a b (b,w) = ⟨b,a,w⟩ from by simp [between,ne.symm]]
        by_cases eq : v = w
        · subst w
          rw [next?_send ne.symm]
          simp only [List.filterMap_cons,ite_true,List.cons_prefix_cons,true_and]
          simpa only [apply_ite,Option.map_some,Option.map_none,sentValues] using
            congrArg (Option.map ((b,v) :: ·)) (ih (k v) xs bound)
        · rw [wrong_send a b eq]
          simp [eq]
      · simp [empty]

open scoped ENNReal
variable {I : Type} [Fintype I] [Nonempty I] [DecidableEq I]

/-- Assign an interrupted run to exactly one guess, even if many tapes
extend the delivered prefix. Check the verifier on the whole bit log. -/
def selectLog (q : Endpoint L V Y) (pick : List V → I) (i : I) (log : List (L × V)) :=
  (if (next? b q (log.map (between a b))).isSome then some log else none).bind
    fun ys => if i = pick (sentValues b ys) then some ys else none

noncomputable def guessLog (q : Endpoint L V Y) (pick : List V → I)
    (simulate : I → PMF (List (L × V))) (n : Nat) :=
  Verity.retry ((PMF.uniformOfFintype I).bind fun i =>
    (simulate i).map (selectLog a b q pick i)) [] n

/-- The index is chosen from the delivered bits *after* running the
verifier. Only real executions count towards the probability of a miss. -/
theorem guessLog_close (ne : a ≠ b) {Ω : Type} (real : PMF Ω) (p : Ω → Endpoint L V X)
    (q : Endpoint L V Y) (stop : Y) (tape : I → List V) (pick : List V → I)
    (simulate : I → PMF (List (L × V))) (n : Nat)
    {ε η : ℝ≥0∞} (fixed : ∀ i, StatClose ε
      (real.map fun r => (connect a b (p r) (supply stop q (tape i))).1) (simulate i))
    (width : ∀ r i, (sentValues b (connect a b (p r) q).1).length ≤ (tape i).length)
    (miss : real.toOuterMeasure {r | let bs := sentValues b (connect a b (p r) q).1
                                     ¬ bs <+: tape (pick bs)} ≤ η) :
    StatClose ((1 - (Fintype.card I : ℝ≥0∞)⁻¹)^n + (η + Fintype.card I * ε))
      (real.map fun r => (connect a b (p r) q).1)
      (guessLog a b q pick simulate n) := by
  let keep := fun log => decide (sentValues b log <+: tape (pick (sentValues b log)))
  apply StatClose.retry _ (fun log => pick (sentValues b log)) keep
  · rw [PMF.toOuterMeasure_map_apply]
    simpa only [Set.preimage_ofPred_eq,keep,decide_eq_true_eq] using miss
  intro i
  have eq (r : Ω) :
      selectLog a b q pick i (connect a b (p r) (supply stop q (tape i))).1 =
        if i = pick (sentValues b (connect a b (p r) q).1) ∧ keep (connect a b (p r) q).1
        then some (connect a b (p r) q).1 else none := by
    unfold selectLog
    rw [check_supply a b ne stop (p r) q (tape i) (width r i)]
    by_cases chosen : i = pick (sentValues b (connect a b (p r) q).1)
    · subst i
      split <;> simp_all only [keep,decide_eq_true_eq,true_and,Option.bind_some,Option.bind_none,
        ite_true,ite_false]
    · split <;> simp [chosen]
  have h := (fixed i).map (selectLog a b q pick i)
  simp only [PMF.map_comp,Function.comp_def,eq] at h ⊢
  exact h

end Verity.Endpoint
