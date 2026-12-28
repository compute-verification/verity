import security.Definitions.Goals
import security.Definitions.InputComplexity
import security.Proofs.Finite

set_option autoImplicit false
namespace Verity.InputComplexity
open Program
variable {F : Description} {c : Nat} {pending : List Word} {r r' : Result}

private theorem unique {xs ys : List Word} (same : xs.flatMap frame = ys.flatMap frame) :
    xs = ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons y _ => cases eq : y.length <;> simp [frame,eq,number] at same
  | cons x xs ih =>
    cases ys with
    | nil => cases eq : x.length <;> simp [frame,eq,number] at same
    | cons y ys =>
      simp only [List.flatMap_cons,frame,List.append_assoc] at same
      obtain ⟨len,tail⟩ := Description.number_unique same
      obtain ⟨rfl,eq⟩ := List.append_inj tail len
      rw [ih eq]

/-- Neither the recipients nor the number of copies can supply advice. -/
theorem Executes.deterministic (a : Executes F c pending r)
    (b : Executes F c pending r') : r = r' := by
  induction a generalizing r' with
  | done => cases b; rfl
  | step ran _ sent _ ih =>
    cases b with
    | step ran' _ sent' next =>
      obtain rfl := Option.some.inj (ran.symm.trans ran')
      obtain ⟨rfl,rfl⟩ := List.cons.inj (unique (sent.symm.trans sent'))
      rw [ih next]

private def bits (xs : List Word) := (xs.map List.length).sum

private theorem deliver_bits (xs ys : List Word) :
    bits (deliver xs ys) = bits xs + bits ys := by
  induction xs generalizing ys with
  | nil => simp [deliver,bits]
  | cons x xs ih =>
    cases ys with
    | nil => simp [deliver,bits]
    | cons y ys =>
      have eq := ih ys
      simp only [deliver,bits,List.map_cons,List.sum_cons,List.length_append] at eq ⊢
      omega

private theorem payload (xs : List Word) : bits xs ≤ (xs.flatMap frame).length := by
  induction xs with
  | nil => simp [bits]
  | cons x xs ih =>
    simp only [bits,List.map_cons,List.sum_cons,List.flatMap_cons,frame,List.length_append] at ih ⊢
    omega

/-- Every internal bit is paid at its sender. A delivered bit counts once
    per receiving copy. A result bit cannot also pay for an internal bit. -/
theorem Executes.conservation (ok : Executes F c pending r) :
    r.compute + r.inputs + r.output.length ≤ r.work + (pending.map List.length).sum := by
  induction ok with
  | done => simp
  | @step x xs h out msgs rest _ _ sent _ ih =>
    have paid := payload (out :: msgs)
    rw [← sent] at paid
    have eq := deliver_bits xs msgs
    simp only [bits,List.map_cons,List.sum_cons,List.length_append,Result.prepend,History.work] at eq paid ih ⊢
    omega

theorem Run.input_bound {z x : Word} {T N : Nat} (ok : Run F c z x r)
    (fits : r.work + (frame z ++ x).length ≤ T) (forced : N ≤ r.compute) :
    r.inputs + r.output.length ≤ T - N := by
  have h := Executes.conservation ok
  simp only [List.map_cons,List.sum_cons,List.map_nil,List.sum_nil,Nat.add_zero] at h
  omega

variable {W A : Type} {runs : List W} {x out : W → Word} {R Q : W → Word → Prop}
  {one : W → Prop} {actual : W → A} {target : A → Prop}
  {T N δ ε η t : Nat}

/-- Pass the period's Sound bound as account. The representation and
    the forced task are independent of Q. All counts use the same draws. -/
theorem transfer
    (account : Security.Sound one actual (fun a => ¬target a) (fun ev => hits runs ev ≤ δ))
    (model : Realizes F c x (fun w => one w ∧ target (actual w)) out T)
    (correct : ∀ w, one w → target (actual w) → R w (out w))
    (forced : ¬Solves F c runs x R (ε+1) (fun r => r.compute < N))
    (many : δ + ε + t ≤ hits runs (fun w => one w ∧ Q w (out w))) :
    IC_le F c runs x Q t (T-N) := by
  obtain ⟨z,replay⟩ := model
  let cheap := fun w => ∃ r, Run F c z (x w) r ∧ r.compute < N ∧ R w r.output
  let win := fun w => ∃ r, Run F c z (x w) r ∧ r.inputs ≤ T-N ∧ Q w r.output
  have few : hits runs cheap ≤ ε := Nat.le_of_not_lt fun h => forced ⟨z,h⟩
  have cover : hits runs (fun w => one w ∧ Q w (out w)) ≤
      hits runs (fun w => one w ∧ ¬target (actual w)) + hits runs (fun w => cheap w ∨ win w) := by
    apply hits.split
    rintro w ⟨yes,solved⟩
    by_cases ok : target (actual w)
    · obtain ⟨r,ran,eq,fits⟩ := replay w ⟨yes,ok⟩
      apply Or.inr
      by_cases low : r.compute < N
      · exact .inl ⟨r,ran,low,eq.symm ▸ correct w yes ok⟩
      · have bound := ran.input_bound fits (Nat.le_of_not_lt low)
        exact .inr ⟨r,ran,by omega,eq.symm ▸ solved⟩
    · exact .inl ⟨yes,ok⟩
  have split := hits.split runs (a := fun w => cheap w ∨ win w) (b := cheap) (c := win) (fun _ => id)
  change hits runs (fun w => one w ∧ ¬target (actual w)) ≤ δ at account
  refine ⟨z, show t ≤ hits runs win from ?_⟩
  omega

theorem excludes
    (account : Security.Sound one actual (fun a => ¬target a) (fun ev => hits runs ev ≤ δ))
    (model : Realizes F c x (fun w => one w ∧ target (actual w)) out T)
    (correct : ∀ w, one w → target (actual w) → R w (out w))
    (forced : ¬Solves F c runs x R (ε+1) (fun r => r.compute < N))
    (hard : ¬IC_le F c runs x Q (η+1) (T-N)) :
    hits runs (fun w => one w ∧ Q w (out w)) ≤ δ + ε + η := by
  exact Nat.le_of_not_lt fun many =>
    hard (transfer account model correct forced (by omega))

end Verity.InputComplexity
