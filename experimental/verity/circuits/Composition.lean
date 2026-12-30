module

public import verity.circuits.Growth

@[expose] public section

namespace Verity.CircuitDescription

variable {Op : Nat → Type} (d e : CircuitDescription Op)
  {m : Nat} (pins : Fin m → d.Gate) (fits : m ≤ e.size)
  (inputs : ∀ i : Fin m, e.gate (i.castLE fits) = .input)

/-- Wire the first m inputs of e to gates of d. Only e's outputs are
    requested. For example, e can commit to inputs and outputs of d,
    taking its randomness on the remaining input gates. -/
def compose : CircuitDescription Op :=
  { d.append e pins fits inputs with
    outputCount := e.outputCount
    output := d.later e pins ∘ e.output }

variable {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V)

/-- A public output vector and a private input assignment. -/
def Satisfiable (out : Fin d.outputCount → V) : Prop :=
  ∃ x, d.evaluate eval x ∘ d.output = out

/-- Even when several pins read one gate, they refer to one evaluation.
    No property of the operations (such as commitment binding) is assumed. -/
theorem compose_iff (out : Fin e.outputCount → V) :
    (d.compose e pins fits inputs).Satisfiable eval out ↔
      ∃ x y, (∀ i : Fin m, y (i.castLE fits) = d.evaluate eval x (pins i)) ∧
        e.evaluate eval y ∘ e.output = out := by
  let c := d.compose e pins fits inputs
  let left := d.earlier e m
  let right := d.later e pins
  have same (t : c.Gate → V) (g : c.Gate) : c.correctAt eval t g ↔
      (d.append e pins fits inputs).correctAt eval t g := by
    unfold correctAt
    rw [show c.gate g = (d.append e pins fits inputs).gate g from rfl]
    cases (d.append e pins fits inputs).gate g <;> rfl
  constructor
  · rintro ⟨x,hout⟩
    let t := c.evaluate eval x
    have valid (g) := (same t g).mp (c.evaluate_correct eval x g)
    have a : d.evaluate eval (t ∘ left) = t ∘ left :=
      d.evaluate_eq eval _ _ (fun g =>
        (d.correct_earlier e pins fits inputs eval t g).mp (valid (left g))) (fun _ _ => rfl)
    have b : e.evaluate eval (t ∘ right) = t ∘ right := by
      apply e.evaluate_eq eval _ _ _ (fun _ _ => rfl)
      intro g
      by_cases h : g.val < m
      · simp [correctAt, show e.gate g = .input from inputs ⟨_,h⟩]
      · exact (d.correct_later e pins fits inputs eval t g (Nat.le_of_not_lt h)).mp (valid (right g))
    refine ⟨t ∘ left, t ∘ right, ?_, by rw [b]; exact hout⟩
    intro i
    rw [a]
    exact (d.trace_iff e pins fits (t ∘ left) (t ∘ right)).mp ⟨t,rfl,rfl⟩ i
  · rintro ⟨x,y,agree,hout⟩
    have connected (i : Fin m) : e.evaluate eval y (i.castLE fits) = d.evaluate eval x (pins i) :=
      (e.evaluate_input eval y _ (by simp [computed,inputs i])).trans (agree i)
    obtain ⟨t,a,b⟩ := (d.trace_iff e pins fits (d.evaluate eval x) (e.evaluate eval y)).mpr connected
    have fixed : c.evaluate eval t = t := by
      apply c.evaluate_eq eval _ _ _ (fun _ _ => rfl)
      intro g
      apply (same t g).mpr
      by_cases h : g.val < d.size
      · refine (d.correct_earlier e pins fits inputs eval t ⟨_,h⟩).mpr ?_
        exact (congrArg (fun v => d.correctAt eval v ⟨_,h⟩) a.symm).mp (d.evaluate_correct eval x _)
      · let j : e.Gate := ⟨m + (g.val - d.size),by have lim : g.val < d.size + (e.size - m) := g.isLt; omega⟩
        have fresh : m ≤ j.val := Nat.le_add_right _ _
        have eq : g = right j := by
          ext
          simp [right,later,Nat.not_lt.mpr fresh,j]
          omega
        rw [eq]
        refine (d.correct_later e pins fits inputs eval t j fresh).mpr ?_
        exact (congrArg (fun v => e.correctAt eval v j) b.symm).mp (e.evaluate_correct eval y j)
    refine ⟨t,?_⟩
    change (c.evaluate eval t ∘ right) ∘ e.output = _
    rw [fixed]
    exact (congrArg (fun z => z ∘ e.output) b).trans hout

end Verity.CircuitDescription
