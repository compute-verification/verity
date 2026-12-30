module

public import verity.circuits.Evaluation
public import security.Definitions.Computation
public import verity.circuits.Query

@[expose] public section
namespace Verity.Computation
variable {Op : Nat → Type} (C : Computation Op) (eval : ∀ {k}, Op k → Bits k → Bool)

theorem trace_input (g : C.circuit.InputGate) : C.trace eval g = C.input g := by
  unfold trace
  rw [CircuitDescription.evaluate_input _ _ _ _ g.property, dite_eq_left g.property]

/-- A gate assignment is the actual trace exactly when it agrees on
    inputs and satisfies every gate equation. -/
theorem trace_eq (τ : C.circuit.Trace) :
    C.trace eval = τ ↔
      (∀ g : C.circuit.InputGate, τ g = C.input g) ∧
      (∀ g, C.circuit.correctAt eval τ g) := by
  constructor
  · rintro rfl
    exact ⟨C.trace_input eval,C.circuit.evaluate_correct eval _⟩
  · rintro ⟨inputs,correct⟩
    apply C.circuit.evaluate_eq eval _ τ correct
    intro g hg
    rw [dite_eq_left hg]
    exact (inputs ⟨g,hg⟩).symm

end Verity.Computation

namespace Verity.Program
variable {Op : Nat → Type} {n a : Nat}
@[simp] theorem snoc_old {motive : Fin (n+1) → Type} {last old} (i : Fin n) :
    snoc (motive := motive) last old i.castSucc = old i := by
  simp [snoc]

@[simp] theorem snoc_last {motive : Fin (n+1) → Type} {last old} :
    snoc (motive := motive) last old (Fin.last n) = last := by
  simp [snoc]

namespace History
theorem sends (h : History Op n) : h.outputs.map h.value = h.sent := by
  induction h with
  | start => rfl
  | test h i ih => exact ih
  | emit h i ih => simp [outputs,value,sent,ih]
  | input h _ _ ih | apply h _ _ _ ih =>
    rw [outputs,List.map_map,value,sent]
    simpa only [Function.comp_def,snoc_old] using ih

variable (eval : ∀ {k}, Op k → Bits k → Bool)

private theorem earlier {h : History Op n} {next : History Op (n+1)}
    (v : Valid eval h) (gates : ∀ i, next.gate i.castSucc = h.gate i)
    (same : ∀ i, next.value i.castSucc = h.value i) (i : Fin n) :
    next.circuit.correctAt eval next.value i.castSucc := by
  have old := v i
  unfold CircuitDescription.correctAt at old ⊢
  simp only [circuit,gates,same] at old ⊢
  cases g : h.gate i with
  | input => trivial
  | apply op args =>
    rw [g] at old
    refine (show h.value i = _ from old).trans ?_
    apply congrArg (eval op)
    funext j
    exact (same ((args j).castLE (Nat.le_of_lt i.isLt))).symm

theorem take (h : History Op n) (ok : Valid eval h) (s : Source) (b : Bool) :
    Valid eval (h.input s b) := by
  intro i
  cases i using Fin.lastCases with
  | last => simp [CircuitDescription.correctAt,circuit,gate]
  | cast i => exact earlier eval ok (by simp [gate]) (by simp [value]) i

theorem calculate (h : History Op n) (ok : Valid eval h) (op : Op a) (args : Fin a → Fin n) :
    Valid eval (h.apply op args (eval op (h.value ∘ args))) := by
  intro i
  cases i using Fin.lastCases with
  | last =>
    simp only [CircuitDescription.correctAt,circuit,gate,snoc_last,value]
    apply congrArg (eval op)
    funext j
    change h.value (args j) = snoc (motive := fun _ => Bool) (eval op (h.value ∘ args)) h.value (args j).castSucc
    rw [snoc_old]
  | cast i => exact earlier eval ok (by simp [gate]) (by simp [value]) i

theorem test_valid (h : History Op n) (ok : Valid eval h) (i : Fin n) :
    Valid eval (h.test i) := by
  intro g
  simpa only [CircuitDescription.correctAt,circuit,gate,value,outputs] using ok g

theorem transmit (h : History Op n) (ok : Valid eval h) (i : Fin n) :
    Valid eval (h.emit i) := by
  intro g
  have v := ok g
  simp only [CircuitDescription.correctAt,circuit,gate,value] at v ⊢
  cases e : h.gate g <;> rw [e] at v <;> exact v

theorem evaluates (h : History Op n) (ok : Valid eval h) :
    h.assigned.trace eval = h.value :=
  (h.assigned.trace_eq eval h.value).2 ⟨fun _ => rfl,ok⟩

/-- Ordered output bits of the unrolling reproduce the actual sends. -/
theorem execution (h : History Op n) (ok : Valid eval h) :
    List.ofFn (h.assigned.trace eval ∘ h.circuit.output) = h.sent := by
  rw [evaluates eval h ok]
  change List.ofFn (h.value ∘ h.outputs.get) = h.sent
  rw [← List.map_ofFn]
  rw [show List.ofFn h.outputs.get = h.outputs from List.ofFn_getElem, sends]

end History
end Verity.Program
