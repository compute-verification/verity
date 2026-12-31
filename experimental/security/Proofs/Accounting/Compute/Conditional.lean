module

public import verity.circuits.Evaluation
public import security.Proofs.Accounting.Compute.Replay

@[expose] public section

namespace Verity
open CircuitDescription
variable {Op : Nat → Type} {Run Index Output Pos : Type}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- No computation means each output is a fixed projection, even though
    a different bit might have sufficed on each individual run. -/
theorem wires {E : Run → Prop} {z : Run → Index → Bool} {y : Run → Output → Bool}
    (small : z ⟶[eval, E, 0] y) :
    ∃ pick : Output → Index, ∀ w, E w → z w ∘ pick = y w := by
  obtain ⟨q,h,f,o,ok⟩ := small
  have input (g : q.Gate) : q.computed g = false := by
    cases e : q.computed g with
    | false => rfl
    | true =>
      have mem : g ∈ q.computedGates := List.mem_filter.mpr ⟨List.mem_finRange g,e⟩
      exact False.elim (Nat.not_lt_of_ge h (List.length_pos_of_mem mem))
  refine ⟨f ∘ o, fun w hw => ?_⟩
  rw [← ok w hw]
  funext j
  exact (evaluate_input q eval (z w ∘ f) (o j) (input (o j))).symm

namespace Replay

/-- Expose the original input bits and the credited positions only.
    Bits of the actual trace at computed gates are replaced by zero. -/
def available (C : CircuitDescription Op) (x : Run → C.Trace) (v : Run → Pos → Bool)
    (credit : List Pos) (w : Run) : C.Gate ⊕ {p // p ∈ credit} → Bool :=
  Sum.elim (inputs C (x w)) (fun p => v w p.val)

/-- Replaying with credited wires reconstructs the entire trace. -/
theorem recover_trace {u : Nat} (C : CircuitDescription Op) (E : Run → Prop) (x : Run → C.Trace)
    (v : Run → Pos → Bool) (credit : List Pos) (r : List (C.Gate × Pos))
    (used : r.map Prod.snd = credit)
    (cost : (C.computedGates.filter fun g => (r.lookup g).isNone).length ≤ u)
    (ok : ∀ w, E w → run C eval r (inputs C (x w)) (v w) = x w) :
    (available C x v credit) ⟶[eval, E, u] x := by
  let feed (g : C.Gate) : C.Gate ⊕ {p // p ∈ credit} :=
    match h : r.lookup g with
    | none => .inl g
    | some p => .inr ⟨p, by
      obtain ⟨l,t,eq,_⟩ := List.lookup_eq_some_iff.mp h
      rw [← used,eq]; simp⟩
  refine ⟨substitute C r,by rw [substitute_count]; exact cost,feed,id,fun w hw => ?_⟩
  have e : available C x v credit w ∘ feed = supplied C r (inputs C (x w)) (v w) := by
    funext g
    unfold Function.comp feed supplied
    split <;> simp_all only [available, Sum.elim_inl, Sum.elim_inr]
  exact (congrArg (evaluate (substitute C r) eval) e).trans (ok w hw)

/-- Recover the actual outputs with one circuit on the entire family.
    This turns a concrete rewiring into a witness of conditional complexity. -/
theorem recover_outputs (C : CircuitDescription Op) (E : Run → Prop) (x : Run → C.Trace)
    (v : Run → Pos → Bool) (credit : List Pos) (r : List (C.Gate × Pos))
    (used : r.map Prod.snd = credit)
    (cost : (C.computedGates.filter fun g => (r.lookup g).isNone).length + credit.length ≤ C.computedGates.length)
    (ok : ∀ w, E w → run C eval r (inputs C (x w)) (v w) = x w) :
    (available C x v credit) ⟶[eval, E, (C.computedGates.length - credit.length)] (fun w => x w ∘ C.output) := by
  obtain ⟨q,price,feed,read,h⟩ := recover_trace eval C E x v credit r used
    (u := C.computedGates.length - credit.length) (by omega) ok
  exact ⟨q,price,feed,read ∘ C.output,fun w hw =>
    congrArg (fun t : C.Trace => t ∘ C.output) (h w hw)⟩

end Replay
end Verity
