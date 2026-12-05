module

public import Definitions.Model.Declared
public import Proofs.Core.Circuit

/-!
# The declared circuit only grows: proof

A circuit with an execution block appended contains it (`Containment.append`), and the compiler's output on one more
interval's advice is its output so far with that interval's block appended (`Compiler.runFrom_append`).
-/

@[expose] public section

namespace Verity

/-- `C ‖ E` contains `C`, each gate of `C` at its own index. -/
def Containment.append (C : Circuit) (E : C.Extension) : Containment C (C.append E) where
  emb := Fin.castAdd E.n
  emb_inj := Fin.castAdd_injective _ _
  emb_w g := Fin.append_left C.w E.w g
  isInput_emb g := Fin.append_left C.isInput E.isInput g
  reads_emb g _ := Fin.append_left (fun g => (C.reads g).map (Fin.castAddEmb E.n)) E.reads g
  op_emb g _ v := by
    change (C.appendOp E (Fin.castAdd E.n g) v).cast _ = _
    simp only [Circuit.appendOp, Fin.addCases_left, BitVec.cast_cast, BitVec.cast_eq]
    rfl
  outputs_emb o ho := Finset.mem_union_left _ (Finset.mem_map_of_mem _ ho)

theorem Compiler.runFrom_append (B : Compiler) (a : List (List Bool)) (x : List Bool) (o : Compiler.Output) :
    B.runFrom (a ++ [x]) o = (B.runFrom a o).append (B.step (B.runFrom a o) x) := by
  induction a generalizing o with
  | nil => rfl
  | cons y a ih => exact ih _

namespace SecurityProofs

theorem DeclaredGrows : Guarantees.DeclaredGrows := by
  intro d
  refine ⟨rfl, ?_, fun e => ?_⟩
  · simp [RegisteredCircuit.upTo, RegisteredCircuit.out]
  · by_cases h : e < d.a.length
    · have ht : d.a.take (e + 1) = d.a.take e ++ [d.a[e]] := List.take_succ_eq_append_getElem h
      simp only [RegisteredCircuit.upTo, Compiler.run, ht, Compiler.runFrom_append]
      exact ⟨Containment.append _ _⟩
    · have ht : d.a.take (e + 1) = d.a.take e := by
        rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
      simp only [RegisteredCircuit.upTo, ht]
      exact ⟨Containment.refl _⟩

end SecurityProofs

end Verity
