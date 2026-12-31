module

public import Serving.Decode
public import verity.circuits.Traversal

/-! Derive the full test word from short advice on the same traversal used by execution. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
open Program
variable {Op : Nat → Type} {V : Type} [BooleanValue V] [Circuit.GateCodec Op]
  {I O : Circuit.Shape} (p : Circuit.Program Op I O) (outs : List O.Pos)
  {σ : Type} (known : ∀ {k}, Op k → (Fin k → Option V) → Option V) (next : Source Op V σ)
  (pub : Fin I.width → Option V) (s : σ)

def walkCircuit : Option (Word × σ) :=
  Seen.word (p.traverse (m := Walk Op V σ) (walkGate known) walkRecord (walkBranch next)
    outs Fin.val (Seen.start pub, s))

theorem walkCircuit_eq :
    walkCircuit p outs known next pub s = walk known next (p.close outs) pub s := by
  simp only [walkCircuit, Circuit.Program.traverse_eq]
  rfl

end Verity.Serving
