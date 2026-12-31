import constructions.Flock.Plain.Lincheck
import verity.runtime.Endpoint

set_option autoImplicit false
namespace Constructions.Flock.Plain.Linear
open Verity.Dataflow FlockTyped Party

variable {E : Type} [Zero E] [OfNat E 1] [Add E] [Mul E] [DecidableEq E] [Layout E]

def order : (n : Nat) → (placed (rounds (E := E) n)).Orders
  | 0 => ()
  | n+1 => ((), (inferInstance,inferInstance,()), (inferInstance,inferInstance,()),
      (inferInstance,inferInstance,()), order n, (), ())

abbrev Input (E : Type) (S : Constraints) := Table S × Values E S × Values E S × Draws E S
abbrev Output (E : Type) (S : Constraints) := PointClaim E S × PointClaim E S × Bool

def source (E : Type) [Layout E] (S : Constraints) : Wires (Input E S) → Party :=
  Sum.elim (fun _ => prover) (Sum.elim (fun _ => prover) (fun _ => verifier))
def target (E : Type) [Layout E] (S : Constraints) : Wires (Output E S) → Party :=
  Sum.elim (fun _ => prover) (fun _ => verifier)

variable (lagrange : E → Row E) (S : Constraints) (fold : RowFold E S)
def ports : (placed (Plain.lincheck lagrange S fold)).Orders :=
  ((inferInstance,inferInstance,()), (inferInstance,inferInstance,()),
    order (E := E) (S.kLog - 6), (inferInstance,inferInstance,()), (inferInstance,inferInstance,()), ())

def endpoints :=
  project? (source E S) (target E S) (placed (Plain.lincheck lagrange S fold)) (ports lagrange S fold)

end Constructions.Flock.Plain.Linear
