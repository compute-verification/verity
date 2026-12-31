module

public import constructions.Flock.Plain.Lincheck
public import evidence.Proofs.Flock.Plain.Rounds

@[expose] public section

set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow FlockTyped Layout Linear Wiring

variable {E : Type} [Zero E] [OfNat E 1] [Add E] [Mul E] [DecidableEq E] [Layout E]
  (lagrange : E → Row E) (S : Constraints) (fold : RowFold E S)
  (z : Table S) (pe ve : Values E S) (d : LincheckCoins E S)

/-- For arbitrary local evaluations, recover the prover's claim, the
    independent verifier claim and exactly the reference equation test. -/
theorem lincheck_eq :
    run (Plain.lincheck lagrange S fold) (encode (z,pe,ve,d.α,d.β,d.rounds,d.last)) =
      let (pc, reply) := FlockTyped.lincheck lagrange S z pe d
      let (vc, equations) := checkLincheck lagrange S ve reply d fold
      encode (pc,vc,equations.all (fun e => decide (e.1 = e.2))) := by
  simp only [Plain.lincheck, name_eq, let_eq, ret_eq, place_eq, Function.id_comp]
  simp -index only [Sum.comp_elim, reassoc, Wiring.fst, Wiring.snd, pair, run_compute, prepare, rounds_eq]
  simp only [FlockTyped.lincheck, checkLincheck, List.all_cons, List.all_nil, Bool.and_true]
  rfl
end Constructions.Flock.Plain
