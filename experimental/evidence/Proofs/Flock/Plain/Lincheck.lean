import constructions.Flock.Plain.Lincheck
import evidence.Proofs.Flock.Plain.Rounds

set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow FlockTyped Layout Linear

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
  let p := run (compute (prepare lagrange S)) (encode (z,pe,d.α,d.β))
  let a := run (compute (initial (E := E) (S := S))) (encode (ve,d.α,d.β))
  let u := run (rounds (E := E) (S.kLog - 6))
    (Sum.elim (p ∘ Sum.inl) (Sum.elim (p ∘ Sum.inr) (Sum.elim a (encode d.rounds))))
  let v := run (compute (finish lagrange S fold))
    (Sum.elim (encode ve) (Sum.elim (u ∘ Sum.inr ∘ Sum.inr)
      (Sum.elim (u ∘ Sum.inl) (encode (d.α,d.β,d.rounds,d.last)))))
  let w := run (compute (claim (S := S) lagrange))
    (Sum.elim (encode pe) (Sum.elim (u ∘ Sum.inl)
      (Sum.elim (u ∘ Sum.inr ∘ Sum.inl) (v ∘ Sum.inr ∘ Sum.inr))))
  refine Eq.trans (b := Sum.elim w (Sum.elim (v ∘ Sum.inl) (v ∘ Sum.inr ∘ Sum.inl))) ?_ ?_
  · have reassoc {I J K : Type} (f : K → Bool) (g : J → K) (h : I → J) :
        f ∘ (g ∘ h) = (f ∘ g) ∘ h := rfl
    have elim {I J K : Type} (f : K → Bool) (g : I → K) (h : J → K) :
        f ∘ Sum.elim g h = Sum.elim (f ∘ g) (f ∘ h) := by funext i; cases i <;> rfl
    simp [run, Plain.lincheck, named, atParty, place, Program.run, Program.runWith,
      w, v, u, p, a, elim, reassoc]
    rfl
  let c := entryOr 0 (circuitTable lagrange S pe.z pe.ρ d.α d.β)
  let witness := (witnessTable S pe.ρ z).fn
  let q := lincheckTables d.rounds c witness
  let final := lincheckRounds d.rounds (initial (ve,d.α,d.β)) q.1
  have hu : u = encode (q.2,d.rounds,final) := by
    unfold u p a
    rw [run_compute, run_compute]
    exact rounds_eq _ c witness (initial (ve,d.α,d.β)) d.rounds
  have hv : v = encode (finish lagrange S fold (ve,final,q.2,d.α,d.β,d.rounds,d.last)) := by
    unfold v
    rw [hu]
    exact run_compute _ (ve,final,q.2,d.α,d.β,d.rounds,d.last)
  have hw : w = encode (claim (S := S) lagrange (pe,q.2,d.rounds,d.last)) := by
    unfold w
    rw [hu,hv]
    exact run_compute _ (pe,q.2,d.rounds,d.last)
  rw [hw,hv]
  simp only [FlockTyped.lincheck, checkLincheck, List.all_cons, List.all_nil, Bool.and_true]
  rfl
end Constructions.Flock.Plain
