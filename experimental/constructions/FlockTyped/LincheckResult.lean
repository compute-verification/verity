module

public import constructions.FlockTyped.LincheckRounds
public import verity.circuits.Serialization

/-! The loop supplies exactly the row used in the response and the right
side of the verifier's equation. The verifier can start with a different
claim. The tables and the skip weights are inputs to this result. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic
variable {E : Type} [Zero E] [Add E] [Mul E]

theorem result (n : Nat) (c z : Nat → E) (claim : E) (r : Fin n → E) :
    let out := run (rounds n) (input n c z claim r)
    let (messages,row) := lincheckTables r c z
    (fun i => out (.inl (.inr i))) = row ∧
    out (.inr 0) = lincheckRounds r claim messages := by
  rw [rounds_eq, lincheckTables_eq]
  exact ⟨rfl,rfl⟩

theorem readBack (n : Nat) :
    Program.deserialize (rounds n).serialize = some (rounds n) :=
  Program.deserialize_serialize _

section
variable {K : Type} [Add K] [Mul K] [OfNat K 0] [OfNat K 1]

/-- Start the round loop after table preparation. Its actual outputs can
be substituted in both parties' existing phase specifications. -/
theorem phase_eq (lagrange : K → Fin 64 → K) (S : Constraints) (z : Table S)
    (pe ve : Evaluations K K S) (ch : LincheckCoins K S) (fold : RowFold K S) :
    letI : Zero K := ⟨(0 : K)⟩
    let c := circuitTable lagrange S pe.z pe.ρ ch.α ch.β
    let w := foldedWitness S (entryMod (eqTable (S.outer pe.ρ))) z
    let a := ve.a * ch.α + ve.b + ch.β
    let out := run (rounds (S.kLog - 6)) (input _ (entryOr 0 c) w a ch.rounds)
    let m := (lincheck lagrange S z pe ch).2
    let u := fold ve.z ve.ρ ch.α ch.β ch.rounds
    (fun i => out (.inl (.inr i))) = m.row ∧
      (checkLincheck lagrange S ve m ch fold).2 =
        [(dot m.row (u.toArray.getD · 0), out (.inr 0))] := by
  letI : Zero K := ⟨(0 : K)⟩
  let c := circuitTable lagrange S pe.z pe.ρ ch.α ch.β
  let w := foldedWitness S (entryMod (eqTable (S.outer pe.ρ))) z
  have h := result (S.kLog - 6) (entryOr 0 c) w (ve.a * ch.α + ve.b + ch.β) ch.rounds
  simp only [lincheck, memo_fn, checkLincheck]
  exact ⟨h.1, congrArg (fun t => [(_, t)]) h.2.symm⟩
end

/-- The table inputs and folded tables belong to the prover. The verifier
holds the claim and the as-yet unreleased challenges. -/
def owners {A B : Shape} : (A.sum B).Pos → Nat :=
  Sum.elim (fun _ => prover) (fun _ => verifier)

abbrev source (n : Nat) := owners (A := Tables (width n)) (B := Scalar.sum (.axis n))
abbrev target := owners (A := Tables 64) (B := Scalar)

def projected (n : Nat) := (rounds n).project? some (source n) target

def fieldOp : ∀ {I O}, Verity.Instruction Gate Verity.GatesOnly I O → (I → E) → O → E
  | _, _, .action g, x, _ => eval g x
  | _, _, .compute w, _, _ => nomatch w

theorem run_graph {I O : Shape} (p : Circuit I O) (x : I.Pos → E) :
    p.graph.run (m := Id) fieldOp (fun _ => false) x = run p x := by
  unfold run Program.run
  congr 2
  funext i o g xs j
  cases g with
  | action a => rfl
  | compute w => exact nomatch w

end Constructions.FlockTyped.Linear
