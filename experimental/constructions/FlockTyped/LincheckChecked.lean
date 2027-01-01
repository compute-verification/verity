module

public import constructions.FlockTyped.LincheckWitness
public import constructions.FlockTyped.LincheckSkip

/-! A concrete field program for the lincheck conversation. Row weights
and equality tables come from the preceding point. The verifier computes
its independent coefficients with the same RowFold as checkLincheck.
The claim's point is recovered from the issued challenges and local ρ. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
open Verity.Circuit Arithmetic

def checked (S : Constraints) :=
  lincheckProgram (S.kLog - 6) (prepareTables S) (interpolate 64)

variable {E : Type} [Zero E] [OfNat E 1] [Add E] [Mul E]
  (nodes : Fin 64 → E) (scale : E) (S : Constraints)

/-- Tabulate the two prover weights and the verifier coefficients once,
before looking up any wire. Only the verifier's table uses fresh challenges. -/
def tabulate (pe ve : Evaluations E E S) (ch : LincheckCoins E S) (fold : RowFold E S) :=
  (rowWeights (weights nodes scale 1) S pe.z pe.ρ, eqTable (S.outer pe.ρ), fold ve.z ve.ρ ch.α ch.β ch.rounds)

def inputsFor (ve : Evaluations E E S) (z : Table S) (ch : LincheckCoins E S)
    (t : Vector E (2^S.kLog) × Vector E (2^S.blocksLog) × Vector E 64) :=
  sessionInput (S.kLog - 6) (basis nodes scale 1) (dataFor S z t.1 t.2.1)
    ve.a ve.b (t.2.2.toArray.getD · 0) ch.α ch.β ch.rounds ch.last

def claimOf (ch : LincheckCoins E S) (ev : Evaluations E E S) (y : Reading.Pos → E) :
    Claim E E S :=
  ⟨y (.inl 0),fun i => y (.inr i),lincheckPoint S ch.rounds ev.ρ⟩

/-- Both outgoing claims and the verifier equation, even when the
prover and verifier disagree about the preceding evaluations. -/
theorem checked_eq (pe ve : Evaluations E E S) (z : Table S) (ch : LincheckCoins E S)
    (fold : RowFold E S) (mul_zero : ∀ x : E, x * 0 = 0) (mul_one : ∀ x : E, x * 1 = x) :
    let lagrange := weights nodes scale 1
    let y := run (checked S) (inputsFor nodes scale S ve z ch (tabulate nodes scale S pe ve ch fold))
    let (claim,msg) := lincheck lagrange S z pe ch
    claimOf S ch pe (y ∘ Sum.inl) = claim ∧
      (claimOf S ch ve (fun i => y (.inr (.inl i))),
        [(y (.inr (.inr (.inl 0))), y (.inr (.inr (.inr 0))))]) = checkLincheck lagrange S ve msg ch fold := by
  let lagrange := weights nodes scale 1
  have hw : run (interpolate 64) (Sum.elim (scalar ch.last) (basis nodes scale 1)) =
      fun i => skipWeights lagrange ch.last i.val := by
    rw [interpolate_eq]
    funext i
    simp [skipWeights,lagrange]
  have hp := prepare_eq lagrange S pe z ch.α ch.β mul_zero mul_one
  have h := session_eq (S.kLog - 6) (prepareTables S) (interpolate 64) (basis nodes scale 1)
    (dataFor S z (rowWeights lagrange S pe.z pe.ρ) (eqTable (S.outer pe.ρ))) ve.a ve.b ((fold ve.z ve.ρ ch.α ch.β ch.rounds).toArray.getD · 0)
    ch.α ch.β ch.rounds ch.last _ _ _ hp hw
  unfold checked inputsFor tabulate
  dsimp only
  rw [h]
  simp only [lincheck, memo_fn, checkLincheck, claimOf, reading, Function.comp_apply,
    Sum.elim_inl, Sum.elim_inr, pair, scalar]
  have same : (fun i : Fin 64 => skipWeights lagrange ch.last i.val) = lagrange ch.last := by
    funext i
    simp [skipWeights]
  rw [same]
  exact ⟨rfl,rfl⟩
end Constructions.FlockTyped.Linear
