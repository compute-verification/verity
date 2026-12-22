import Proofs.Flock.Chain.Honest
import security.Proofs.Argument
import evidence.Constructions.Flock.Statement

/-!
# From a witness of the executable's statement to a witness of the table's

The table game's relation is the table's block R1CS (`Model.Statement.Satisfies`); the running verifier's
statement is `Table.statement` (`evidence/Constructions/Flock/Statement.lean`). `Placed` with `RowsOpen`
(`Executable.lean`) reads a witness of the second off a witness of the first, which is what knowledge
soundness needs. Completeness needs the converse, and it is no reading: SHA-512, HM96 and the padding are rows
of the table and no gates of the executable's circuit, so the table's witness is generated from the trace and
the blinds by computing those rows.

* `Filled t S l`: a map from witnesses of `t.statement l` to witnesses of `S` that keeps the relation. It is
  witness generation for the table, and stays a hypothesis: the tree proves the lowering in the direction of
  `Placed` only.
* `complete_table_statement`: completeness of the table game for the executable's statement, `complete_table`
  pulled back along the fill (`Security.Complete.pullback`).
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game FlockSoundness FlockSoundness.Game FlockSoundness.Model FlockSoundness.Refine
open Verity.Flock.Argument

local notation "𝔽" => FlockLevel3.GF128

/-- **The table's statement is filled from the executable's**: every witness of `t.statement l` gives a witness
satisfying `S`. -/
structure Filled (t : Table) (S : Statement) (l : Security.Ports t.circuit.Gate 1024) where
  fill : (t.statement l).Witness → Witness S.m
  satisfies : ∀ w, (t.statement l).Holds Op.eval w → S.Satisfies (fill w)

variable {K D : Type} [Field K] [Fintype K] [DecidableEq K] [Nonempty D]

/-- **Completeness of one plain Flock table for the executable's statement.** On a witness `w` of
`t.statement l`, the game rejects the simulated honest prover on the filled witness with probability at most
`δ`, at every tape. -/
theorem complete_table_statement (A : Arith 𝔽 K) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D) (S : Statement)
    (sch : Accounting.Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (pL : LiveOut mPts → Prop)
    (opn : Array ByteArray → Opens 𝔽 D) (dg : ByteArray → ByteArray) (dec : ℕ → ByteArray → List Msg)
    (one : ℕ → Bool) (fin : Fin 2 → Array ByteArray → List Msg) (capOf : ByteArray → Cap D) (N : ℕ)
    (hdec : Decodes (tableOut H E) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val S sch hm (extraClaims S ptLocal mPts pts)))
    {Tp : Type} (live : Witness S.m → Tp → Strategy (liveTable dg mPts N)) (δ : ℝ)
    (hlive : ∀ z, S.Satisfies z → ∀ x, 1 - δ ≤ expect (ind pL) (liveTable dg mPts N) (live z x))
    {t : Table} {l : Security.Ports t.circuit.Gate 1024} (F : Filled t S l) :
    Security.Complete (fun (_ : Unit) w => (t.statement l).Holds Op.eval w)
      (fun _ w x => (tableSim A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec).strategy
        (live (F.fill w) x))
      id (fun σ c _ => play (tableC A H E S sch hm ptLocal mPts) σ c) (fun _ out => out.accepted = true)
      (fun _ w ev => ∀ x, mean (fun t : Tape (tableC A H E S sch hm ptLocal mPts)
          ((tableSim A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec).strategy
            (live (F.fill w) x)) =>
        ind ev (x, embed _ _ t)) ≤ δ) :=
  (complete_table A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec live δ hlive).pullback
    (fun _ => F.fill) fun _ => F.satisfies

end FlockChain
