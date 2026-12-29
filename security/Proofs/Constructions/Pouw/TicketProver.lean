import Proofs.Constructions.Pouw.Tiles
import Proofs.Constructions.Pouw.Caught

/-!
# PoUW, one prover across the challenges

A prover is one `TicketProver`: its tape and everything else it holds are fixed before any coin, so its ticket is a function
of the declaration and the salt, and its openings a function of those and the sample. The runs it has at one declaration
and one salt differ in the sample alone, and share the ticket (`TicketProver.ticketFirst`): a proof, not a premise.

`sound` is about a set. At one declaration and one salt the ticket lays out tiles; the good ones are those at which
`GoodCell` holds of the values all of the prover's openings show, a set with no sample in it (`TicketProver.notGood`: the
others). Over a uniform sample, an accepted run leaves the tiles that are not good more than the run's own published ε of
the tickets with probability at most `DELTA`, or two of the prover's openings collide.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds Rounds.Execution
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlPlus.Sample

/-- **One prover.** `commit` is its ticket on a declaration and a salt, `opening` its openings on those and a sample. -/
structure TicketProver where
  commit : Message → Message → Option Message
  opening : Message → Message → Message → Option Message

namespace TicketProver

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} {I : Inputs} (σ : TicketProver) (d salt : Message)

/-- The prover's accepted runs at one declaration and one salt. -/
def runs (r : AcceptedRun B P select) : Prop :=
  r.transcript.declaration = d ∧ r.transcript.salt = salt ∧ σ.commit d salt = some r.transcript.ticket ∧
    σ.opening d salt r.transcript.sample = some r.transcript.openings

/-- **The ticket precedes the sample**, of any prover: its runs at one declaration and one salt have one ticket. -/
theorem ticketFirst : TicketFirst (σ.runs (B := B) (P := P) (select := select) d salt) := fun _ _ h h' =>
  ⟨h.1.trans h'.1.symm, h.2.1.trans h'.2.1.symm, Option.some.inj (h.2.2.1.symm.trans h'.2.2.1)⟩

variable {Q R S : Type} (H : Q → R) (s : S) (r₀ : AcceptedRun B P select)

/-- What the prover answers on each sample at the declaration and the salt. -/
abbrev table : Answers r₀.passes P.draws :=
  Pouw.answers (σ.runs (B := B) (P := P) (select := select) d salt) r₀.passes P.draws

/-- The tiles that are not good, by their positions among the tickets. -/
noncomputable def notGood : Finset ℕ :=
  badTiles (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes (σ.table d salt r₀).workload
    (σ.table d salt r₀).trace

end TicketProver

/-- The samples the run's check found over the inert-work bound, the count its published ε is taken at. -/
def AcceptedRun.over {B : Boundary} {P : Params} {select : Message → Option Declaration} (r : AcceptedRun B P select) : ℕ :=
  overInertBoundDraws r.decoded.plan (replay r.decoded.plan r.opener)

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} {Q R S : Type}

/-- **Soundness, of tiles.** For every prover, declaration and salt, and `r₀` any accepted run of the prover there,
on a served instance whose fixed operands are one each: over a uniform sample, an accepted run leaves the tiles that are
not good (`TicketProver.notGood`, fixed before the sample) more than `epsilon` of the tickets, at the number of samples that
run found over the bound, with probability at most `DELTA` (1/100), or two of the prover's openings collide
(`Rewound`). A tile is good (`GoodCell`) when its credited words are the salted product of its activation rows and its
fixed operand's rows, its fixed rows pass the per-row rules, its inert work is within the bound and its record's
declaration agrees with them. `H` and `s` are the oracle and salt index of the game the deployed
theorems are stated in, and are unused: a tile's noise is SHA-512's (`sha512Sem`), at the run's salt whatever `s` is,
so goodness is the deployed one for every `H` and `s`. It holds of every prover, with no restriction on its
computation, and rests on no assumption: the alternative is a collision exhibited in the prover's own openings. An accepted run with positive
credit exists, with and without a declared record: the honest prover's `Prove.played`, evaluated by `pearl-prove`. -/
theorem sound (H : Q → R) (s : S) (σ : TicketProver) (d salt : Message) {r₀ : AcceptedRun B P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : P.testInstance = false) :
    Claims.Pr (fun c : Sample r₀.passes P.draws => ∃ (r : AcceptedRun B P select) (n : ℕ), σ.runs d salt r ∧
        r.Published c n ∧
        ¬ TicketShare r₀.passes (σ.notGood d salt H s r₀) (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ) ∨
      Rewound (σ.table d salt r₀) := by
  have first := σ.ticketFirst (B := B) (P := P) (select := select) d salt
  refine (ticketShare_answers (σ.table d salt r₀) H s fun _ _ _ _ _ _ _ => one).imp_left
    (le_trans (_root_.Pouw.pr_mono ?_))
  rintro c ⟨r, n, hr, ⟨hpub, hpicks⟩, hn⟩
  exact ⟨n, r.input, r.opener, r.decoded.plan, ⟨r, hr, rfl, rfl⟩,
    ⟨r.decoded.plan, r.decoded.planned, rfl, first.passes hr h₀, hpub, hpicks⟩, served, r.decoded.planned, hn⟩

end Verity.Constructions.Pouw
