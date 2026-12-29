import Proofs.Constructions.PearlPlus.Tiles
import Proofs.Constructions.PearlPlus.Caught

/-!
# PoUW, one prover across the challenges

A prover is one `TicketProver`: its tape and everything else it holds are fixed before any coin, so its ticket is a function
of the declaration and the salt, and its openings a function of those and the sample. The runs it has at one declaration
and one salt differ in the sample alone, and share the ticket (`TicketProver.ticketFirst`): a proof, not a premise.

`sound` is about a set. At one declaration and one salt the ticket lays out tiles; the good ones (`TicketProver.good`) are
those at which `GoodCell` holds of the values all of the prover's openings show, a set with no sample in it. Over a
uniform sample, an accepted run leaves the tiles that are not good more than the run's own published ε of the tickets
with probability at most `DELTA`, or two of the prover's openings collide. `sound_credit` is the scalar summary: the
same bound on the published number.
-/

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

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
  Verity.Constructions.PearlPlus.answers (σ.runs (B := B) (P := P) (select := select) d salt) r₀.passes P.draws

/-- **The good tiles**, of the tiles the ticket lays out: those at which `GoodCell` holds of the values the prover's
openings show. A function of the declaration, the salt, the ticket `σ.commit d salt` (through `r₀.passes`) and
`σ.opening d salt`: no sample enters it.

**A property of the family of runs, not of one run.** The values are read off the prover's replies over all samples
at the fixed declaration, salt and ticket: for each tile that some accepted reply opens, one such opening is chosen
(`Answers.opening`), and the tile's rows and words are that opening's (`Answers.workload`, `Answers.trace`); a tile no
accepted reply opens has none and is not good. So "good" speaks of what the prover would open. It is a value the
ticket fixes per tile only up to an exhibited collision: another accepted opening of the same tile shows the same values
or two messages hashed in checking them collide (`answer_good`, the disjunct `Rewound`).

**Not established**: that those values were computed, or held, before the sample was seen. The statements hold equally
of a prover that forms each sampled tile's opening on demand from stored operands. -/
def good : Set _root_.Pouw.PearlPlus.Sample.Cell :=
  {c | c ∈ cells r₀.passes ∧ GoodCell (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes
    (σ.table d salt r₀).workload (σ.table d salt r₀).trace c}

/-- The tiles that are not good, by their positions among the tickets. -/
noncomputable def notGood : Finset ℕ :=
  badTiles (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes (σ.table d salt r₀).workload
    (σ.table d salt r₀).trace

theorem mem_notGood {u : ℕ} :
    u ∈ σ.notGood d salt H s r₀ ↔ ∃ c, (cells r₀.passes)[u]? = some c ∧ c ∉ σ.good d salt H s r₀ := by
  classical
  simp only [notGood, badTiles, Finset.mem_filter, Finset.mem_range, good, Set.mem_ofPred_eq]
  constructor
  · rintro ⟨-, c, hc, hbad⟩
    exact ⟨c, hc, fun h => hbad h.2⟩
  · rintro ⟨c, hk, hbad⟩
    exact ⟨(List.getElem?_eq_some_iff.1 hk).1.trans_eq (tickets_length _).symm, c, hk, fun g =>
      hbad ⟨List.mem_of_getElem? hk, g⟩⟩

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

/-- **The scalar summary** of `sound`: over a uniform sample, an accepted run publishes more than `1 − 1/400` of the
multiply-accumulates of the good tiles (`CreditClaim`) with probability at most `DELTA`, or two of the prover's
openings collide. -/
theorem sound_credit (H : Q → R) (s : S) (σ : TicketProver) (d salt : Message) {r₀ : AcceptedRun B P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) :
    Claims.Pr (fun c : Sample r₀.passes P.draws => ∃ (r : AcceptedRun B P select) (n : ℕ), σ.runs d salt r ∧
        r.Published c n ∧
        ¬ CreditClaim (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes
          (σ.table d salt r₀).workload (σ.table d salt r₀).trace n) ≤ (DELTA : ℝ) ∨
      Rewound (σ.table d salt r₀) :=
  sound_credit_of_ticketFirst H s (σ.ticketFirst d salt) h₀ one

end Verity.Constructions.PearlPlus
