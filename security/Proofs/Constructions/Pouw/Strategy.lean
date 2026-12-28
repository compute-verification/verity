import Proofs.Constructions.Pouw.Forced
import Proofs.Constructions.Pouw.Caught

/-!
# PoUW, one prover across the challenges

A prover is one `Strategy`: its tape and everything else it holds are fixed before any coin, so its ticket is a function
of the declaration and the salt, and its openings a function of those and the sample. The runs it has at one declaration
and one salt differ in the sample alone, and share the ticket (`Strategy.ticketFirst`): a proof, not a premise.

`forced` is about a set. At one declaration and one salt the strategy poses `r₀.problems`; the solved ones
(`Strategy.solved`) are those whose tile is good at the values all of its openings show, a set with no sample in it. Over a
uniform sample, an accepted run leaves the unsolved problems more than the run's own published ε of the tickets with
probability at most `DELTA`, or two of the strategy's openings collide. `forced_credit` is the scalar summary: the same
bound on the published number.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds Rounds.Execution
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw (pr)
open _root_.Pouw.PearlPlus.Sample

/-- **One prover.** `commit` is its ticket on a declaration and a salt, `opening` its openings on those and a sample. -/
structure Strategy where
  commit : Message → Message → Option Message
  opening : Message → Message → Message → Option Message

namespace Strategy

variable {B : Boundary} {select : Message → Option Statement} {I : Inputs} (σ : Strategy) (d salt : Message)

/-- The strategy's accepted runs at one declaration and one salt. -/
def runs (r : AcceptedRun B select) : Prop :=
  r.transcript.declaration = d ∧ r.transcript.salt = salt ∧ σ.commit d salt = some r.transcript.ticket ∧
    σ.opening d salt r.transcript.sample = some r.transcript.openings

/-- **The ticket precedes the sample**, of any strategy: its runs at one declaration and one salt have one ticket. -/
theorem ticketFirst : TicketFirst (σ.runs (B := B) (select := select) d salt) := fun _ _ h h' =>
  ⟨h.1.trans h'.1.symm, h.2.1.trans h'.2.1.symm, Option.some.inj (h.2.2.1.symm.trans h'.2.2.1)⟩

/-- The replies Core's interpreter reads, for the salt and the sample the verifier holds: the ticket at the prover's first
turn, the openings at every later one. -/
def answers (prover : Party) (input : ℕ → Provider I Id) (sample : Message) : Rounds.Execution.Answers I :=
  ⟨prover, input, fun j => if j = 0 then σ.commit d salt else σ.opening d salt sample⟩

/-- **An accepted run of the graph against a strategy is one of its runs**, where the log numbers the prover's turns as
the interpreter does (`ordered`): Core's `Played` reads the index of a turn from the log and holds it to nothing. -/
theorem runs_of_ordered {X : Type} {p v : Party} {witness : I p X} {saltIn sampleIn : I v Message × ℕ}
    {commit : X → Message → Option Message} {open_ : X → Message → Message → Option Message}
    {input : ℕ → Provider I Id} {sample : Message} (hv : v ≠ p) (hs : ∀ j, input j saltIn.1 = some salt)
    (hc : ∀ j, input j sampleIn.1 = some sample) {h : Log} {out : Unit → Option Message}
    (ran : Played (σ.answers d salt p input sample) (pearl B select p v witness saltIn sampleIn commit open_)
      (fun _ => some d) h out) (yes : out () = some [true])
    (ordered : ∀ (t : Transcript) (i : Fin 5 → ℕ), h = t.log p v i → i 1 = 0 ∧ i 3 ≠ 0) :
    ∃ r : AcceptedRun B select, σ.runs d salt r ∧ r.transcript.sample = sample := by
  obtain ⟨r, i, hd, hh, hsalt, ht, hsample, ho⟩ := pearl_accepted (a := σ.answers d salt p input sample) rfl hv ran yes
  obtain ⟨h1, h3⟩ := ordered _ i hh
  have es : r.transcript.salt = salt := Option.some.inj (hsalt.symm.trans (hs _))
  have ec : r.transcript.sample = sample := Option.some.inj (hsample.symm.trans (hc _))
  refine ⟨r, ⟨hd, es, ?_, ?_⟩, ec⟩
  · simpa [answers, h1] using ht
  · simpa [answers, h3, ec] using ho

variable {Q R S : Type} (H : Q → R) (s : S) (r₀ : AcceptedRun B select)

/-- What the strategy answers on each sample at the declaration and the salt. -/
abbrev table : Answers r₀.passes r₀.statement.draws :=
  Pouw.answers (σ.runs (B := B) (select := select) d salt) r₀.passes r₀.statement.draws

/-- **A solved problem**: its tile is good at the values all of the strategy's openings show. -/
def Solved (c : Problem) : Prop :=
  GoodCell (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes (σ.table d salt r₀).workload
    (σ.table d salt r₀).trace c.tile

/-- **The solved set**, of the problems the ticket poses. It is a function of the strategy, the declaration and the salt:
no sample enters it. -/
def solved : Set Problem := {c | c ∈ r₀.problems ∧ σ.Solved d salt H s r₀ c}

/-- The unsolved problems, by their positions among the tickets. -/
noncomputable def unsolved : Finset ℕ :=
  badTiles (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes (σ.table d salt r₀).workload
    (σ.table d salt r₀).trace

theorem mem_unsolved {u : ℕ} :
    u ∈ σ.unsolved d salt H s r₀ ↔ ∃ c, r₀.problems[u]? = some c ∧ c ∉ σ.solved d salt H s r₀ := by
  classical
  simp only [unsolved, badTiles, Finset.mem_filter, Finset.mem_range, AcceptedRun.problems, List.getElem?_map, solved,
    Set.mem_setOf_eq, Solved, Option.map_eq_some_iff, List.mem_map]
  constructor
  · rintro ⟨-, c, hc, hbad⟩
    exact ⟨⟨c⟩, ⟨c, hc, rfl⟩, fun h => hbad h.2⟩
  · rintro ⟨c, ⟨k, hk, rfl⟩, hbad⟩
    exact ⟨(List.getElem?_eq_some_iff.1 hk).1.trans_eq (tickets_length _).symm, k, hk, fun g =>
      hbad ⟨⟨k, List.mem_of_getElem? hk, rfl⟩, g⟩⟩

end Strategy

/-- The samples the run's check found over the inert-work bound, the count its published ε is taken at. -/
def AcceptedRun.over {B : Boundary} {select : Message → Option Statement} (r : AcceptedRun B select) : ℕ :=
  overInertBoundDraws r.decoded.plan (replay r.decoded.plan r.opener)

variable {B : Boundary} {select : Message → Option Statement} {Q R S : Type}

/-- **The forced problems.** For every strategy, declaration and salt, and `r₀` any accepted run of the strategy there, on
a served instance whose fixed operands are one each: the solved set is fixed before the sample, and over a uniform sample
an accepted run leaves the unsolved problems more than `epsilon` of the tickets, at the number of samples that run found
over the bound, with probability at most `DELTA` (1/100), or two of the strategy's openings collide (`Rewound`). -/
theorem forced (H : Q → R) (s : S) (σ : Strategy) (d salt : Message) {r₀ : AcceptedRun B select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : r₀.statement.testInstance = false) :
    pr (fun c : Sample r₀.passes r₀.statement.draws => ∃ (r : AcceptedRun B select) (n : ℕ), σ.runs d salt r ∧ r.Published c n ∧
        ¬ Covered r₀.passes (σ.unsolved d salt H s r₀) (epsilon r₀.statement.draws r.over DELTA)) ≤ (DELTA : ℝ) ∨
      Rewound (σ.table d salt r₀) := by
  have first := σ.ticketFirst (B := B) (select := select) d salt
  refine (covered_answers (σ.table d salt r₀) H s fun _ _ _ _ _ _ _ => one).imp_left
    (le_trans (_root_.Pouw.pr_mono ?_))
  rintro c ⟨r, n, hr, ⟨hpub, hpicks⟩, hn⟩
  exact ⟨n, r.input, r.opener, r.decoded.plan, ⟨r, hr, rfl, rfl⟩,
    ⟨r.decoded.plan, r.decoded.planned, congrArg Statement.draws (first.statement hr h₀), first.passes hr h₀, hpub,
      hpicks⟩, (congrArg Statement.testInstance (first.statement hr h₀)).trans served, r.decoded.planned, hn⟩

/-- **The scalar summary** of `forced`: the published number exceeds `1 − 1/400` of the solved problems'
multiply-accumulates with probability at most `DELTA`, or two of the strategy's openings collide. -/
theorem forced_credit (H : Q → R) (s : S) (σ : Strategy) (d salt : Message) {r₀ : AcceptedRun B select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) :
    pr (fun c : Sample r₀.passes r₀.statement.draws => ∃ (r : AcceptedRun B select) (n : ℕ), σ.runs d salt r ∧ r.Published c n ∧
        ¬ CreditClaim (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes (σ.table d salt r₀).workload
          (σ.table d salt r₀).trace n) ≤ (DELTA : ℝ) ∨
      Rewound (σ.table d salt r₀) :=
  forced_of_ticketFirst H s (σ.ticketFirst d salt) h₀ one

end Verity.Constructions.Pouw
