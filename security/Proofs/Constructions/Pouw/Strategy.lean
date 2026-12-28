import Proofs.Constructions.Pouw.Tiles
import Proofs.Constructions.Pouw.Caught

/-!
# PoUW, one prover across the challenges

A prover is one `Strategy`: its tape and everything else it holds are fixed before any coin, so its ticket is a function
of the declaration and the salt, and its openings a function of those and the sample. The runs it has at one declaration
and one salt differ in the sample alone, and share the ticket (`Strategy.ticketFirst`): a proof, not a premise.

`sound` is about a set. At one declaration and one salt the ticket lays out tiles; the good ones (`Strategy.good`) are
those at which `GoodCell` holds of the values all of the strategy's openings show, a set with no sample in it. Over a
uniform sample, an accepted run leaves the tiles that are not good more than the run's own published ε of the tickets
with probability at most `DELTA`, or two of the strategy's openings collide. `sound_credit` is the scalar summary: the
same bound on the published number.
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

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} {I : Inputs} (σ : Strategy) (d salt : Message)

/-- The strategy's accepted runs at one declaration and one salt. -/
def runs (r : AcceptedRun B P select) : Prop :=
  r.transcript.declaration = d ∧ r.transcript.salt = salt ∧ σ.commit d salt = some r.transcript.ticket ∧
    σ.opening d salt r.transcript.sample = some r.transcript.openings

/-- **The ticket precedes the sample**, of any strategy: its runs at one declaration and one salt have one ticket. -/
theorem ticketFirst : TicketFirst (σ.runs (B := B) (P := P) (select := select) d salt) := fun _ _ h h' =>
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
    (ran : Played (σ.answers d salt p input sample) (pearl B P select p v witness saltIn sampleIn commit open_)
      (fun _ => some d) h out) (yes : out () = some [true])
    (ordered : ∀ (t : Transcript) (i : Fin 5 → ℕ), h = t.log p v i → i 1 = 0 ∧ i 3 ≠ 0) :
    ∃ r : AcceptedRun B P select, σ.runs d salt r ∧ r.transcript.sample = sample := by
  obtain ⟨r, i, hd, hh, hsalt, ht, hsample, ho⟩ := pearl_accepted (a := σ.answers d salt p input sample) rfl hv ran yes
  obtain ⟨h1, h3⟩ := ordered _ i hh
  have es : r.transcript.salt = salt := Option.some.inj (hsalt.symm.trans (hs _))
  have ec : r.transcript.sample = sample := Option.some.inj (hsample.symm.trans (hc _))
  refine ⟨r, ⟨hd, es, ?_, ?_⟩, ec⟩
  · simpa [answers, h1] using ht
  · simpa [answers, h3, ec] using ho

variable {Q R S : Type} (H : Q → R) (s : S) (r₀ : AcceptedRun B P select)

/-- What the strategy answers on each sample at the declaration and the salt. -/
abbrev table : Answers r₀.passes P.draws :=
  Pouw.answers (σ.runs (B := B) (P := P) (select := select) d salt) r₀.passes P.draws

/-- **The good tiles**, of the tiles the ticket lays out: those at which `GoodCell` holds of the values the strategy's
openings show. A function of the declaration, the salt, the ticket `σ.commit d salt` (through `r₀.passes`) and
`σ.opening d salt`: no sample enters it. -/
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

end Strategy

/-- The samples the run's check found over the inert-work bound, the count its published ε is taken at. -/
def AcceptedRun.over {B : Boundary} {P : Params} {select : Message → Option Declaration} (r : AcceptedRun B P select) : ℕ :=
  overInertBoundDraws r.decoded.plan (replay r.decoded.plan r.opener)

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} {Q R S : Type}

/-- **Soundness, of tiles.** For every strategy, declaration and salt, and `r₀` any accepted run of the strategy there,
on a served instance whose fixed operands are one each: over a uniform sample, an accepted run leaves the tiles that are
not good (`Strategy.notGood`, fixed before the sample) more than `epsilon` of the tickets, at the number of samples that
run found over the bound, with probability at most `DELTA` (1/100), or two of the strategy's openings collide
(`Rewound`). A tile is good (`GoodCell`) when its credited words are the salted product of its activation rows and its
fixed operand's rows, its fixed rows pass the per-row rules, its inert work is within the bound and its record's
declaration agrees with them. It holds of every strategy, with no restriction on its computation, and rests on no
assumption: the alternative is a collision exhibited in the strategy's own openings. An accepted run with positive
credit exists, with and without a declared record: the honest prover's `Prove.played`, evaluated by `pearl-prove`. -/
theorem sound (H : Q → R) (s : S) (σ : Strategy) (d salt : Message) {r₀ : AcceptedRun B P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : P.testInstance = false) :
    pr (fun c : Sample r₀.passes P.draws => ∃ (r : AcceptedRun B P select) (n : ℕ), σ.runs d salt r ∧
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
multiply-accumulates of the good tiles (`CreditClaim`) with probability at most `DELTA`, or two of the strategy's
openings collide. -/
theorem sound_credit (H : Q → R) (s : S) (σ : Strategy) (d salt : Message) {r₀ : AcceptedRun B P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) :
    pr (fun c : Sample r₀.passes P.draws => ∃ (r : AcceptedRun B P select) (n : ℕ), σ.runs d salt r ∧
        r.Published c n ∧
        ¬ CreditClaim (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes
          (σ.table d salt r₀).workload (σ.table d salt r₀).trace n) ≤ (DELTA : ℝ) ∨
      Rewound (σ.table d salt r₀) :=
  sound_credit_of_ticketFirst H s (σ.ticketFirst d salt) h₀ one

end Verity.Constructions.Pouw
