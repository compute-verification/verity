module

public import Proofs.Constructions.PearlPlus.Graph
public import Proofs.Constructions.PearlPlus.Published

/-!
# PoUW, one prover across the challenges

A prover is one `TicketProver`: its tape and everything else it holds are fixed before any coin, so its ticket is a function
of the declaration and the salt, and its openings a function of those and the sample. The runs it has at one declaration
and one salt differ in the sample alone, and load the same passes (`TicketProver.passes_eq`): a proof, not a premise. So
its good tiles, those at which `GoodCell` holds of the values all of its openings show, are a set with no sample in it.

The second challenge is the source of the sample's key. `SampleWithin` names the distance `η` of the sample a uniform
source gives from a uniform sample of tickets, and `sound_of_sampleWithin` bounds, over a uniform source, the chance that
an accepted run leaves the tiles that are not good more than its own published ε of the tickets.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open Rounds Rounds.Execution
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlPlus.Sample

/-- What accepted runs answer on each sample: the check's input and openings of some run of `runs`. -/
def answers {B : Boundary} {P : Params} {select : Message → Option Declaration} (runs : AcceptedRun B P select → Prop)
    (passes : List Pass) (t : ℕ) : Answers passes t :=
  fun _ i opener => ∃ r, runs r ∧ i = r.input ∧ opener = r.opener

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

/-- **The ticket precedes the sample**, of any prover: its runs at one declaration and one salt load the same passes, so
lay out one set of tiles. The graph sends the ticket before it draws the sample (`Transcript.log`). -/
theorem passes_eq {r r' : AcceptedRun B P select} (hr : σ.runs d salt r) (hr' : σ.runs d salt r') : r.passes = r'.passes := by
  obtain ⟨-, hs, ht, -⟩ := hr
  obtain ⟨-, hs', ht', -⟩ := hr'
  have hc : r.decoded.coins = r'.decoded.coins :=
    Option.some.inj (r.decoded.salt_eq.symm.trans ((congrArg B.coins (hs.trans hs'.symm)).trans r'.decoded.salt_eq))
  have hm : r.decoded.manifests = r'.decoded.manifests := Option.some.inj (r.decoded.ticket_eq.symm.trans
    ((congrArg B.manifests (Option.some.inj (ht.symm.trans ht'))).trans r'.decoded.ticket_eq))
  have e := (planMeans _ _ r.decoded.planned).2.1
  have e' := (planMeans _ _ r'.decoded.planned).2.1
  simp only [inputOf] at e e'
  rw [hc, hm] at e
  exact Except.ok.inj (e.symm.trans e')

variable {Q R S : Type} (H : Q → R) (s : S) (r₀ : AcceptedRun B P select)

/-- What the prover answers on each sample at the declaration and the salt. -/
abbrev table : Answers r₀.passes P.draws :=
  Verity.Constructions.PearlPlus.answers (σ.runs (B := B) (P := P) (select := select) d salt) r₀.passes P.draws

/-- The tiles that are not good, by their positions among the tickets. -/
noncomputable def notGood : Finset ℕ :=
  badTiles (fun _ : S => runSalt r₀.passes) (runRoot r₀.passes) H s r₀.passes (σ.table d salt r₀).workload
    (σ.table d salt r₀).trace

end TicketProver

/-- The samples the run's check found over the inert-work bound, the count its published ε is taken at. -/
def AcceptedRun.over {B : Boundary} {P : Params} {select : Message → Option Declaration} (r : AcceptedRun B P select) : ℕ :=
  overInertBoundDraws r.decoded.plan (replay r.decoded.plan r.opener)

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} {Q R S : Type}

/-! ## From a uniform source to the sample -/

/-- **The sample is within `η` of uniform.** Over a uniform source of `L` bytes, the tickets the check draws for
`passes` (the key `drawKey` of the source on the run's commitment, then SHA-512's stream `("u", j)` of the key for
sample `j`, numbered by `uniformOn`) are within `η` of `t` independent uniform tickets: every event of the sample is at
most `η` likelier than under them. `η` is the distance of the SHA-512-derived sample from uniform at these tickets, a
number nothing here bounds: the idealization of the hash is an explicit error term, not a hypothesis. `η = 0` is the
ideal stream, exact of no concrete hash; `η = 1` holds of every hash (`sampleWithin_one`). Uniform stream bytes number
uniform tickets exactly (`coinBytesGiveUniformTickets`, proved), so `η` is the streams' distance from uniform bytes.
The interaction could remove `η`: were the second challenge the `t` streams' `sampleBytes` bytes themselves,
`coinBytesGiveUniformTickets` alone would give uniform tickets. The deployed function that would change is `draw`
(`Run.lean:136`, called at `Check.lean:152`), which reads each sample's bytes from a stream of the key (`drawKey`,
`Run.lean:133`); and the challenge's length would depend on the tickets, which the ticket fixes. -/
def SampleWithin (passes : List Pass) (t L : ℕ) (η : ℝ) : Prop :=
  ∀ E : Sample passes t → Prop,
    Claims.Pr (fun src : Fin L → Fin 256 => ∃ (key : ByteArray) (c : Sample passes t),
        PouwVerifier.PearlPlus.drawKey (Properties.Spot.bytesOf src) (runCommitment passes) = .ok key ∧
        (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets passes))
          (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets passes))) =
            some (finSigmaFinEquiv (c j)).val) ∧ E c) ≤ Claims.Pr E + η

/-- Every sample is within 1 of uniform: the premise can hold. -/
theorem sampleWithin_one (passes : List Pass) (t L : ℕ) : SampleWithin passes t L 1 := fun E =>
  (_root_.Pouw.pr_le_one _).trans (le_add_of_nonneg_left (_root_.Pouw.pr_nonneg E))

/-- **Soundness over a uniform second challenge.** For every prover, declaration and salt, `r₀` any accepted run of the
prover there, on a served instance whose fixed operands are one each, and every `η` with the sample within `η` of
uniform (`SampleWithin`): over a uniform source of `L` bytes, an accepted run on that source leaves the tiles that are
not good (`TicketProver.notGood`, fixed before the sample) more than `epsilon` of the tickets, at the number of samples
that run found over the bound, with probability at most `DELTA + η` (`DELTA` 1/100), or two of the prover's openings
collide (`Rewound`). A tile is good (`GoodCell`) when its credited words are the salted product of its activation rows
and its fixed operand's rows, its fixed rows pass the per-row rules, its inert work is within the bound and its record's
declaration agrees with them. `H` and `s` are the oracle and salt index of the game the deployed theorems are stated in,
and are unused: a tile's noise is SHA-512's (`sha512Sem`), at the run's salt whatever `s` is. It holds of every prover,
with no restriction on its computation: the alternative is a collision exhibited in the prover's own openings. An
accepted run with positive credit exists: the honest prover's `Prove.played`, evaluated by `pearl-prove`. -/
theorem sound_of_sampleWithin (H : Q → R) (s : S) (σ : TicketProver) (d salt : Message) {r₀ : AcceptedRun B P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : P.testInstance = false) {L : ℕ} {η : ℝ}
    (within : SampleWithin r₀.passes P.draws L η) (ticketed : ticketTotal (tickets r₀.passes) ≠ 0) :
    Claims.Pr (fun src : Fin L → Fin 256 => ∃ r : AcceptedRun B P select, σ.runs d salt r ∧
        r.decoded.source = Properties.Spot.bytesOf src ∧
        ¬ TicketShare r₀.passes (σ.notGood d salt H s r₀) (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ) + η ∨
      Rewound (σ.table d salt r₀) := by
  refine (ticketShare_answers (σ.table d salt r₀) H s fun _ _ _ _ _ _ _ => one).imp_left fun h =>
    le_trans (_root_.Pouw.pr_mono ?_) ((within _).trans (add_le_add_left h η))
  rintro src ⟨r, hr, hsrc, hn⟩
  have hp : r.decoded.plan.passes = r₀.passes := σ.passes_eq d salt hr h₀
  have drawn := drawn_of_accept r.decoded.planned r.decoded.accept rfl (by rw [hp]; exact ticketed)
  rw [hp] at drawn
  obtain ⟨key, c, n, hkey, hnum, hD⟩ := drawn
  exact ⟨key, c, hsrc ▸ hkey _ rfl, hnum, n, r.input, r.opener, r.decoded.plan, ⟨r, hr, rfl, rfl⟩, hD, served,
    r.decoded.planned, hn⟩

end Verity.Constructions.PearlPlus
