import Proofs.Constructions.Pouw.Strategy

/-!
# PoUW, the second challenge: from a uniform source to the sample

The second challenge is the source of the sample's key. `SampleUniform` names the step from uniform source bytes to a
uniform sample of tickets, and `sound_of_sampleUniform` is `sound` over a uniform second challenge under it.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw (pr)
open _root_.Pouw.PearlPlus.Sample

/-- **The sample is uniform.** Over a uniform source of `L` bytes, the tickets the check draws for `passes` (the key
`drawKey` of the source on the run's commitment, then SHA-512's stream `("u", j)` of the key for sample `j`, numbered by
`uniformOn`) are distributed as `t` independent uniform tickets: every event of the sample is at most as likely as under
them. **The model**: the streams of a key derived from a uniform source are independent uniform bytes, which nothing
proves of SHA-512: an idealized primitive, exact of no concrete hash, and no restriction on the prover. **Proved**:
uniform stream bytes number uniform tickets (`coinBytesGiveUniformTickets`). The interaction could supply real uniform
bits instead: were the second challenge the `t` streams' `sampleBytes` bytes themselves, `coinBytesGiveUniformTickets`
alone would give uniform tickets, with no assumption. The deployed function that would change is `draw` (`Run.lean:136`,
called at `Check.lean:152`), which reads each sample's bytes from a stream of the key (`drawKey`, `Run.lean:133`); and
the challenge's length would depend on the tickets, which the ticket fixes. -/
def SampleUniform (passes : List Pass) (t L : ℕ) : Prop :=
  ∀ E : Sample passes t → Prop,
    pr (fun src : Fin L → Fin 256 => ∃ (key : ByteArray) (c : Sample passes t),
        PouwVerifier.PearlPlus.drawKey (Properties.Spot.bytesOf src) (runCommitment passes) = .ok key ∧
        (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets passes))
          (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets passes))) =
            some (finSigmaFinEquiv (c j)).val) ∧ E c) ≤ pr E

/-- An accepted answer's sample is the one its source's key numbers. -/
theorem numbered {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} {passes : List Pass}
    (hpl : plan i = .ok pl) (h : (check i opener).accept = true) (hp : pl.passes = passes)
    (hW : ticketTotal (tickets passes) ≠ 0) (hheld : i.held = none) :
    ∃ (key : ByteArray) (c : Sample passes i.draws) (n : ℕ),
      (∀ src, i.source = some src → PouwVerifier.PearlPlus.drawKey src (runCommitment passes) = .ok key) ∧
      (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets passes))
        (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets passes))) =
          some (finSigmaFinEquiv (c j)).val) ∧
      Publishes i opener pl n ∧ pl.picks = List.ofFn fun j => tileOf (tickets passes) (c j) := by
  subst hp
  obtain ⟨key, c, n, hkey, hnum, hD⟩ := drawn_of_accept hpl h hW
  obtain ⟨-, -, -, -, hroot, -, hsrc, -⟩ := planMeans i pl hpl
  obtain ⟨pl', hpl', -, -, hpub, hpicks⟩ := hD
  cases hpl.symm.trans hpl'
  refine ⟨key, c, n, fun src e => ?_, hnum, hpub, hpicks⟩
  cases Option.some.inj (e.symm.trans (hsrc hheld))
  exact hroot ▸ hkey

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} {Q R S : Type}

/-- **Soundness over a uniform second challenge**, under `SampleUniform`: for every strategy, declaration and salt, over a
uniform source of `L` bytes, an accepted run on that source leaves the tiles that are not good more than `epsilon` of
the tickets with probability at most `DELTA`, or two of the strategy's openings collide. -/
theorem sound_of_sampleUniform (H : Q → R) (s : S) (σ : Strategy) (d salt : Message) {r₀ : AcceptedRun B P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : P.testInstance = false) {L : ℕ}
    (uniform : SampleUniform r₀.passes P.draws L) (ticketed : ticketTotal (tickets r₀.passes) ≠ 0) :
    pr (fun src : Fin L → Fin 256 => ∃ r : AcceptedRun B P select, σ.runs d salt r ∧
        r.decoded.source = Properties.Spot.bytesOf src ∧
        ¬ TicketShare r₀.passes (σ.notGood d salt H s r₀) (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ) ∨
      Rewound (σ.table d salt r₀) := by
  rcases sound H s σ d salt h₀ one served with h | rew
  · refine .inl (le_trans (_root_.Pouw.pr_mono ?_) ((uniform _).trans h))
    rintro src ⟨r, hr, hsrc, hn⟩
    have hp : r.decoded.plan.passes = r₀.passes :=
      (σ.ticketFirst (B := B) (P := P) (select := select) d salt).passes hr h₀
    obtain ⟨key, c, n, hkey, hnum, hpub, hpicks⟩ := numbered r.decoded.planned r.decoded.accept hp ticketed rfl
    exact ⟨key, c, hsrc ▸ hkey _ rfl, hnum, r, n, hr, ⟨hpub, hpicks⟩, hn⟩
  · exact .inr rew

end Verity.Constructions.Pouw
