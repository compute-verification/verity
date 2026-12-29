import Proofs.Constructions.PearlPlus.TicketProver

/-!
# PoUW, the second challenge: from a uniform source to the sample

The second challenge is the source of the sample's key. `SampleWithin` names the distance `η` of the sample a uniform
source gives from a uniform sample of tickets, and `sound_of_sampleWithin` is `sound` over a uniform second challenge,
at `DELTA + η`.
-/

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open Rounds
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlPlus.Sample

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

theorem SampleWithin.mono {passes : List Pass} {t L : ℕ} {η η' : ℝ} (h : SampleWithin passes t L η) (le : η ≤ η') :
    SampleWithin passes t L η' := fun E => (h E).trans (by linarith)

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

/-- **Soundness over a uniform second challenge**, the hash's distance from uniform an error term: for every prover,
declaration and salt, and every `η` with the sample within `η` of uniform (`SampleWithin`), over a uniform source of `L`
bytes an accepted run on that source leaves the tiles that are not good more than `epsilon` of the tickets with
probability at most `DELTA + η`, or two of the prover's openings collide. -/
theorem sound_of_sampleWithin (H : Q → R) (s : S) (σ : TicketProver) (d salt : Message) {r₀ : AcceptedRun B P select}
    (h₀ : σ.runs d salt r₀) (one : OneOperand r₀.passes) (served : P.testInstance = false) {L : ℕ} {η : ℝ}
    (within : SampleWithin r₀.passes P.draws L η) (ticketed : ticketTotal (tickets r₀.passes) ≠ 0) :
    Claims.Pr (fun src : Fin L → Fin 256 => ∃ r : AcceptedRun B P select, σ.runs d salt r ∧
        r.decoded.source = Properties.Spot.bytesOf src ∧
        ¬ TicketShare r₀.passes (σ.notGood d salt H s r₀) (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ) + η ∨
      Rewound (σ.table d salt r₀) := by
  rcases sound H s σ d salt h₀ one served with h | rew
  · refine .inl (le_trans (_root_.Pouw.pr_mono ?_) ((within _).trans (by linarith)))
    rintro src ⟨r, hr, hsrc, hn⟩
    have hp : r.decoded.plan.passes = r₀.passes :=
      (σ.ticketFirst (B := B) (P := P) (select := select) d salt).passes hr h₀
    obtain ⟨key, c, n, hkey, hnum, hpub, hpicks⟩ := numbered r.decoded.planned r.decoded.accept hp ticketed rfl
    exact ⟨key, c, hsrc ▸ hkey _ rfl, hnum, r, n, hr, ⟨hpub, hpicks⟩, hn⟩
  · exact .inr rew

end Verity.Constructions.PearlPlus
