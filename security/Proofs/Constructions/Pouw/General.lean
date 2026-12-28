import Proofs.Constructions.Pouw.Ordered
import Proofs.Constructions.Pouw.Sample
import Proofs.Constructions.Pouw.Salt
import evidence.Proofs.Reference.Play

/-!
# PoUW, every prover of Core's execution

Core's `Rounds.Execution.Strategy` answers each of the prover's turns from everything delivered to its turns so far.
`Rounds.pouw` delivers the declaration to the verifier's turns only: the prover is delivered the salt at its first turn
and the salt and the sample at its second. So a strategy depends on the declaration only by being fixed together with
it, before the first challenge; its ticket is a function of the first challenge, and its openings of the two
challenges. A general strategy is thereby a Pearl+ `Strategy` (`Strategy.ofGeneral`), and an accepted run of `pearl`
under Core's `play` of the strategy's own answers is one of its runs (`runs_of_general`). `sound_play` is the bound for
every general strategy, at every first challenge; it is not a joint probability over the two challenges.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds Rounds.Execution
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw (pr)
open _root_.Pouw.PearlPlus.Sample

/-- A general strategy on `pearl`: its ticket is its reply to the salt, its openings its reply to the salt and then the
salt and the sample. Neither reads the declaration, which `Rounds.pouw` delivers to the verifier's turns alone. -/
def Strategy.ofGeneral (σ : Rounds.Execution.Strategy) : Strategy :=
  ⟨fun _ salt => σ [[salt]], fun _ salt sample => σ [[salt], [salt, sample]]⟩

variable {I : Inputs} {B : Boundary} {P : Params} {select : Message → Option Declaration}

/-- **An accepted run of the graph against any prover of Core's execution is a run of its Pearl+ strategy**: `play` of
the answers a general strategy induces on `pearl`, the verifier's two challenges `salt` and `sample`. -/
theorem runs_of_general {X : Type} {p v : Party} {witness : I p X} {saltIn sampleIn : I v Message × ℕ}
    {commit : X → Message → Option Message} {open_ : X → Message → Message → Option Message}
    {input : ℕ → Provider I Id} {d salt sample : Message} (σ : Rounds.Execution.Strategy) (hv : v ≠ p)
    (hs : ∀ j, input j saltIn.1 = some salt) (hc : ∀ j, input j sampleIn.1 = some sample)
    (yes : ((play (σ.answers p input (pearl B P select p v witness saltIn sampleIn commit open_) fun _ => some d)
      (pearl B P select p v witness saltIn sampleIn commit open_) fun _ => some d).run []).1 () = some [true]) :
    ∃ r : AcceptedRun B P select, (Strategy.ofGeneral σ).runs d salt r ∧ r.transcript.sample = sample := by
  set g := pearl B P select p v witness saltIn sampleIn commit open_ with hg
  set a := σ.answers p input g fun _ => some d with ha
  obtain ⟨r, i, hd, hh, hsalt, ht, hsample, ho⟩ := pearl_accepted (a := a) rfl hv (played a g _) yes
  obtain ⟨h1, h3⟩ := turns_of_indexed hv (play_indexed a g fun _ => some d) _ i hh
  have es : r.transcript.salt = salt := Option.some.inj (hsalt.symm.trans (hs _))
  have ec : r.transcript.sample = sample := Option.some.inj (hsample.symm.trans (hc _))
  have L : ((σ.play p input g fun _ => some d).run []).2 = r.transcript.log p v i :=
    (congrArg Prod.snd (σ.play_answers p input g fun _ => some d)).symm.trans hh
  have r0 := σ.answers_reply p input g (fun _ => some d) 0
  have r1 := σ.answers_reply p input g (fun _ => some d) 1
  rw [L] at r0 r1
  simp [delivered, Transcript.log, hv] at r0 r1
  rw [h1] at ht
  rw [h3] at ho
  refine ⟨r, ⟨hd, es, ?_, ?_⟩, ec⟩
  · simpa [Strategy.ofGeneral, es] using r0.symm.trans ht
  · simpa [Strategy.ofGeneral, es, ec] using r1.symm.trans ho

variable {Q R S : Type}

/-- **Pearl+ is sound against every prover of Core's execution.** Fix any general strategy `σ` for the prover on
`pearl Boundary.bytes`, a declaration `d` and a first challenge `salt`, which decodes to the coins `k`; let `r₀` be any
accepted run of `σ` there, on a served instance whose fixed operands are one each. There is one salt `x`, `Coins.saltAt`
of the first challenge at every pass's fixed operands' root, such that over a second challenge of `L` uniform bytes the
probability is at most `DELTA` (1/100) that Core's `play` of `σ`'s own answers accepts and the run leaves the tiles
that are not good at `x` more than `epsilon` of the tickets; or two of `σ`'s openings collide (`Rewound`); or two
messages hashed in checking the salt coin's openings collide (`CoinCollision`).

`H` and `s` are unused, as in `sound`: a tile's noise is SHA-512's at the salt `x`, not an oracle's. It holds at every
first challenge, so over a uniform one. Kinds of assumption: no restriction on `σ`'s computation; the
two collisions are exhibited, not assumed away; `SampleUniform` is an idealized primitive, and without it the same bound
holds over uniform tickets (`sound_tied` at `Strategy.ofGeneral σ`). -/
theorem sound_play (H : Q → R) (s : S) (σ : Rounds.Execution.Strategy) {X : Type} {p v : Party} {witness : I p X}
    {saltIn sampleIn : I v Message × ℕ} {commit : X → Message → Option Message}
    {open_ : X → Message → Message → Option Message} (input : Message → ℕ → Provider I Id) (d salt : Message)
    {r₀ : AcceptedRun Boundary.bytes P select} (h₀ : (Strategy.ofGeneral σ).runs d salt r₀)
    (one : OneOperand r₀.passes) (served : P.testInstance = false) {k : Coins}
    (hk : (bytes? salt).bind Coins.ofChallenge? = some k) {L : ℕ} (uniform : SampleUniform r₀.passes P.draws L)
    (ticketed : ticketTotal (tickets r₀.passes) ≠ 0) :
    (∃ x, (∀ q ∈ r₀.passes, k.saltAt q.weightsRoot = .ok x) ∧
      pr (fun src : Fin L → Fin 256 => ∃ (m : Message) (r : AcceptedRun Boundary.bytes P select),
        Boundary.bytes.source m = some (Properties.Spot.bytesOf src) ∧
        ((play (σ.answers p (input m) (pearl Boundary.bytes P select p v witness saltIn sampleIn commit open_)
            fun _ => some d)
          (pearl Boundary.bytes P select p v witness saltIn sampleIn commit open_) fun _ => some d).run []).1 () =
            some [true] ∧
        (Strategy.ofGeneral σ).runs d salt r ∧ r.transcript.sample = m ∧
        ¬ TicketShare r₀.passes (badTiles (fun _ : S => _root_.Pouw.PearlPlus.Bridge.bytesNat x) (runRoot r₀.passes) H s
          r₀.passes ((Strategy.ofGeneral σ).table d salt r₀).workload ((Strategy.ofGeneral σ).table d salt r₀).trace)
          (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ)) ∨
      Rewound ((Strategy.ofGeneral σ).table d salt r₀) ∨
      ∃ q ∈ r₀.passes, ∃ o, CoinCollision 0 o (k.opening 0 q.weightsRoot) := by
  rcases r₀.salt_tied (h₀.2.1 ▸ hk) with tied | col
  · rcases sound_of_sampleUniform H s (Strategy.ofGeneral σ) d salt h₀ one served uniform ticketed with h | rew
    · refine .inl ⟨r₀.passes[0]!.salt, fun q hq => ?_, le_trans (_root_.Pouw.pr_mono ?_) h⟩
      · have e : q.salt = r₀.passes[0]!.salt := (planMeans _ _ r₀.decoded.planned).2.2.1 q hq
        exact (tied q hq).trans (congrArg Except.ok e)
      · rintro src ⟨m, r, hm, -, hr, hmr, hn⟩
        subst hmr
        exact ⟨r, hr, Option.some.inj (r.decoded.sample_eq.symm.trans hm), hn⟩
    · exact .inr (.inl rew)
  · exact .inr (.inr col)

end Verity.Constructions.Pouw
