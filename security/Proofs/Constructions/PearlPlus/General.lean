module

import all Init.Data.Range.Basic
public import Proofs.Constructions.PearlPlus.Salt
public import Proofs.Constructions.PearlPlus.Passes
public import security.Proofs.Protocols.Strategy

/-!
# PoUW, every prover of Core's execution

Core's `Rounds.Execution.Strategy` answers each of the prover's turns from everything delivered to its turns so far.
`Rounds.liveTicketAndOpening` delivers the declaration to the verifier's turns only: the prover is delivered the salt at its first turn
and the salt and the sample at its second. So a prover depends on the declaration only by being fixed together with
it, before the first challenge; its ticket is a function of the first challenge, and its openings of the two
challenges. A general prover is thereby a Pearl+ `TicketProver` (`TicketProver.ofGeneral`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words Properties.Pouw.PearlPlus
open _root_.Pouw.PearlPlus.Sample

/-- A general prover on `pearl`: its ticket is its reply to the salt, its openings its reply to the salt and then the
salt and the sample. Neither reads the declaration, which `Rounds.liveTicketAndOpening` delivers to the verifier's turns alone. -/
def TicketProver.ofGeneral (σ : Rounds.Execution.Strategy) : TicketProver :=
  ⟨fun _ salt => σ [[salt]], fun _ salt sample => σ [[salt], [salt, sample]]⟩

variable {I : Inputs} {B : Boundary} {P : Params} {select : Message → Option Declaration}

/-! ## One execution -/

/-- **The equation an opened tile satisfies**, written out (the deployed `TileAcceptMeans`, at the pass's own noise).
The tile is the verifier's own enumeration's (`tile?`: record `pos`, rows, columns); the opened A rows, B rows and leaf
are at those positions and open against the call's A root, the fixed operand's root and the pass's transcript root; the
words formed from the opened rows under the pass's salt and the fixed operand's SHA-512 noise (`formed`) hash to the
opened leaf; the rows keep the per-row rules; the replayed inert work is within its bound (`bound = none`) or over it
(`bound = some why`, a tile credited nothing); and where the call commits y, the opened y rows open against its root
and are the words' unscale. -/
def TileEquation (p : Pass) (tid : ℕ) (o : TileOpening) (bound : Option String) : Prop :=
  ∃ pos rows cols ops ch, p.tile? tid = some (pos, rows, cols) ∧
    let r := p.records[pos]!
    let u := r.matmul
    o.a.map (·.position) = rows ∧ o.b.map (·.position) = cols ∧ o.leaf.position = tid ∧
    o.a.all (opens (rowsDomain (activationBinding p.salt u.index) u.index u.m HM96 false) p.rootsA[pos]! ROW_SCHEMA) ∧
    o.b.all (opens (rowsDomain (weightBinding u.weight) (-2) u.n HM96 false)
      ((p.weightRoots.lookup u.weight).getD ByteArray.empty) ROW_SCHEMA) ∧
    opens (transcriptDomain p.salt p.weightsRoot p.count HM96) p.transcriptRoot TILE_SCHEMA o.leaf ∧
    formed p (noiseOf p tid) rows cols u o = .ok (ops, ch) ∧ leaf ch = openedValue o.leaf.value ∧
    Rule.rowsFailure r rows cols ops = none ∧ Rule.inertBoundCheck p.scheme r rows cols ops = .ok bound ∧
    ∀ yRoot, p.yRoots[pos]! = some yRoot → ∃ ys, o.y = .ok ys ∧
      ys.map (·.position) = rows.filter (· < r.realRows) ∧
      ys.all (opens (rowsDomain (yBinding p.salt u.index) u.index r.realRows HM96 false) yRoot ROW_SCHEMA) ∧
      Rule.yReason rows cols ops ch (ys.map fun y => words32 (openedValue y.value)) = none

/-- **One accepted run, no probability.** Every tile the run's plan asks for (the sample's tiles, then each pass's
exclusion tiles) was opened, and its opening satisfies `TileEquation` at the run's own passes. It says nothing of a tile
the run did not open. -/
theorem AcceptedRun.opened (r : AcceptedRun B P select) :
    ∀ pi tid, (pi, tid) ∈ r.decoded.plan.todo → ∃ p o bound, r.passes[pi]? = some p ∧ r.opener pi tid = .ok o ∧
      TileEquation p tid o bound := by
  intro pi tid hm
  obtain ⟨pl, hpl, -, hall⟩ := accept_checks r.input r.opener r.decoded.accept
  cases Except.ok.inj (hpl.symm.trans r.decoded.planned)
  obtain ⟨p, o, hp, ho, hacc, -⟩ := hall pi tid hm
  rcases hacc with h | ⟨why, h⟩
  · exact ⟨p, o, none, hp, ho, tileAcceptMeans p (noiseOf p tid) tid o none h⟩
  · exact ⟨p, o, some why, hp, ho, tileAcceptMeans p (noiseOf p tid) tid o (some why) h⟩

/-- The oracle of the game the deployed theorems are stated in. Pearl+'s noise is SHA-512's and never reads it
(`sha512Sem`), so the statements here fix it at the trivial one. -/
abbrev noOracle : Unit → Unit := id

/-! ## Both challenges -/

/-- The verifier's message of a challenge's bytes. -/
abbrev challenge : ByteArray → Message := bitsOf

/-- **Pearl+ over both challenges, drawn as the protocol draws them**: the first uniform on 224 bytes, then the
sample's source uniform on `L` bytes, for one prover and one declaration fixed before either. For a fixed `η ≥ 0`
the probability is at most `DELTA + η` (`DELTA` 1/100) that the prover has an accepted run `r` on the two challenges which leaves the tiles that are not
good at its salt more than `epsilon` of the tickets, with no collision among the prover's openings at that first
challenge (`Rewound`), on a run whose fixed operands are one each, whose tickets are not all zero, and whose sample is
within `η` of uniform (`SampleWithin`). `η` is the distance of the SHA-512-derived sample from uniform at the run's
tickets, a number nothing here bounds: at `η = 1` the statement is trivially true, at `η = 0` it is the ideal stream's.

The premises of the pointwise statement that depend on the first challenge are conditions on the run inside the
event, since the passes, so the tickets, are the ticket's and vary with the first challenge. Nothing is claimed of first
challenges at which they fail. Averaging is `Pouw.pr_prod_le`. -/
theorem sound_play_joint (σ : Rounds.Execution.Strategy) (d : Message) (L : ℕ) {η : ℝ}
    (hη : 0 ≤ η) (served : P.testInstance = false) :
    Claims.Pr (fun cs : (Fin 224 → Fin 256) × (Fin L → Fin 256) =>
      ∃ r : AcceptedRun Boundary.bytes P select,
        (TicketProver.ofGeneral σ).runs d (challenge (Properties.Spot.bytesOf cs.1)) r ∧
        r.decoded.source = Properties.Spot.bytesOf cs.2 ∧
        OneOperand r.passes ∧ SampleWithin r.passes P.draws L η ∧ ticketTotal (tickets r.passes) ≠ 0 ∧
        ¬ TicketShare r.passes ((TicketProver.ofGeneral σ).notGood d (challenge (Properties.Spot.bytesOf cs.1)) noOracle () r)
          (epsilon P.draws r.over DELTA) ∧
        ¬ Rewound ((TicketProver.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r)) ≤ (DELTA : ℝ) + η := by
  have hδ : (0 : ℝ) ≤ (DELTA : ℝ) := by
    have : (0 : ℚ) ≤ DELTA := by decide
    exact_mod_cast this
  refine _root_.Pouw.pr_prod_le _ _ (add_nonneg hδ hη) fun ch => ?_
  set salt := challenge (Properties.Spot.bytesOf ch) with hsalt
  set τ := TicketProver.ofGeneral σ with hτ
  let Ψ : List Pass → ℕ → Prop := fun passes ov =>
    TicketShare passes (badTiles (fun _ : Unit => runSalt passes) (runRoot passes) noOracle () passes
      (Verity.Constructions.PearlPlus.answers (τ.runs (B := Boundary.bytes) (P := P) (select := select) d salt) passes P.draws).workload
      (Verity.Constructions.PearlPlus.answers (τ.runs (B := Boundary.bytes) (P := P) (select := select) d salt) passes P.draws).trace)
      (epsilon P.draws ov DELTA)
  by_cases hex : ∃ (src : Fin L → Fin 256) (r : AcceptedRun Boundary.bytes P select), τ.runs d salt r ∧
      r.decoded.source = Properties.Spot.bytesOf src ∧ OneOperand r.passes ∧ SampleWithin r.passes P.draws L η ∧
      ticketTotal (tickets r.passes) ≠ 0 ∧ ¬ Ψ r.passes r.over ∧ ¬ Rewound (τ.table d salt r)
  · obtain ⟨-, r₀, h₀, -, one, uni, tick, -, hrew⟩ := hex
    rcases sound_of_sampleWithin noOracle () τ d salt h₀ one served uni tick with h | rew
    · refine le_trans (_root_.Pouw.pr_mono ?_) h
      rintro src ⟨r, hr, hsrc, -, -, -, hbad, -⟩
      have e : r.passes = r₀.passes := τ.passes_eq d salt hr h₀
      have hb : ¬ Ψ r.passes r.over := hbad
      rw [e] at hb
      exact ⟨r, hr, hsrc, hb⟩
    · exact absurd rew hrew
  · refine le_trans (_root_.Pouw.pr_mono (P' := fun _ => False) fun src h => hex ⟨src, h⟩) ?_
    exact (_root_.Pouw.pr_eq_zero fun _ => id).le.trans (add_nonneg hδ hη)

/-! ## The salt as a function of the declaration and the first challenge -/

/-- **The salt of a version-2 record `w` and a first challenge `m`**: `declaredSalt` of the coins the deployed boundary
reads in `m`; empty where it reads none, or `w`'s declared roots have no fold or no salt. No message of the prover
enters. -/
def challengeSalt (w : Lean.Json) (m : Message) : ByteArray :=
  (((bytes? m).bind Coins.ofChallenge?).bind fun k => (declaredSalt k w).toOption).getD ByteArray.empty

/-- **Pearl+ over both challenges, at the salt the declaration and the first challenge fix.** `sound_play_joint` for a
declaration `d` whose record `w` states version 2, with the tiles' salt the function `challengeSalt w` of the first
challenge in place of the run's own: for one prover and one declaration fixed before either challenge, the
probability is at most `DELTA + η` that the prover has an accepted run `r` on the two challenges which leaves the
tiles that are not good at `challengeSalt w` of the first challenge more than `epsilon` of the tickets, and which
exhibits no collision: none among the prover's openings (`Rewound`), none in checking the salt coin's openings
(`CoinBreak`), none of two passes' different fixed operands' roots with one salt (the finder `saltBreak`), none of
two passes' different sets of roots with one fold (the finder `foldBreak`). The run's own conditions stay inside the event: its tickets are
not all zero, and its sample is within `η` of uniform (`SampleWithin`). That its fixed operands are one each is the
record's doing (`AcceptedRun.oneOperand`), not a condition. -/
theorem sound_play_joint_declared (σ : Rounds.Execution.Strategy) (d : Message) (L : ℕ) {η : ℝ}
    (hη : 0 ≤ η) (served : P.testInstance = false) {D : Declaration} {w : Lean.Json} (hd : select d = some D)
    (hw : D.window = some w) (version : wVersion w = .ok W_VERSION) :
    Claims.Pr (fun cs : (Fin 224 → Fin 256) × (Fin L → Fin 256) =>
      ∃ r : AcceptedRun Boundary.bytes P select,
        (TicketProver.ofGeneral σ).runs d (challenge (Properties.Spot.bytesOf cs.1)) r ∧
        r.decoded.source = Properties.Spot.bytesOf cs.2 ∧
        SampleWithin r.passes P.draws L η ∧
        ticketTotal (tickets r.passes) ≠ 0 ∧
        ¬ TicketShare r.passes
          (badTiles (fun _ : Unit => _root_.Pouw.PearlPlus.Bridge.bytesNat
              (challengeSalt w (challenge (Properties.Spot.bytesOf cs.1))))
            (runRoot r.passes) noOracle () r.passes
            ((TicketProver.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r).workload
            ((TicketProver.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r).trace)
          (epsilon P.draws r.over DELTA) ∧
        ¬ Rewound ((TicketProver.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r) ∧
        (∀ k, (bytes? (challenge (Properties.Spot.bytesOf cs.1))).bind Coins.ofChallenge? = some k →
          ¬ r.CoinBreak k ∧ saltBreak k r.passes = none) ∧
        foldBreak r.passes = none) ≤ (DELTA : ℝ) + η := by
  refine le_trans (_root_.Pouw.pr_mono ?_) (sound_play_joint (select := select) σ d L hη served)
  rintro cs ⟨r, hr, hsrc, uni, tick, hbad, hrew, hcol, hfold⟩
  have hw' : r.declared.window = some w := by
    have h := r.selected
    rw [hr.1, hd] at h
    cases h
    exact hw
  obtain ⟨c, k, hb, hk', -⟩ := coins_bytes r.decoded.salt_eq
  have hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k := by rw [hb]; exact hk'
  have hk' := hr.2.1 ▸ hk
  obtain ⟨c1, c2⟩ := hcol k hk'
  have all := (r.salt_declared hk hw' version).resolve_right (by
    rintro (h | h | h)
    exacts [c1 h, by simp [c2] at h, by simp [hfold] at h])
  have h0 : r.passes[0]! ∈ r.passes := by
    cases hp : r.passes with
    | nil =>
      rw [hp] at tick
      exact absurd rfl tick
    | cons a l => simp
  have hs : challengeSalt w (challenge (Properties.Spot.bytesOf cs.1)) = r.passes[0]!.salt := by
    simp [challengeSalt, hk', (all _ h0).2, Except.toOption]
  rw [hs] at hbad
  exact ⟨r, hr, hsrc, r.oneOperand hw' version, uni, tick, hbad, hrew⟩

/-- The lists' three samples: ε is about 78.5%. -/
theorem epsilon_three : epsilon 3 0 DELTA = 784556532 / 1000000000 := by decide +kernel

end Verity.Constructions.PearlPlus
