import Proofs.Flock.Masked.Honest
import Proofs.Flock.Masked.RepetitionAtTable
import Proofs.Flock.Argument.Headline

/-!
# VEIL applied to Flock: the reader's map

`Proofs/Veil` is VEIL alone: a pads code, the inner argument, soundness of one masked repetition and its hiding,
with no Flock in it. The modules below are where it meets Flock. `Proofs/Flock/Masked/Statement.lean` and
`Proofs/Flock/Masked.lean` are the deployed tree's and are not part of this map.

## The object

* `Masked/Repetition.lean`: Flock's masked repetition is a VEIL masked phase as it stands, and VEIL over it is
  Flock's deployed `--zk` repetition by definition (`veil_eq_repZK`). One masked repetition is sound within the
  clear repetition's error plus the inner proof's (`rep_sound`).
* `Masked/Properties.lean`: `zkRep` and `zkFlock`, the table of two such repetitions, and `maskedTable`, that
  table as run with every oracle a hash commitment. The three properties are stated for this one game.

## Knowledge soundness: proved

* `Masked/JointExtraction.lean`: the compiled masked table is the one-table compiled session, game for game.
* `Masked/KnowledgeSound.lean`: `rerun_sound` and `knowledge_sound` for the named extractor (`answer`), within
  `knowledgeError = ε_c⁻(σ) + runs·adv₀(σ) + 2^{logLen₀}/(e·runs)`. It rests on the arithmetic's code facts alone.

## Special honest-verifier zero knowledge: conditional

* `Masked/IdealLeaves.lean`: one repetition's view is simulated exactly where every unopened leaf is ideal
  (`rep_shvzk`), and the masked values' law is the simulator's fresh draws (`masked_hides`).
* `Masked/HashedLeaves.lean`: with the real hm96 leaves, at every coin vector, what the honest prover sends and
  what the simulator outputs are within `2·|Pre|·δ₁` in total variation (`proverSends_statClose`).
* `Masked/Properties.lean`: `transcript_statClose` and `shvzk` for the game, from a `ViewModel` that is `Valid` and
  `Realizes` the game's honest transcript. `family_statClose` is the form a composition over several statements
  would take; nothing uses it yet.
* `Masked/Honest.lean`: the game's honest prover through the deployed simulation, completeness, and the three
  properties together: `zkFlock_properties`, **conditional on its `Premises`** and on `hdec`. Field by field:
  * `arith`: proved at the executable's arithmetic (`execArith_correct`).
  * `valid`, the view model's conditions at every coin vector: open. Its per-coin content is proved at the
    executable's table, at the coins the honest prover doesn't refuse, for a statement with a mask slot
    (`Composed.coinedOf_setup_of`, `coinedOf_zkParams`, `innerOf_holds_rep_of`); no view model over the game's coin
    vectors is built from those tables, and the refused coins are not treated.
  * `prover`, the honest live prover that realizes the model: open. No masked live prover is defined; neither its
    verdict's probability nor `realizes` is proved for any table.
  * `hdec` and the live verdict `pL`, which the simulation takes: open, for want of a masked executable.

## What VEIL's own hiding result gives at Flock's table

* `Masked/RepetitionHiding.lean`: what reading a repetition as a `Veil.MaskedRun` takes (`RepAsMaskedRun`), and
  the repetition's simulation from `Veil.veil_real_eq` under it.
* `Masked/RepetitionAtTable.lean`: that reading for every table whose replay of the inner proof's constraint is a
  batch over a pads code (`BatchedReplay`, `reading`, `rep_simulated`), and the executable's table as one
  (`coinedReplay`), with each replayed row vanishing on its honest pads (`coinedReplay_rowsVanish`). So the
  executable's repetition is read and simulated from the setup's own premises (`coinedReading`,
  `coined_rep_simulated`): a statement with a mask slot, coins the honest prover doesn't refuse, and a witness
  satisfying the statement whose registered values are the public ones. It discharges none of `Premises`: it is a
  statement inside the table model, about the repetition's algebraic part.

## At a setting

`masked_at_setting`, below: for a setting the executable builds, the masked table game's knowledge soundness and the
masked repetition's simulation, at every masked table over the setting's table statement.

## Numbers

* The repetition's algebraic part: distance zero (`coined_rep_simulated`).
* The whole view with hashed leaves: `2·|Pre|·δ₁` in total variation (`proverSends_statClose`), `Pre` every pre-final
  leaf and `δ₁` the hm96 hiding bound per leaf; at the executable's table `|Pre| = 2^logLen₀ + 2·padN + 2`
  (`Composed.coined_card_pre`), and at `δ₁ = 2^-193` and at most `2^64` leaves the bound is at most `2^-128`
  (`two_mul_leaves_le`).
* The inner proof's error and a `--zk` table's bound at Flock ZK's parameters: `ZkSession.εInner_le_m1`,
  `TabZK.bound_le_m1`.

These are properties of the game and of the table model. The masked executable that runs at Core's rounds
(`Masked.ops`) is `Argument/Masked/`'s: its setup's masked table and its decision are proved there, and its
soundness and knowledge soundness at Core's run (`Argument/Masked/Headline.lean`), from the masked runs as plays of
the masked table game (`simulatesZk`, `Argument/Masked/Simulate.lean`). General zero knowledge is not stated.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink
open FlockSoundness.ZK Verity.Game FlockSoundness.Game

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

/-- **The statement has a mask slot the rest of it avoids**: the `--zk` setup's layout and row check
(`Composed.MaskSetup`), with no delta pair and no region in the mask slot (`Composed.avoidsMask`).
Unproved. `masked_at_setting`'s hiding clause needs it, through `Composed.coined_rows`: the honest masked values are
the clear values of the witness with the mask slot's words replaced. The plain profile's setup, which builds a
setting's statement, establishes neither; the `--zk` setup does (`Composed.maskSetup_of_setupH`). -/
def MaskSlot (t : _root_.Flock.Stmt) : Prop := MaskSetup t ∧ avoidsMask t = true

/-- **A valid witness's registered values are the public ones**, at every coin vector of the table.
Unproved here. `masked_at_setting`'s hiding clause needs it: the simulator sends the public region values, where the
prover sends the witness's. `Composed.coinedOf_reg` proves it of a statement whose regions are whole words. -/
def PublicRegions (P : LigProver) {mPts : ℕ} (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) : Prop :=
  ∀ c w, (coinedOf P Tz t).Valid w →
    ((coinedOf P Tz t).T c).tab.sReg w = ((coinedOf P Tz t).T c).tab.pubReg

/-- **Masked Flock at a setting's statement.** For a setting `s` the executable builds (`Session.setting`, at the plain
tag class and one table, as `sound_of_setting_numbered` takes it), with `t` the statement its setup returns: every masked table
`Tz` over the setting's table statement (`Tz.S = Pr.scope.statement`, the statement of `Scope.table`, whose game
`sound_of_setting_numbered` bounds) has the two properties below. The masked table keeps its own `--zk` schedule, padding and
pads code; the tie to the unmasked argument is the statement alone.

* **Soundness of the masked table game**, with every oracle a hash commitment: knowledge soundness for the named
  extractor `answer`, rerun `runs` times, within `knowledgeError`. No hypothesis: it rests on the executable
  arithmetic's code facts (`execArith_correct`).
* **Special honest-verifier zero knowledge of a masked repetition**, at fixed coins: under `MaskSlot` and
  `PublicRegions`, at every coin vector the honest prover doesn't refuse (`Admits`: `β ≠ 0`, the mask's rank, `ρ`
  independent, no zerocheck outer coin `1`) and every witness satisfying the statement, the algebraic part of
  repetition `r`'s view (`repAlgOf`: the masked values, `(ρ, σ)`, `Y₁`, `Y₂`, `τ`, the opened pads columns) has the law
  of the simulator's. The simulator is `Table.sim w0` on uniform `SimRand`: it reads the table at the coins and a dummy
  witness `w0` fixed before the witness, and nothing else: no witness, no verdict. The distance is zero. With the
  hashed leaves of the whole view the distance is `2·|Pre|·δ₁` (`proverSends_statClose`), and
  `|Pre| = 2^logLen₀ + 2·padN + 2` at this table (`Composed.coined_card_pre`).

The hiding clause has content only at a statement with a mask range. `MaskSetup` does not ask for one, but
`Admits` asks that the mask slot's weights at the `RANK_POINTS` claim points be onto (`MaskRankOk`), and a statement
with no range of kind `mask` has no mask words (`maskWordsOf`), so no coin vector is admitted and the clause is empty
there; this reading of the definitions is not stated as a lemma. Whether a plain profile's circuit has a mask range
is the circuit file's; nothing in a setting says it does. "Masked Flock at the executable's table" therefore means: at
the executable's statement where its circuit carries a mask range the R1CS, the deltas and the regions avoid.

Both are properties of the table model and of the masked table game, at a statement the plain executable sets up.
Nothing here says a verifier that runs has them; the masked executable's own chain is `Argument/Masked/`. -/
theorem masked_at_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ Pr : FlockArgument.Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ {mPts : ℕ} (Tz : TabZK 𝔽 mPts), Tz.S = Pr.scope.statement →
            (∀ {D Sl : Type} [Inhabited D] [Inhabited Sl] (Hs : Hashes 𝔽 D Sl) (runs : ℕ), 1 ≤ runs →
              RerunSound (maskedTable execArith Hs Tz) (fun outs => (outs.getD 0 dfltOutZC).accepted = true)
                Tz.S.Satisfies (answer execArith Hs Tz id) runs (knowledgeError execArith Hs Tz runs)) ∧
            ∀ (P : LigProver), MaskSlot t → PublicRegions P Tz t →
              ∀ c, (coinedOf P Tz t).Admits c → ∀ (r : Fin 2) (w : Witness Tz.S.m), (coinedOf P Tz t).Valid w →
                ∀ w0 : Witness Tz.S.m,
                  (PMF.uniformOfFintype ((coinedOf P Tz t).T c).tab.Rand).map
                      (fun ω => repAlgOf ((coinedOf P Tz t).T c).tab r (((coinedOf P Tz t).T c).tab.view w ω)) =
                    (PMF.uniformOfFintype ((coinedOf P Tz t).T c).tab.SimRand).map
                      (fun σ => repAlgOf ((coinedOf P Tz t).T c).tab r (((coinedOf P Tz t).T c).tab.sim w0 σ)) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting h hT hc
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ⟨hP tb l htab hl, fun Tz hS => ⟨fun Hs runs hK =>
    rerun_sound execArith execArith_correct Hs Tz _ id (fun _ hz => hz) runs hK, fun P hM hreg c hc r w hw w0 =>
    coined_rep_simulated P Tz t c r (hP tb l htab hl).scope.wf hS hM.1 hM.2 hc w hw (hreg c w hw) w0⟩⟩⟩

/-
OPEN. What a masked run at Core's rounds would have to satisfy for `masked_at_setting`'s two clauses, and
`zkFlock_properties`, to be properties of a verifier that runs. The masked setting is `Masked.setting` and item 1 is
`Argument/Masked/Setup.lean`'s `maskedTable_of_setup`; item 2 is proved, as `Argument/Masked/Simulate.lean`'s
`simulatesZk` (Core's masked runs are plays of `maskedTable`) with its consequences `knowledge_sound_of_masked_setting_numbered`
and `sound_of_masked_setting_numbered` (`Argument/Masked/Headline.lean`), whose plan premise `Plan.PlanAgreesZ` is proved at
every masked setting (`Masked.planAgreesZ`, `Argument/Masked/TableCoins.lean`), so they take none. Item 3(a) is proved; item
3(b) and item 4 are stated and reduced at Core's run to one named open premise, `PointFull` (`Argument/Masked/Law.lean`).

1. A masked setting. A function `settingZk p sample bound` returning a setting whose setup yields a statement `t`
   with `MaskSlot t`, a table `Tz : TabZK 𝔽 mPts` with `Tz.S = stmtOf t wf (regionsOf t)`, and Core rounds for the
   `--zk` session. The extension over a plain statement: `t.c.ranges` holds a range `r` of kind `mask` with
   `7 ≤ r.slotLog` and `r.start + 2 ^ r.slotLog ≤ 2 ^ t.c.kLog`, whose columns no delta pair and no region touches
   (`avoidsMask t = true`), and whose words give the claim points' weights rank `128·RANK_POINTS` at the admitted
   coins (`MaskRankOk`); `Tz` adds the `--zk` schedule (`TabZK.sch`, `hpad`) and the pads code (`N`, `dom`, `nP`, `q`,
   `pos`, `δ`) that a plain table does not carry.
2. (Proved: `simulatesZk`, at every masked setting by `Masked.planAgreesZ`.) The run is the game. For every prover `prover : Rounds.Reply Ask` and first message `first`, a strategy `σ` of
   `maskedTable execArith Hs Tz` with
     `Claims.Pr (acceptsZk s prover first) ≤ Pr over the game's coins [(play (maskedTable execArith Hs Tz) σ c).getD 0 dfltOutZC |>.accepted = true]`,
   at `Hs` the SHA-512 hashes: the analogue of `Premises.sound` for the plain run. This is what `hdec` and `pL`
   stand for in `maskedSim`.
3. The honest masked prover, at Core's run (`Argument/Masked/Complete.lean`, `Argument/Masked/Zk.lean`). It is
   `honestReplyZk`, the deployed pure masked session `FlockComplete.sessionSZk` as Core's replies, on the tape window
   `windowZk` (the nonce and one executable cell); for zero knowledge, `honestReplyZkR`, the same refusing an outer
   coin `1`.
   (a) Completeness: the coins it is refused on (`RefusedZk`) have probability at most `δZk t` over Core's live coins
       (`pr_refusedZk_le`) and off them the run is accepted (`Argument/Masked/Accepts.lean`, `accepts_off`): completeness
       at `δZk t` is proved, `complete_of_masked_fitted`, for the prover that refuses an outer coin `1`
       (`honestReplyZkR`), for a setting `ServedZk` holds of.
   (b) The refinement, for the honest prover that refuses an outer coin `1` (`honestReplyZkR`, as the deployed
       frame's `refuse_outer` does: the pure session goes on to the inner proof there, whose batched constraint the
       honest pads miss by a witness-dependent amount, so its view at such a coin is not the model's): at every Core
       coin vector, the honest run's law over the window is Core's run against a uniform nonce and the table model's
       honest output (`ZkEveryCoin.outExe`, refused coins through the cut view), read by the concrete reading
       `readingZk s t Tz` (`Argument/Masked/Reading.lean`: the coins `czZk`, at the rounds `RefusedZk` reads, and the
       messages `msgsZkR`, the honest reply's layout of `sessionCut` answered by Core's coins on the model's view or
       cut, refusing as `honestReplyZkR` does) at the model witness `witZk`: `LawZk`. Its validity half is proved
       (`valid_witZk`), and so is its reduction to `PointFull` (`Argument/Masked/Law.lean`: the window's cell read as
       the model's randomness with fibers of one size, `cellRandZk`, `lawZk_of_point`; two replies agreeing on the
       reached histories give one run, `pointAt_of_run`; every answer before a reply is Core's, `pointRunAt_of_ans`;
       the session reads only the answers before each send, `honestMsgA_congr`, and sends at most one body a round,
       `sendsFitZk_of_fitted`). `PointFull` is open: at every reply position, the honest session's message on Core's
       answers is the reading's.
   (c) At a refused coin vector the model's output is the cut view (`outExe`), so (c) is part of `PointFull`.
4. The view model at Core's coins: the deployed table model is simulated at every one of its coin vectors
   (`ZkEveryCoin.coin_close_le`, from `CoinedOK`, which `Composed.coinedOf_setup_of` proves at a statement with a mask
   slot), read at Core's coins through `CoreReading`; `shvzk_masked_fitted_at` is SHVZK at Core's run within
   `2·nPreZk t·δ`, where hm96 hides at `δ`, for the one simulator `simZk (readingZk s t y.table) w0` (a uniform nonce
   and the table simulator's output run as Core's messages), from `LawZk` alone: `PublicRegions` at the deployed prover is proved
   (`publicRegions_of_setup`, `coinedOf_reg` with `WholeWords t`). `|LeafPos| = nPreZk t` is proved
   (`card_leafPos_eq`, with level 0's length the executable's `d`, `logLen_eq_d`), and at most `2^64` at every fitted
   setting (`nPreZk_le_of_fitted`). Within `2^-128` under the deployed premise `hash-derived-key`
   (`Argument/Masked/Shvzk.lean`'s `shvzk_of_masked_fitted_key`, with `LawZk` proved): hm96
   hiding at `2^-193`
   at the one pinned key, which the leftover hash lemma proves only on average over the family's keys
   (`CROnly.hm96_sha512_bad_keys`: all but `2^-64` of them).
With 2 the soundness clause bounds the run's acceptance; with 3 and 4, `zkFlock_properties` gives completeness and
SHVZK of the run's transcript within `2·|Pre|·δ₁`.
-/

end FlockArgument.Masked
