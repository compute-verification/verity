import Proofs.Flock.Argument.Complete.Conditions
import Proofs.Flock.Claims.Complete.Zk.Sim
import Proofs.Flock.Soundness.Discharge.ZkView.Defs
import Proofs.Flock.Soundness.CROnly.Hm96Defs
import evidence.Constructions.Flock.Zk

/-!
# The masked argument at Core's rounds: the statements to be proved

Completeness and special honest-verifier zero knowledge of the masked (`--zk`) Flock argument, stated about the run
`Rounds.Protocol.interact (Masked.protocol s)` at a setting `Masked.fitted` builds. Each claim is a `def … : Prop`; nothing here
is proved but the two identities that show the plain objects are instances of the shared ones (`honestReply_eq_with`,
`accepts_eq_with`). No umbrella imports this module.

* (i) `honestReplyWith`, `honestReplyZk`: the honest reply function, one body over the session program; the plain
  `honestReply` is it at `FlockComplete.sessionS`, the masked one at the deployed pure masked session
  `FlockComplete.sessionSZk` (`Claims/Complete/Zk/Sim.lean`) on the tape `FlockComplete.TapeZk`.
* (ii) `CompleteOfMaskedFitted`: completeness within `δZk t`.
* (iii) `viewZk`: what the verifier observes of a run.
* (iv) `ShvzkOfMaskedFitted`: `Verity.Security.SHVZK` of the run within `εZk t`, for a named simulator.
* (v) The premises expected to remain: `PinnedGapSmall`.
-/

set_option autoImplicit false

namespace FlockArgument.MaskedPlan

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open Rounds (Message History)
open scoped ENNReal

/-! ## (i) The honest reply function, once for both modes -/

/-- **The honest reply function over a session program** `sess`, a function of the answers the session has had (its
sends' bodies and its verdict), with the nonce `nonce`. It is `honestReply`'s body with the session abstracted: at
each position it runs `sess` on the coins the earlier messages hold and sends what the session sends there. -/
def honestReplyWith (sess : (ℕ → Hash.Msg) → Except String (String × Array ByteArray) × Array Hash.Msg)
    (s : Setting) (nonce : ByteArray) : Rounds.Reply Ask := fun p _ xs =>
  let run := sess (answers xs)
  let frames := 5 + 2 * (2 * s.schedule.plan.length)
  .ok <|
    if p = 0 then some (ofBytes (FlockComplete.fitBytes 32 nonce))
    else if p = 2 then
      ((run.2[0]?.bind fun body => linkOf (0 :: body)).bind fun link => link.1[0]?).map ofBytes
    else if p = 4 then some (ofBytes ⟨Array.replicate (16 * s.spec.points) 0⟩)
    else if p < frames then run.2[1 + (p - 5) / 2]?.map fun body => ofBytes (Claims.ofMsg body)
    else match run.1 with
      | .ok (_, proofs) =>
        (Verity.Flock.encodeProof s.schedule.bound s.profile.files.tags.table (p - frames)
          (proofs.getD (p - frames) .empty)).map List.ofFn
      | .error _ => none

/-- The plain honest reply is `honestReplyWith` at the plain session. -/
theorem honestReply_eq_with (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) :
    honestReply H s t w ρ = honestReplyWith (fun A => FlockComplete.sessionS H A s.spec #[t] w ρ.2) s ρ.1 := rfl

/-- **(i) The honest masked reply function** for the setting `s` and its statement `t`, on the witness `w`, the nonce
`ρ.1` and the masked tape `ρ.2`: `honestReplyWith` at the deployed pure masked session `FlockComplete.sessionSZk`
(the program `sessionPZk` of `flock-circuit --zk`, answered by `answers xs`). Its sends are the link message, then each
round's body, the pads root inside the first round's; it stops (sends nothing) at coins its rank check or inner proof
refuses, so the run is not accepted there. -/
def honestReplyZk (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) : Rounds.Reply Ask :=
  honestReplyWith (fun A => FlockComplete.sessionSZk H A s.spec #[t] w ρ.2) s ρ.1

/-! ## The run, once for both modes -/

/-- Core's run of the profile `o`'s protocol `protocolWith o s` against `prover` at the coins `first` and `ω`. -/
def runAtWith (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (prover : Rounds.Reply Ask)
    (ω : Live s) : Except String History :=
  Rounds.Protocol.interact (protocolWith o s) (live s prover first ω)

/-- The run of `protocolWith o s` ends with the verdict one, as an event over the live coins. -/
abbrev acceptsWith (o : Verity.Flock.Argument.Ops) (s : Setting) (prover : Rounds.Reply Ask) (first : Message)
    (ω : Live s) : Prop :=
  Accepted s (runAtWith o s first prover ω)

/-- The plain event is `acceptsWith` at the plain protocol. -/
theorem accepts_eq_with (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) :
    accepts s prover first ω = acceptsWith Plain.ops s prover first ω := rfl

/-- **Completeness at Core's run of the profile `o`**: `RunComplete` with the profile a parameter. -/
def RunCompleteWith {Wit Tp : Type} (o : Verity.Flock.Argument.Ops) (s : Setting) (valid : Wit → Prop)
    (honest : Wit → Tp → Rounds.Reply Ask) (first : Message) (δ : ℝ) : Prop :=
  ∀ z, valid z → ∀ x, 1 - δ ≤ Claims.Pr (acceptsWith o s (honest z x) first)

/-! ## (ii) Completeness -/

/-- **What `Masked.verify` checks of a setting that `Masked.setup` does not**: `Served`'s fields at the masked tags and
`zk := true`, and the port roots' check the masked verifier adds (`PortRoots.checkOf`). Decidable field by field, as
`Served` is; `Served` is to be restated as this at the plain operations (`zk := false`, the profile's tags, no files
check), not copied. -/
structure ServedZk (s : Setting) : Prop where
  scope : _root_.Flock.ProvedScope.checkOf
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) (Verity.Flock.Masked.tags s.profile.files) true s.profile.files.publicFile
    s.profile.files.count false false = .ok ()
  held : _root_.Flock.ProvedScope.programHeld s.profile.files.program = .ok ()
  bound : _root_.Flock.ProvedScope.programBound
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables)
    (s.profile.files.program.map _root_.Flock.ProvedScope.programDigest) = .ok ()
  version : _root_.Flock.ProvedScope.versionWhy (Verity.Flock.Masked.tags s.profile.files) = none
  ports : _root_.Flock.PortRoots.checkOf
    (_root_.Flock.ProvedScope.circuitOf (Verity.Flock.Masked.tags s.profile.files) s.profile.files.circuitFile
      s.profile.files.tables) (Verity.Flock.Masked.tags s.profile.files) s.profile.files.publicFile = .ok ()
  table : Printable s.profile.files.tags.table
  domain : Printable (Verity.Flock.Masked.tags s.profile.files).domainPrefix
  sample : PrintableJson s.sample

/-- **The masked completeness error at one table** of `t.m` variables, over `2^128`: the coins at which the honest
masked prover is refused or its run is not accepted, each term the deployed `εZk`'s at one table (`Ready.lean`):
`2·(m − 13)` zerocheck outer coins equal to one (two repetitions); `2` inner-proof coins `β = 0`; `2·2` for level 0's
pair coins `ρ` (two repetitions, two each); `4·m` for the table's mask-rank checks (`MaskRank.RankBoundAt`, proved as
`maskRankBound`). At `m ≥ 13` it is `(6m − 20)/2^128`. -/
noncomputable def δZk (t : _root_.Flock.Stmt) : ℝ :=
  ((2 * (t.m - 13) + 2 + 2 * 2 + 4 * t.m : ℕ) : ℝ) / 2 ^ 128

/-- **(ii) Completeness of the masked argument at Core's run, for a fitted masked session.** For a setting `Masked.fitted`
builds, at the plain profile's tag class and one table, served: on every witness that satisfies the statement `t`
`Masked.setup` returns (`Traced t`), at every nonce and masked tape and every first message of its turn's length, Core's
run of `Masked.protocol s` against `honestReplyZk sha512 s t` ends with the verdict one with probability at least
`1 − δZk t` over the live coins. Every refused coin vector is counted in `δZk`: a run where the prover stops is a run
that is not accepted. -/
def CompleteOfMaskedFitted : Prop :=
  ∀ {p : Plain.Profile} {sample : Lean.Json} {s : Setting}, Verity.Flock.Masked.fitted p sample = .ok s →
    PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 → ServedZk s →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ first : Message, first.length = 8 * 320 - 1 →
        RunCompleteWith Verity.Flock.Masked.ops s (Traced t) (honestReplyZk sha512 s t) first (δZk t)

/-! ## (iii) The view -/

/-- **(iii) What the verifier observes of one run**: the history Core's run of `Masked.protocol s` leaves, every position's
message (the prover's replies, the verifier's own coins `first` and `ω`, and the verdict), or the run's error. Every
message is released to the verifier (its verdict round reads every earlier position), so this is its whole view. -/
def viewZk (s : Setting) (prover : Rounds.Reply Ask) (first : Message) (ω : Live s) : Except String History :=
  runAtWith Verity.Flock.Masked.ops s first prover ω

/-- The honest prover's view, as a function of its tape `ρ` and the verifier's coins. -/
def honestViewZk (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (first : Message) (ω : Live s) : Except String History :=
  viewZk s (honestReplyZk sha512 s t w ρ) first ω

/-! ## (iv) Special honest-verifier zero knowledge -/

/-- **The honest prover's finite tape**: a finite type `Tp` read as a masked tape, whose uniform law is the honest
prover's randomness (the nonce, the level-0 and pads salts, the pads, the extra lanes, the lane padding and the mask
slot's words, each uniform over its width). The window the deliverable uses is defined from the setup's statement in B. -/
structure TapeWindow where
  Tp : Type
  [fin : Fintype Tp]
  [ne : Nonempty Tp]
  tape : Tp → ByteArray × FlockComplete.TapeZk

attribute [instance] TapeWindow.fin TapeWindow.ne

/-- The pre-final hm96 leaves of the masked table at `t`: level 0's `2^d` codeword positions, each repetition's
`padN` pads positions and its commitment to `τ` (`Composed.coined_card_pre`, with level 0's `logLen` the executable's
`d` and `padN` the pads code's length `(len + K_PAD).nextPowerOfTwo · 2^INNER_LOG_INV_RATE`). -/
def nPreZk (t : _root_.Flock.Stmt) : ℕ :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) =>
    2 ^ (sch.levels.getD 0 default).d +
      2 * (((_root_.Flock.Zk.PadLayout.new t.m t.c.kLog sch.k0).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo *
        2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE) + 2
  | .error _ => 0

/-- The hm96 leaf's hiding gap at the pinned key: the statistical distance of `(M·y, c(y))` from `(U, c(y))` over a
uniform salt `y` (`CROnly.hidingGap`), at which `Claims.Hm96Hiding` holds with no hypothesis (`hm96Hiding_gap`). -/
noncomputable def δ₁ : ℝ≥0∞ :=
  ENNReal.ofReal (FlockSoundness.CROnly.hidingGap FlockSoundness.Discharge.ZkView.My
    FlockSoundness.Discharge.ZkView.saltHash)

/-- **The SHVZK distance at the run**: `2·nPre·δ₁`, the view model's bound (`ViewModel.close`) over the whole table,
both repetitions' leaves counted in `nPreZk`. The two proof frames add nothing: each is a fixed encoding of what the
game's path already holds, padded with zeros to the setting's frame length. -/
noncomputable def εZk (t : _root_.Flock.Stmt) : ℝ≥0∞ := 2 * (nPreZk t : ℝ≥0∞) * δ₁

/-- **(iv) SHVZK of the masked argument at Core's run, for the simulator `sim`**, as `Verity.Security.SHVZK`: statement
`Unit` (the setting and `t` are fixed), relation `Traced t`, the honest prover `honestReplyZk sha512 s t w (W.tape x)` on
the uniform tape `W.Tp`, the verifier's coins `(first, ω)` handed to the simulator in advance, the run Core's run of
`Masked.protocol s`, `efficient` the predicate "is `sim`" (as `zkFlock_properties` names its simulator), and closeness
`StatClose (εZk t)`. The simulator takes the statement and the coins and nothing else: it reads no witness, and it is the
named `simZk s t w0` of B for every dummy `w0` (`ShvzkOfMaskedFitted`). -/
def ShvzkAt (s : Setting) (t : _root_.Flock.Stmt) (W : TapeWindow)
    (sim : Unit × (Message × Live s) → PMF (Except String History)) : Prop :=
  Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
    (fun _ w x => honestReplyZk sha512 s t w (W.tape x)) (fun c : Message × Live s => c)
    (fun prover c _ => runAtWith Verity.Flock.Masked.ops s c.1 prover c.2) (PMF.uniformOfFintype W.Tp)
    (· = sim) (StatClose (εZk t))

/-- **(iv) SHVZK at a fitted masked session.** Under (ii)'s hypotheses, with `simZk` the simulator B defines (the run of
`Masked.protocol s` against the reply function that knows the coins and sends the table simulator's view `simulatorOutputs` on
a dummy witness, read as Core's messages): at every dummy witness `w0`, valid or not, the run is SHVZK within `εZk t`.
Stated over `simZk` as a parameter of this plan: its type takes no witness of `t` beyond the dummy, and the theorem is
for every dummy. -/
def ShvzkOfMaskedFitted
    (simZk : (s : Setting) → _root_.Flock.Stmt → Claims.Flock.Wit → Unit × (Message × Live s) →
      PMF (Except String History))
    (window : Setting → _root_.Flock.Stmt → TapeWindow) : Prop :=
  ∀ {p : Plain.Profile} {sample : Lean.Json} {s : Setting}, Verity.Flock.Masked.fitted p sample = .ok s →
    PlainTags s.profile.files.tags → s.profile.files.count ≤ 1 → ServedZk s →
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ w0 : Claims.Flock.Wit, ShvzkAt s t (window s t) (simZk s t w0)

/-! ## (v) What is expected to remain -/

/-- **The pinned key's hiding gap is below `2^-193`.** Not a random-oracle idealisation and no assumption on SHA-512:
hm96 hiding at the gap is proved (`hm96Hiding_gap`), and the leftover hash lemma bounds the gap on average over the keys
of the universal family (`sum_hidingGap_le`: at most `½·√(2^512·2^512/2^1536) = 2^-257`), with Markov bounding the share
of bad keys (`card_hidingGap_gt`). That the one pinned key `κ₀` is a good key is a statement about one fixed number,
open: it is what turns `εZk t` into `≤ 2^-128` (`two_mul_leaves_le`, at `nPreZk t ≤ 2^64`). -/
def PinnedGapSmall : Prop := δ₁ ≤ (2 : ℝ≥0∞) ^ (-193 : ℤ)

end FlockArgument.MaskedPlan
