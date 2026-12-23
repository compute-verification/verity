import Proofs.Flock.Soundness.Refine.LiveCompiled
import Proofs.Flock.Argument.Table.Path
import Proofs.Flock.Argument.Run.Sound

/-!
# The honest prover of a game, through the simulation of the live session

The tree's honest prover is a program that writes a live session: framed bytes each round, answered by the
round's coins, then the proof files. The table games (`PlainTable.game`, `maskedTable`) hold no bytes, and the
deployed simulation `Sim pL pg L g` (`Proofs/Flock/Soundness/Refine/Live.lean`) plays a game `g` against any prover of a live session
`L`: `d.strategy s`. The honest prover of a game is that strategy at the honest live prover. Soundness reads
the same simulation in the other direction (`Sim.prob_le` bounds every live prover by a game prover).

* `Sim.coins`, `Sim.read`, `Sim.path_strategy`: **what the simulated prover sends is a reading of what the
  live prover sends.** At the game's coins `c`, the simulated prover's path is `d.read c` of the live prover's
  path on the live coins `d.coins c`. The reading is fixed by the simulation and the coins: it reads no
  witness and no prover.
* `Sim.expect_le`: the game accepts the simulated prover at least as often as the live verdict holds.
* `LiveProver`: **an honest prover of a live session, with what completeness needs of it**: a strategy for
  each valid witness and tape, of which the live verdict holds with probability at least `1 − δ`.
  `LiveProver.complete`: `Verity.Security.Complete` of the game for the simulated prover, within `δ` at every
  tape. The simulation adds nothing to `δ`.
* `path_law_of_live`: if the honest live prover's transcript is, in law over its tape, a reading of a view,
  so is the simulated prover's, by the composed reading. This is the premise `hreal` of `shvzk_of_views`.
* `RunComplete`, `complete_run`: **completeness at Core's run.** `RunComplete` says the honest reply function
  of the Flock rounds makes `Rounds.Protocol.interact (protocol s)` return the verdict one except with
  probability `δ` over the live coins, at a first message of the verifier. It is open
  (`Complete/Reply.lean`). From it the table game rejects the strategy the simulation gives that reply
  function (`Scope.strategy`, the one `session_sound` bounds) with probability at most `δ`:
  `RunComplete.liveProver` is the `LiveProver`. `complete_run` also takes the refinement's two premises:
  `TapesDecode`, which `tapesDecode` proves for `hm96` leaves at retained rounds, and `RecordReads`, which
  `recordReads` (`Run/Record.lean`) proves at the record's own wire and digest.

`coins`, `read`, `path_strategy` and `expect_le` extend the deployed `FlockSoundness.Game.Sim`, in its
namespace: they are facts of every simulation and read nothing of this directory but `Coins` and `Path`.
-/

set_option autoImplicit false

namespace FlockSoundness.Game.Sim

open Verity Verity.Game FlockArgument

variable {α β : Type} {pL : β → Prop} {pg : α → Prop}

/-- **The live coins a simulation reads the game's coins as**: the game's coin at each shared coin, through
the simulation's bijection, after every live message. Where no live run is accepted the live coins are
arbitrary. -/
noncomputable def coins : {L : Game β} → {g : Game α} → Sim pL pg L g → Coins g → Coins L
  | _, _, .ret _, _ => ()
  | _, _, .model m d, c => d.coins (c m)
  | _, _, .live f, c => fun m => (f m).coins c
  | _, _, @Sim.coin _ _ _ _ C C' _ _ _ _ k k' e f, c =>
    let c' : C' × ((x : C') → Coins (k' x)) := c
    ((e c'.1, fun x => cast (congrArg (fun y => Coins (k y)) (e.apply_symm_apply x))
      ((f (e.symm x)).coins (c'.2 (e.symm x)))) : C × ((x : C) → Coins (k x)))
  | L, _, .dead _ _, _ => Classical.arbitrary (Coins L)

/-- **The simulation's reading of a live path** at the game's coins: the game's messages are the simulation's
answers to the live ones, its coins the live coins through the bijection. Where no live run is accepted it is
the path of the simulation's fixed strategy. -/
noncomputable def read : {L : Game β} → {g : Game α} → Sim pL pg L g → Coins g → Path L → Path g
  | _, _, .ret _, _, _ => ()
  | _, _, .model m d, c, p => ⟨m, d.read (c m) p⟩
  | _, _, .live f, c, p => (f p.1).read c p.2
  | _, _, @Sim.coin _ _ _ _ C C' _ _ _ _ k k' e f, c, p =>
    let c' : C' × ((x : C') → Coins (k' x)) := c
    let p' : (x : C) × Path (k x) := p
    (⟨e.symm p'.1, (f (e.symm p'.1)).read (c'.2 (e.symm p'.1))
      (cast (congrArg (fun y => Path (k y)) (e.apply_symm_apply p'.1).symm) p'.2)⟩ : (x : C') × Path (k' x))
  | _, g, .dead _ σ, c, _ => path g σ c

/-- **The simulated prover's path is the reading of the live prover's path.** -/
theorem path_strategy : ∀ {L : Game β} {g : Game α} (d : Sim pL pg L g) (s : Strategy L) (c : Coins g),
    path g (d.strategy s) c = d.read c (path L s (d.coins c))
  | _, _, .ret _, _, _ => rfl
  | _, _, .model m d, s, c => congrArg (Sigma.mk m) (path_strategy d s (c m))
  | _, _, .live f, s, c => path_strategy (f s.1) s.2 c
  | _, _, @Sim.coin _ _ _ _ C C' _ _ _ _ k k' e f, s, c => by
      obtain ⟨c₁, c₂⟩ : C' × ((x : C') → Coins (k' x)) := c
      have key : ∀ (y : C') (h : e y = e c₁),
          (⟨y, (f y).read (c₂ y) (cast (congrArg (fun z => Path (k z)) h.symm)
            (path (k (e c₁)) (s (e c₁)) (cast (congrArg (fun z => Coins (k z)) h) ((f y).coins (c₂ y)))))⟩ :
              (x : C') × Path (k' x)) =
            ⟨c₁, path (k' c₁) ((f c₁).strategy (s (e c₁))) (c₂ c₁)⟩ := by
        intro y h
        obtain rfl : y = c₁ := e.injective h
        simp only [cast_eq]
        rw [path_strategy (f y) (s (e y)) (c₂ y)]
      exact (key (e.symm (e c₁)) (e.apply_symm_apply (e c₁))).symm
  | _, _, .dead _ _, _, _ => rfl

open Classical in
/-- **The game accepts the simulated prover at least as often as the live verdict holds.** -/
theorem expect_le {L : Game β} {g : Game α} (d : Sim pL pg L g) (s : Strategy L) :
    expect (ind pL) L s ≤ expect (ind pg) g (d.strategy s) := by
  rw [← prob_toReal, ← prob_toReal]
  exact ENNReal.toReal_mono (ne_top_of_le_ne_top ENNReal.one_ne_top (prob_le_one _ _ _)) (d.prob_le s)

end FlockSoundness.Game.Sim

namespace FlockArgument

open Verity Verity.Game FlockSoundness.Game

variable {α β : Type} {pL : β → Prop} {pg : α → Prop} {L : Game β} {g : Game α} {Wit Tp : Type}

open Classical in
/-- A play rejects with the probability its game does not accept. -/
theorem prPlay_reject (g : Game α) (σ : Strategy g) (accepts : α → Prop) :
    prPlay g σ (fun c => ¬ accepts (play g σ c)) = 1 - expect (ind accepts) g σ := by
  have h := expect_sub (fun _ => 1) (ind accepts) g σ
  rw [expect_const] at h
  rw [prPlay_out g σ fun a => ¬ accepts a, ← h]
  congr 1
  funext a
  unfold ind
  by_cases ha : accepts a <;> simp [ha]

/-- **An honest prover of a live session, with what completeness needs of it**: a strategy for each valid
witness and tape, of which the live verdict `pL` holds with probability at least `1 − δ`. -/
structure LiveProver (L : Game β) (pL : β → Prop) (Wit Tp : Type) (valid : Wit → Prop) (δ : ℝ) where
  prover : Wit → Tp → Strategy L
  accepted : ∀ w, valid w → ∀ x, 1 - δ ≤ expect (ind pL) L (prover w x)

open Classical in
/-- **Completeness of a game for the simulated honest prover.** The game rejects `d.strategy (P.prover w x)`
with probability at most `δ`, at every tape. -/
theorem LiveProver.complete {valid : Wit → Prop} {δ : ℝ} (P : LiveProver L pL Wit Tp valid δ)
    (d : Sim pL pg L g) :
    Security.Complete (fun (_ : Unit) w => valid w) (fun _ w x => d.strategy (P.prover w x)) id
      (fun σ c _ => play g σ c) (fun _ a => pg a)
      (fun _ w ev => ∀ x, prPlay g
          (d.strategy (P.prover w x)) (fun c => ev (x, c)) ≤ δ) := by
  intro _ w hw x
  refine le_of_eq_of_le (prPlay_reject g (d.strategy (P.prover w x)) pg) ?_
  have := (P.accepted w hw x).trans (d.expect_le (P.prover w x))
  linarith

/-- **The simulated honest prover's transcript is a reading of a view**, in law over the prover's tape, when
the honest live prover's is: at the game's coins `c`, if the live transcript on the live coins `d.coins c`
is `readL` of `view`, the game's transcript is `d.read c` of that. -/
theorem path_law_of_live [Fintype Tp] [Nonempty Tp] (d : Sim pL pg L g) (live : Tp → Strategy L) (c : Coins g)
    {V : Type} (view : PMF V) (readL : V → Path L)
    (h : (PMF.uniformOfFintype Tp).map (fun x => path L (live x) (d.coins c)) = view.map readL) :
    (PMF.uniformOfFintype Tp).map (fun x => path g (d.strategy (live x)) c) =
      view.map fun v => d.read c (readL v) := by
  have e : (fun x => path g (d.strategy (live x)) c) = d.read c ∘ fun x => path L (live x) (d.coins c) :=
    funext fun x => d.path_strategy (live x) c
  rw [e, ← PMF.map_comp, h, PMF.map_comp]
  rfl

/-! ## Core's run -/

open FlockSoundness FlockSoundness.Model FlockSoundness.Refine Verity.Flock.Argument

local notation "𝔽" => FlockLevel3.GF128

section Run

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
  {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
  {dec : ℕ → ByteArray → List Msg} {one : ℕ → Bool} {fin : Fin 2 → Array ByteArray → List Msg}
  {valid : Wit → Prop} {honest : Wit → Tp → Rounds.Reply Ask} {first : Rounds.Message} {δ : ℝ}

/-- **Completeness at Core's run**, at the verifier's first message `first`: on every valid witness and tape,
Core's run of the Flock rounds against the reply function `honest z x` ends with the verdict one with
probability at least `1 − δ` over the live coins. `first` holds the coin tree's root and key. At a `first`
after which no run is accepted this holds only with `δ ≥ 1` (`RunComplete.one_le_of_refused`), so it is a
statement about the first messages the verifier accepts. -/
def RunComplete (s : Setting) (valid : Wit → Prop) (honest : Wit → Tp → Rounds.Reply Ask) (first : Rounds.Message)
    (δ : ℝ) : Prop :=
  ∀ z, valid z → ∀ x, 1 - δ ≤ Claims.Pr (accepts s (honest z x) first)

open Classical in
/-- **At a first message the verifier refuses, completeness at the run is empty**: if no run at `first` is
accepted and some witness is valid, `δ ≥ 1`. -/
theorem RunComplete.one_le_of_refused (h : RunComplete s valid honest first δ)
    (hrefused : ∀ prover ω, ¬ accepts s prover first ω) {z : Wit} (hz : valid z) (x : Tp) : 1 ≤ δ := by
  have h0 : Claims.Pr (accepts s (honest z x) first) = 0 := by
    rw [Claims.Pr_congr (q := fun _ => False) fun ω => iff_false_intro (hrefused _ ω), Claims.Pr_false]
  have := h z hz x
  rw [h0] at this
  linarith

/-- **Completeness at Core's run of the profile `o`**: `RunComplete` with the profile a parameter. `RunComplete` is it at
the plain profile. -/
def RunCompleteWith (o : Ops) (s : Setting) (valid : Wit → Prop) (honest : Wit → Tp → Rounds.Reply Ask)
    (first : Rounds.Message) (δ : ℝ) : Prop :=
  ∀ z, valid z → ∀ x, 1 - δ ≤ Claims.Pr (acceptsWith o s (honest z x) first)

theorem runComplete_eq_with :
    RunComplete s valid honest first δ = RunCompleteWith Verity.Flock.Plain.ops s valid honest first δ := rfl

/-- **Completeness at the run of the profile `o` from the coins the honest prover is refused on.** If the run against
the honest replies is accepted at every live coin vector outside `refused`, and `refused` has probability at most `δ`,
the run is complete within `δ`. Every run counts: a refusal or an abort is a run that is not accepted. -/
theorem RunCompleteWith.of_refused {o : Ops} (refused : Live s → Prop) (hδ : Claims.Pr refused ≤ δ)
    (hacc : ∀ z, valid z → ∀ x ω, ¬ refused ω → acceptsWith o s (honest z x) first ω) :
    RunCompleteWith o s valid honest first δ := by
  intro z hz x
  have h := Claims.Pr_mono fun ω (hω : ¬ refused ω) => hacc z hz x ω hω
  have hsum : Claims.Pr refused + Claims.Pr (fun ω => ¬ refused ω) = 1 := by
    classical
    unfold Claims.Pr Claims.prUniform
    rw [← add_div, ← Nat.cast_add, Finset.card_filter_add_card_filter_not, Finset.card_univ]
    exact div_self (Nat.cast_ne_zero.2 Fintype.card_ne_zero)
  linarith

/-- **Completeness at the run from the coins the honest prover is refused on**: `RunCompleteWith.of_refused` at the
plain profile. -/
theorem RunComplete.of_refused (refused : Live s → Prop) (hδ : Claims.Pr refused ≤ δ)
    (hacc : ∀ z, valid z → ∀ x ω, ¬ refused ω → accepts s (honest z x) first ω) :
    RunComplete s valid honest first δ :=
  RunCompleteWith.of_refused (o := Verity.Flock.Plain.ops) refused hδ hacc

/-- **The honest prover of the live table** that a reply function complete at the run gives: its play of the
live table (`strategy`), of which the executable's verdict holds as often as the run is accepted. -/
noncomputable def RunComplete.liveProver (h : RunComplete s valid honest first δ) (dg : ByteArray → ByteArray)
    (w : Wire s.spec.mPts) (sc : Scope s t sch m k0 l₀ l₁ rest ext) (hread : RecordReads dg s w) :
    LiveProver (liveTable dg s.spec.mPts (rounds s).length) (Verified s t) Wit Tp valid δ where
  prover z x := strategy dg (honest z x) s w first
  accepted z hz x := by
    refine (h z hz x).trans ?_
    have hmono : Claims.Pr (accepts s (honest z x) first) ≤
        Claims.Pr fun ω => Verified s t (Draws.out _ _ (draws dg (honest z x) s w first) ω) :=
      Claims.Pr_mono fun ω hacc => accepts_verified dg w sc hread hacc
    rwa [Draws.pr_out, prob_toReal] at hmono

/-- **Completeness of the table game from completeness at Core's run.** The game rejects the strategy the
code refinement gives the honest reply function with probability at most `δ`, at every tape. -/
theorem complete_run (h : RunComplete s valid honest first δ) (dg : ByteArray → ByteArray)
    (w : Wire s.spec.mPts) (sc : Scope s t sch m k0 l₀ l₁ rest ext) (hleaf : Hm96 t)
    (htape : TapesDecode sc dec one fin)
    (hread : RecordReads dg s w) :
    Security.Complete (fun (_ : Unit) z => valid z)
      (fun _ z x => sc.strategy dg w hleaf htape (honest z x) first) id (fun σ c _ => play (sc.table.game H512 enc512 leaf512) σ c)
      (fun _ out => out.accepted = true)
      (fun _ z ev => ∀ x, prPlay (sc.table.game H512 enc512 leaf512)
          (sc.strategy dg w hleaf htape (honest z x) first) (fun c => ev (x, c)) ≤ δ) :=
  (h.liveProver dg w sc hread).complete _

end Run

end FlockArgument
