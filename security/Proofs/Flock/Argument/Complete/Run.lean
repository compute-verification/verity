import Proofs.Flock.Soundness.Refine.LiveCompiled
import Proofs.Flock.Argument.Table.Path
import Proofs.Flock.Argument.Run.Sound

/-!
# The honest prover of a game, through the simulation of the live session

The deployed simulation `Sim` turns any prover of a live session into a prover of a game. What it sends is a reading of
what the live prover sends (`path_strategy`), and it is accepted at least as often (`expect_le`). `RunComplete` is
completeness at Core's run, and `RunComplete.liveProver` the honest live prover it gives.
-/

namespace FlockSoundness.Game.Sim

open Verity Verity.Game FlockArgument

variable {α β : Type} {pL : β → Prop} {pg : α → Prop}

/-- The live coins a simulation reads the game's coins as, after every live message; arbitrary where no live run is
accepted. -/
noncomputable def coins : {L : Game β} → {g : Game α} → Sim pL pg L g → Coins g → Coins L
  | _, _, .ret _, _ => ()
  | _, _, .model m d, c => d.coins (c m)
  | _, _, .live f, c => fun m => (f m).coins c
  | _, _, @Sim.coin _ _ _ _ C C' _ _ _ _ k k' e f, c =>
    let c' : C' × ((x : C') → Coins (k' x)) := c
    ((e c'.1, fun x => cast (congrArg (fun y => Coins (k y)) (e.apply_symm_apply x))
      ((f (e.symm x)).coins (c'.2 (e.symm x)))) : C × ((x : C) → Coins (k x)))
  | L, _, .dead _ _, _ => Classical.arbitrary (Coins L)

/-- The simulation's reading of a live path at the game's coins: the path of the game it answers. Where no live run is
accepted it is the path of the simulation's fixed strategy. -/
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

/-- The simulated prover's path is the reading of the live prover's path. The reading depends on neither the witness nor
the prover. -/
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
/-- The game accepts the simulated prover at least as often as the live verdict holds. -/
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

/-- An honest prover of a live session: a strategy for each valid witness and tape, of which the live verdict `pL` holds
with probability at least `1 − δ`. -/
structure LiveProver (L : Game β) (pL : β → Prop) (Wit Tp : Type) (valid : Wit → Prop) (δ : ℝ) where
  prover : Wit → Tp → Strategy L
  accepted : ∀ w, valid w → ∀ x, 1 - δ ≤ expect (ind pL) L (prover w x)

open Classical in
/-- The game rejects the simulated honest prover with probability at most `δ`, at every tape. -/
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

/-- If the honest live prover's transcript is, in distribution over its tape, a reading of a view, so is the simulated
prover's. -/
theorem path_law_of_live [Fintype Tp] [Nonempty Tp] (d : Sim pL pg L g) (live : Tp → Strategy L) (c : Coins g)
    {V : Type} (view : PMF V) (readL : V → Path L)
    (h : (PMF.uniformOfFintype Tp).map (fun x => path L (live x) (d.coins c)) = view.map readL) :
    (PMF.uniformOfFintype Tp).map (fun x => path g (d.strategy (live x)) c) =
      view.map fun v => d.read c (readL v) := by
  have e : (fun x => path g (d.strategy (live x)) c) = d.read c ∘ fun x => path L (live x) (d.coins c) :=
    funext fun x => d.path_strategy (live x) c
  rw [e, ← PMF.map_comp, h, PMF.map_comp]
  rfl

open FlockSoundness FlockSoundness.Model FlockSoundness.Refine Verity.Flock.Argument

local notation "𝔽" => FlockLevel3.GF128

section Run

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
  {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
  {dec : ℕ → ByteArray → List Msg} {one : ℕ → Bool} {fin : Fin 2 → Array ByteArray → List Msg}
  {valid : Wit → Prop} {honest : Wit → Tp → Rounds.Reply Ask} {first : Rounds.Message} {δ : ℝ}

/-- Completeness at Core's run, at the verifier's first message `first`: on every valid witness and tape, the run
against the honest replies ends with the verdict one with probability at least `1 − δ` over the live coins. -/
def RunComplete (s : Setting) (valid : Wit → Prop) (honest : Wit → Tp → Rounds.Reply Ask) (first : Rounds.Message)
    (δ : ℝ) : Prop :=
  ∀ z, valid z → ∀ x, 1 - δ ≤ Claims.Pr (accepts s (honest z x) first)

/-- `RunComplete` at the profile `o`. -/
def RunCompleteWith (o : Ops) (s : Setting) (valid : Wit → Prop) (honest : Wit → Tp → Rounds.Reply Ask)
    (first : Rounds.Message) (δ : ℝ) : Prop :=
  ∀ z, valid z → ∀ x, 1 - δ ≤ Claims.Pr (acceptsWith o s (honest z x) first)

/-- If the run against the honest replies is accepted at every live coin vector outside `refused`, and `refused` has
probability at most `δ`, the run is complete within `δ`. -/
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

/-- `RunCompleteWith.of_refused` at Flock. -/
theorem RunComplete.of_refused (refused : Live s → Prop) (hδ : Claims.Pr refused ≤ δ)
    (hacc : ∀ z, valid z → ∀ x ω, ¬ refused ω → accepts s (honest z x) first ω) :
    RunComplete s valid honest first δ :=
  RunCompleteWith.of_refused (o := Verity.Flock.Plain.ops) refused hδ hacc

/-- The honest prover of the live table that a reply function complete at the run gives. -/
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

end Run

end FlockArgument
