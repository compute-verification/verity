import Proofs.Flock.Soundness.Refine.LiveCompiled
import Proofs.Veil.Path
import security.Proofs.Argument
import evidence.Constructions.Flock.Statement

/-!
# The honest prover of a game, through the simulation of the live session

The tree's honest prover is a program that writes a live session: framed bytes each round, answered by the
round's coins, then the proof files. The games of this chain (`tableC`, `tableZC`) hold no bytes, and the
deployed simulation `Sim pL pg L g` (`Refine/Live.lean`) plays a game `g` against any prover of a live session
`L`: `d.strategy s`. The honest prover of a game is that strategy at the honest live prover. Soundness reads
the same simulation in the other direction (`Sim.prob_le` bounds every live prover by a game prover).

* `Sim.coins`, `Sim.read`, `Sim.path_strategy`: **what the simulated prover sends is a reading of what the
  live prover sends.** At the game's coins `c`, the simulated prover's path is `d.read c` of the live prover's
  path on the live coins `d.coins c`. The reading is fixed by the simulation and the coins: it reads no
  witness and no prover.
* `Sim.expect_le`: the game accepts the simulated prover at least as often as the live verdict holds.
* `complete_of_live`: `Verity.Security.Complete` of the game for the simulated honest prover, within `δ` at
  every tape, when the live verdict holds of the honest live prover with probability at least `1 − δ`.
* `path_law_of_live`: if the honest live prover's transcript is, in law over its tape, a reading of a view,
  so is the simulated prover's, by the composed reading. This is the premise `hreal` of `shvzk_of_views`.
* `tableSim`, `complete_table`: the plain table `tableC` at the deployed simulation `simTable`, for the
  table's own relation, its block R1CS (`Model.Statement.Satisfies`).
* `Filled`, `complete_table_statement`: the same for the statement the running verifier checks,
  `Table.statement` (`evidence/Constructions/Flock/Statement.lean`), pulled back along a fill
  (`Security.Complete.pullback`). `Placed` with `RowsOpen` (`Executable.lean`) reads a witness of the
  executable's statement off a witness of the table's, which knowledge soundness needs. Completeness needs the
  converse, and it is no reading: SHA-512, HM96 and the padding are rows of the table and no gates of the
  executable's circuit, so the table's witness is generated from the trace and the blinds by computing those
  rows. `Filled` is that generation and stays a hypothesis: the tree proves the lowering in the direction of
  `Placed` only.

What else stays a hypothesis is about the live session alone: the simulation's `Decodes`, which soundness at
the code shares, and the honest live prover's acceptance probability.
-/

set_option autoImplicit false

namespace FlockSoundness.Game.Sim

open Verity Verity.Game FlockChain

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
  | L, _, .dead _ _, _ => Coins.arb L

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

namespace FlockChain

open Verity Verity.Game FlockSoundness.Game

variable {α β : Type} {pL : β → Prop} {pg : α → Prop} {L : Game β} {g : Game α} {Wit Tp : Type}

open Classical in
/-- A play rejects with the probability its game does not accept. -/
theorem mean_reject (g : Game α) (σ : Strategy g) (accepts : α → Prop) :
    mean (fun t : Tape g σ => ind (fun c => ¬ accepts (play g σ c)) (embed g σ t)) =
      1 - expect (ind accepts) g σ := by
  rw [expect_eq_mean]
  unfold mean
  rw [eq_sub_iff_add_eq, ← add_div, ← Finset.sum_add_distrib]
  have h : ∀ t : Tape g σ, ind (fun c => ¬ accepts (play g σ c)) (embed g σ t) +
      ind accepts (Tape.out g σ t) = 1 := by
    intro t
    simp only [ind, play_embed]
    by_cases ha : accepts (Tape.out g σ t) <;> simp [ha]
  simp only [h, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  exact div_self (Nat.cast_ne_zero.2 Fintype.card_ne_zero)

open Classical in
/-- **Completeness of a game for the simulated honest prover.** `live w x` is the honest prover of the live
session on the witness `w` and its tape `x`. If the live verdict holds of it with probability at least
`1 − δ`, the game rejects the simulated prover `d.strategy (live w x)` with probability at most `δ`, at
every tape. -/
theorem complete_of_live (d : Sim pL pg L g) (rel : Wit → Prop) (live : Wit → Tp → Strategy L) (δ : ℝ)
    (hlive : ∀ w, rel w → ∀ x, 1 - δ ≤ expect (ind pL) L (live w x)) :
    Security.Complete (fun (_ : Unit) w => rel w) (fun _ w x => d.strategy (live w x)) id
      (fun σ c _ => play g σ c) (fun _ a => pg a)
      (fun _ w ev => ∀ x, mean (fun t : Tape g (d.strategy (live w x)) =>
        ind ev (x, embed g (d.strategy (live w x)) t)) ≤ δ) := by
  intro _ w hw x
  refine le_of_eq_of_le (mean_reject g (d.strategy (live w x)) pg) ?_
  have := (hlive w hw x).trans (d.expect_le (live w x))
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

/-! ## The plain table -/

open FlockSoundness FlockSoundness.Model FlockSoundness.Refine

local notation "𝔽" => FlockLevel3.GF128

variable {K D : Type} [Field K] [Fintype K] [DecidableEq K] [Nonempty D]

section Table

variable (A : Arith 𝔽 K) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D) (S : Statement)
  (sch : Accounting.Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (pL : LiveOut mPts → Prop)
  (opn : Array ByteArray → Opens 𝔽 D) (dg : ByteArray → ByteArray) (dec : ℕ → ByteArray → List Msg)
  (one : ℕ → Bool) (fin : Fin 2 → Array ByteArray → List Msg) (capOf : ByteArray → Cap D) (N : ℕ)
  (hdec : Decodes (tableOut H E) pL (·.accepted = true) opn dec one fin capOf
    (fun pts (r : Fin 2) => repC (D := D) A r.val S sch hm (extraClaims S ptLocal mPts pts)))

/-- **The simulation of one table's live session by its compiled game** (`simTable` at `tableC`). -/
noncomputable def tableSim :
    Sim pL (fun o : OutC 𝔽 D => o.accepted = true) (liveTable dg mPts N) (tableC A H E S sch hm ptLocal mPts) :=
  simTable (tableOut H E) pL (·.accepted = true) opn dg dec one fin capOf N
    (fun pts (r : Fin 2) => repC (D := D) A r.val S sch hm (extraClaims S ptLocal mPts pts))
    (fun _ _ => allInh_repC A _ S sch hm _) hdec

/-- **Completeness of one plain Flock table** for the simulated honest prover: on a witness `z` satisfying
the table's statement, the game rejects `(tableSim …).strategy (live z x)` with probability at most `δ` at
every tape `x`, when the code's verdict `pL` holds of the honest live prover with probability at least
`1 − δ`. -/
theorem complete_table {Tp : Type} (live : Witness S.m → Tp → Strategy (liveTable dg mPts N)) (δ : ℝ)
    (hlive : ∀ z, S.Satisfies z → ∀ x, 1 - δ ≤ expect (ind pL) (liveTable dg mPts N) (live z x)) :
    Security.Complete (fun (_ : Unit) z => S.Satisfies z)
      (fun _ z x => (tableSim A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec).strategy (live z x))
      id (fun σ c _ => play (tableC A H E S sch hm ptLocal mPts) σ c) (fun _ out => out.accepted = true)
      (fun _ z ev => ∀ x, mean (fun t : Tape (tableC A H E S sch hm ptLocal mPts)
          ((tableSim A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec).strategy (live z x)) =>
        ind ev (x, embed _ _ t)) ≤ δ) :=
  complete_of_live _ _ live δ hlive

open Verity.Flock.Argument

/-- **The table's statement is filled from the executable's**: every witness of `t.statement l` gives a witness
satisfying `S`. -/
structure Filled (t : Table) (l : Security.Ports t.circuit.Gate 1024) where
  fill : (t.statement l).Witness → Witness S.m
  satisfies : ∀ w, (t.statement l).Holds Op.eval w → S.Satisfies (fill w)

/-- **Completeness of one plain Flock table for the executable's statement.** On a witness `w` of
`t.statement l`, the game rejects the simulated honest prover on the filled witness with probability at most
`δ`, at every tape. -/
theorem complete_table_statement {Tp : Type} (live : Witness S.m → Tp → Strategy (liveTable dg mPts N)) (δ : ℝ)
    (hlive : ∀ z, S.Satisfies z → ∀ x, 1 - δ ≤ expect (ind pL) (liveTable dg mPts N) (live z x))
    {t : Table} {l : Security.Ports t.circuit.Gate 1024} (F : Filled S t l) :
    Security.Complete (fun (_ : Unit) w => (t.statement l).Holds Op.eval w)
      (fun _ w x => (tableSim A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec).strategy
        (live (F.fill w) x))
      id (fun σ c _ => play (tableC A H E S sch hm ptLocal mPts) σ c) (fun _ out => out.accepted = true)
      (fun _ w ev => ∀ x, mean (fun t : Tape (tableC A H E S sch hm ptLocal mPts)
          ((tableSim A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec).strategy
            (live (F.fill w) x)) =>
        ind ev (x, embed _ _ t)) ≤ δ) :=
  (complete_table A H E S sch hm ptLocal mPts pL opn dg dec one fin capOf N hdec live δ hlive).pullback
    (fun _ => F.fill) fun _ => F.satisfies

end Table

end FlockChain
