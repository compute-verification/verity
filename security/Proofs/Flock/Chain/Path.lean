import Proofs.Flock.Chain.Coins
import Proofs.Core.Game.StatClose
import security.Definitions.Argument

/-!
# What the verifier sees of a play, and zero knowledge of a game from a view model

`FlockChain.play` gives a play's output. Special honest-verifier zero knowledge is about everything the verifier sees,
so its transcript is the play's whole path.

* `Path g`: **the verifier's observations**, every message and every coin from the root of `g` to an output.
  `path g s c` is the path of the strategy `s` on the coins `c`, and its output is the play's (`out_path`).
* `shvzk_of_views`: `Verity.Security.SHVZK` of a game for an honest prover `honest : Wit → Tp → Strategy g` over a
  uniform tape, with transcript `path`, from a view model at each of the honest verifier's coin vectors `Cv`: the law
  of the honest transcript is a reading (`read`) of the model's real view (`hreal`), and the model's real view is
  `StatClose η` to a simulated one that reads no witness (`hclose`). The simulator is the reading of the simulated view; the
  closeness is `η`. `Coins g` itself holds coins after every message, so a member that reads the prover's messages is
  a verifier that chooses its coins: `Cv` and `coins : Cv → Coins g` name the coin vectors fixed in advance.
* `HonestProver`: an honest prover of a game with what completeness needs of it, and `HonestProver.complete`,
  `Verity.Security.Complete` within the probability that a play's coins are refused.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game
open scoped ENNReal

variable {α : Type}

/-- **What the verifier sees of a play**: every message and every coin on its path. -/
def Path : Game α → Type
  | .ret _ => Unit
  | .send M k => (m : M) × Path (k m)
  | @Game.coin _ C _ _ k => (c : C) × Path (k c)

/-- **The path of a strategy on coins.** -/
def path : (g : Game α) → Strategy g → Coins g → Path g
  | .ret _, _, _ => ()
  | .send _ k, s, c => ⟨s.1, path (k s.1) s.2 (c s.1)⟩
  | @Game.coin _ C _ _ k, s, c =>
    let c' : C × ((x : C) → Coins (k x)) := c
    ⟨c'.1, path (k c'.1) (s c'.1) (c'.2 c'.1)⟩

/-- The output a path ends at. -/
def Path.out : (g : Game α) → Path g → α
  | .ret a, _ => a
  | .send _ k, p => Path.out (k p.1) p.2
  | @Game.coin _ _ _ _ k, p => Path.out (k p.1) p.2

/-- **A path's output is the play's.** -/
theorem out_path : ∀ (g : Game α) (s : Strategy g) (c : Coins g), Path.out g (path g s c) = play g s c
  | .ret _, _, _ => rfl
  | .send _ k, s, c => out_path (k s.1) s.2 (c s.1)
  | @Game.coin _ C _ _ k, s, c =>
    let c' : C × ((x : C) → Coins (k x)) := c
    out_path (k c'.1) (s c'.1) (c'.2 c'.1)

variable {Wit Tp : Type}

/-- **Special honest-verifier zero knowledge of a game from a view model.** The honest verifier's coin vectors are
`Cv`, fixed before the prover's first message, and `coins` reads one as the game's coins whatever the prover sends. At
each coin vector the model gives a real view on each witness and a simulated view that reads none. If the honest
transcript's law is a reading of the real view and the real view is within `η` of the simulated one, the game is SHVZK
within `η`: the simulator, given the coin vector, reads the simulated view. -/
theorem shvzk_of_views [Fintype Tp] [Nonempty Tp] (g : Game α) (rel : Wit → Prop)
    (honest : Wit → Tp → Strategy g) {Cv : Type} (coins : Cv → Coins g) {V : Cv → Type}
    (real : ∀ c, Wit → PMF (V c)) (sim : ∀ c, PMF (V c)) (read : ∀ c, V c → Path g) (η : ℝ≥0∞)
    (hreal : ∀ c w, rel w →
      (PMF.uniformOfFintype Tp).map (fun x => path g (honest w x) (coins c)) = (real c w).map (read c))
    (hclose : ∀ c w, rel w → StatClose η (real c w) (sim c))
    (efficient : (Unit × Cv → PMF (Path g)) → Prop) (heff : efficient fun xc => (sim xc.2).map (read xc.2)) :
    Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => rel w) (fun _ w x => honest w x) coins
      (fun σ c _ => path g σ c) (PMF.uniformOfFintype Tp) efficient (StatClose η) := by
  intro _
  refine ⟨_, heff, fun r => ?_⟩
  obtain ⟨⟨⟨x, w⟩, hw⟩, c⟩ := r
  show StatClose η ((PMF.uniformOfFintype Tp).map fun ρ => path g (honest w ρ) (coins c))
    ((PMF.pure ((), c)).bind fun xc => (sim xc.2).map (read xc.2))
  rw [PMF.pure_bind, hreal c w hw]
  exact (hclose c w hw).map _

open Classical in
/-- **An honest prover of a game, with what completeness needs of it**: a strategy for each valid witness and tape; the
coin vectors it does not refuse (`admitted`); it is accepted on every one of them; and a play's coins are refused with
probability at most `η`, at every witness and tape. -/
structure HonestProver (g : Game α) (Wit Tp : Type) (valid : Wit → Prop) (accepts : α → Prop) (η : ℝ) where
  prover : Wit → Tp → Strategy g
  admitted : Coins g → Prop
  accepted : ∀ w, valid w → ∀ x c, admitted c → accepts (play g (prover w x) c)
  refused : ∀ w, valid w → ∀ x,
    mean (fun t : Tape g (prover w x) => ind (fun c => ¬ admitted c) (embed g (prover w x) t)) ≤ η

open Classical in
/-- **An honest prover is complete**: the verifier rejects with probability at most `η`, at every tape of the prover. -/
theorem HonestProver.complete {g : Game α} {valid : Wit → Prop} {accepts : α → Prop} {η : ℝ}
    (H : HonestProver g Wit Tp valid accepts η) :
    Security.Complete (fun (_ : Unit) w => valid w) (fun _ w x => H.prover w x) id (fun σ c _ => play g σ c)
      (fun _ a => accepts a)
      (fun _ w ev => ∀ x, mean (fun t : Tape g (H.prover w x) => ind ev (x, embed g (H.prover w x) t)) ≤ η) := by
  intro _ w hw x
  refine (mean_le fun t => ind_le_ind fun hrej hf => hrej ?_).trans (H.refused w hw x)
  exact H.accepted w hw x _ hf

end FlockChain
