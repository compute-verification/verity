module

public import Proofs.Core.Game.Tapes
public import Proofs.Core.Game.StatClose
public import security.Definitions.Argument

/-!
# What the verifier sees of a play

`path g s c` is everything the verifier sees when the strategy `s` plays `g` on the coins `c`. `shvzk_of_views` gives
special honest-verifier zero knowledge of a game from a simulated view that reads no witness.
-/

@[expose] public section

namespace FlockArgument

open Verity Verity.Game
open scoped ENNReal

variable {α : Type}

/-- Every message and every coin from the root of a game to an output. -/
def Path : Game α → Type
  | .ret _ => Unit
  | .send M k => (m : M) × Path (k m)
  | @Game.coin _ C _ _ k => (c : C) × Path (k c)

/-- The path of a strategy on coins. -/
def path : (g : Game α) → Strategy g → Coins g → Path g
  | .ret _, _, _ => ()
  | .send _ k, s, c => ⟨s.1, path (k s.1) s.2 (c s.1)⟩
  | @Game.coin _ C _ _ k, s, c =>
    let c' : C × ((x : C) → Coins (k x)) := c
    ⟨c'.1, path (k c'.1) (s c'.1) (c'.2 c'.1)⟩

variable {Wit Tp : Type}

/-- If, at each coin vector fixed before the first message, the honest path's distribution is a reading of a real view
within `η` of a simulated view that reads no witness, the game is special honest-verifier zero knowledge within `η`. -/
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
  refine ⟨_, heff, fun u w hw => ?_⟩
  obtain ⟨_, c⟩ := u
  show StatClose η ((PMF.uniformOfFintype Tp).map fun ρ => path g (honest w ρ) (coins c)) ((sim c).map (read c))
  rw [hreal c w hw]
  exact (hclose c w hw).map _

end FlockArgument
