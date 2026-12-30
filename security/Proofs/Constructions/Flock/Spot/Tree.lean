module

public import Proofs.Constructions.Flock.Spot.Leaves
public import constructions.Spot.Instance

/-!
# SPOT over Flock at three stages and two leaves a run

`spot_flock_pair`: `spot_flock` at `Constructions.Spot.Tree.pair`, eight input gates under a binary tree and three
one-bit challenges, both children of the selected block proved by Flock in each run, with `Coverage` at 7 of 8,
`Refined`, `Tables`, `Ported` and `Few` the layout's. The layout is `Tree`'s, where every gate is an input and no
block is incorrect: harm needs a circuit with a computed gate.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security
open Constructions.Spot (Stage reference)

variable {Q Blind Wit : Type} {width : ℕ} {F : Q → Argued} {commit : Commitment Blind width}
  {eval : ∀ {n}, Unit → Bits n → Bool}

open Classical in
/-- **SPOT over Flock at three stages, two leaves a run: a COUNT against any prover.** With each statement's ports its
block's entry (`laid`), left: `Requests`, `Total` and `knows`; error: 7 of 8 per trial, `lost`, `twofold`, `β`. -/
theorem spot_flock_pair [Fintype Q] (witness : Ask "prover" Wit) (ss : List (Stage Ask "verifier" Wit))
    (three : ss.length = 3) (select : List Message → Option (List Message)) (widths : ℕ → ℕ) (turns : List Turn)
    (check : List Message → Bool) (n : ℕ) {g : Protocol (Local Ask) (Fin 1) Unit}
    (prepared : normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check) = g)
    (τ : Strategy) (d : Message) (msg : Bool → Message)
    (S : Statements F Constructions.Spot.Tree.blocks commit eval Bool)
    (laid : ∀ cs b, S.ports cs b = [Constructions.Spot.Tree.entry b])
    (total : S.Total Constructions.Spot.Tree.pair Constructions.Spot.Tree.coins)
    (requests : Requests Constructions.Spot.Tree.pair S Constructions.Spot.Tree.coins select d (fun cs => headMessages
      (stageKinds ss) (fun k => (cs.map msg)[k]?.getD []) (headReply g d τ (cs.map msg))) turns check)
    (reruns : ℕ) (positive : 1 ≤ reruns) (e : List Bool → List Bool → ℝ)
    (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns
      (leafProver g d τ ss turns msg S Constructions.Spot.Tree.pair cs b ω) ≤ e cs b) :
    let dz := Constructions.Spot.Tree.pair
    let x := S.extracted (leafProver g d τ ss turns msg S dz) reruns positive
    Counted dz x Constructions.Spot.Tree.table (reference (x.value dz) (trials id))
      Constructions.Spot.Tree.coins (fun bad => ∃ c, bad [c]) 7
      (fun u => wins g d τ turns (u.1.map msg) (leafCoins S dz u.1 u.2.1)) e :=
  spot_flock Constructions.Spot.Tree.coverage_pair Constructions.Spot.Tree.refined_pair witness ss select widths turns check n
    prepared τ d msg three.symm S total requests reruns positive
    (Constructions.Spot.Tree.tables_of _ laid Constructions.Spot.Tree.paths_pair) (Constructions.Spot.Tree.ported_of _ laid)
    (Constructions.Spot.reference_few _ _ _ _) e knows

end FlockArgument.Spot
