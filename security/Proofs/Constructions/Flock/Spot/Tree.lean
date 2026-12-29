import Proofs.Constructions.Flock.Spot.Leaves
import constructions.Spot.Instance

/-!
# SPOT over Flock at three stages and two leaves a run

`spot_flock_pair`: `spot_flock` at `Constructions.Spot.Tree.pair`, eight input gates under a binary tree and three
one-bit challenges, both children of the selected block proved by Flock in each run, with `Coverage` at 7 of 8,
`Refined`, `Tables`, `Ported` and `Few` the layout's. The layout is `Tree`'s, where every gate is an input and no
block is incorrect: harm needs a circuit with a computed gate.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security

variable {Q Blind Wit : Type} {width : ℕ} {F : Q → Argued} {commit : Commitment Blind width}
  {eval : ∀ {n}, Unit → Bits n → Bool}

open Classical in
/-- **SPOT over Flock at three stages, two leaves a run: a COUNT against any prover.** With each statement's ports its
block's entry (`laid`), left: `Requests`, `Total` and `knows`; error: 7 of 8 per trial, `lost`, `twofold`, `β`. -/
theorem spot_flock_pair [Fintype Q] (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (three : ss.length = 3) (select : List Message → Option (List Message)) (widths : ℕ → ℕ) (turns : List Turn)
    (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).graph = .ok g)
    (τ : Strategy) (d : Message) (msg : Bool → Message)
    (S : Statements F Constructions.Spot.Tree.blocks commit eval Bool)
    (laid : ∀ cs b, S.ports cs b = [Constructions.Spot.Tree.entry b])
    (total : S.Total Constructions.Spot.Tree.pair Constructions.Spot.Tree.coins)
    (requests : Requests Constructions.Spot.Tree.pair S Constructions.Spot.Tree.coins select d (fun cs => headMessages
      (stageKinds ss) (fun k => (cs.map msg)[k]?.getD []) (headReply g d τ (cs.map msg)) 0 0) turns check)
    (reruns : ℕ) (positive : 1 ≤ reruns) (e : List Bool → List Bool → ℝ)
    (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns
      (leafProver g d τ ss turns msg S Constructions.Spot.Tree.pair cs b ω) ≤ e cs b) :
    let dz := Constructions.Spot.Tree.pair
    let coins := Constructions.Spot.Tree.coins
    let table : List Bool → List (Verity.Security.Entry Constructions.Spot.Tree.D.Gate width) := Constructions.Spot.Tree.table
    let x := S.extracted (leafProver g d τ ss turns msg S dz) reruns positive
    let ref := Constructions.Spot.reference (x.value dz) (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    let accepted := fun u : List Bool × (Argued.Coins F × Argued.Seed F reruns) =>
      wins g d τ turns (u.1.map msg) (leafCoins S dz u.1 u.2.1)
    let runs := Constructions.Spot.joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    let β := hits runs (Constructions.Spot.Strays table (x.value dz) ref coins [])
    let lost := hits runs fun u => accepted u ∧ x.lost dz u
    let twofold := hits runs (x.twofold dz table)
    β * β ≤ (Constructions.Spot.slots table coins []).length *
        ((Constructions.Spot.slots table coins []).map (Constructions.Spot.colliding (x.value dz) (trials id))).sum ∧
      hits runs (fun u => accepted u ∧ Constructions.Spot.Unexplained dz Constructions.Spot.Tree.blocks x table ref coins u.1) ≤
        lost + twofold + β ∧
      (¬(∃ c, Constructions.Spot.bad table ref coins Constructions.Spot.Tree.blocks eval [] [c]) ∨
        hits runs accepted ≤ 7 * (trials (id : Argued.Coins F × Argued.Seed F reruns → _)).length +
          lost + twofold + β) ∧
      lost ≤ ((Constructions.Common.vectors coins).map fun cs => (((dz.selected cs).getD []).map fun b =>
        ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum :=
  spot_flock Constructions.Spot.Tree.coverage_pair Constructions.Spot.Tree.refined_pair witness ss select widths turns check n
    prepared τ d msg three.symm S total requests reruns positive
    (Constructions.Spot.Tree.tables_of _ laid Constructions.Spot.Tree.paths_pair) (Constructions.Spot.Tree.ported_of _ laid)
    (Constructions.Spot.reference_few _ _ _ _) e knows

end FlockArgument.Spot
