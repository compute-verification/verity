import Proofs.Flock.Argument.Spot.Leaves
import constructions.Spot.Instance

/-!
# SPOT over Flock at three stages and two leaves a run

`spot_flock_pair`: `spot_flock` at `Spot.Tree.pair`, eight input gates under a binary tree, three one-bit challenges,
and both children of the block the first two select proved by Flock in each run. The layout's checks hold:
`Spot.Coverage` at 7 of 8, `Spot.Refined`, `Spot.Tables`, `Spot.Ported` and `Spot.Few`.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security

variable {Q Blind Wit : Type} {width : ℕ} {F : Q → Argued} {commit : Commitment Blind width}
  {eval : ∀ {n}, Unit → Bits n → Bool}

open Classical in
/-- **SPOT over Flock at three stages with two leaves a run: a COUNT against any prover of the composed graph.**
`spot_flock` at `Spot.Tree.pair`, whose last selection is both children of the block the first two challenges select,
with every statement's ports its block's entry. Coverage, refinement, the tables, the ports and the reference are the
layout's; what is left: `Requests` of `select`, the statements with `Total`, and the bound `e` on Flock's knowledge
error. Error terms: 7 of the 8 sequences of challenges for each trial, Flock's knowledge count (`lost`, two leaves a
sequence) and the collisions (`twofold` and `β`). -/
theorem spot_flock_pair [Fintype Q] (witness : Ask "prover" Wit) (ss : List (_root_.Spot.Stage Ask "verifier" Wit))
    (three : ss.length = 3) (select : List Message → Option (List Message)) (widths : ℕ → ℕ) (turns : List Turn)
    (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (_root_.Spot.spot witness ss select n fun _ => moves widths turns check)).graph = .ok g)
    (τ : Strategy) (d : Message) (msg : Bool → Message)
    (S : Statements F _root_.Spot.Tree.blocks commit eval Bool)
    (laid : ∀ cs b, S.ports cs b = [_root_.Spot.Tree.entry b])
    (total : S.Total _root_.Spot.Tree.pair _root_.Spot.Tree.coins)
    (requests : Requests _root_.Spot.Tree.pair S _root_.Spot.Tree.coins select d (fun cs => headMessages
      (stageKinds ss) (fun k => (cs.map msg)[k]?.getD []) (headReply g d τ (cs.map msg)) 0 0) turns check)
    (reruns : ℕ) (positive : 1 ≤ reruns) (e : List Bool → List Bool → ℝ)
    (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns
      (leafProver g d τ ss turns msg S _root_.Spot.Tree.pair cs b ω) ≤ e cs b) :
    let dz := _root_.Spot.Tree.pair
    let coins := _root_.Spot.Tree.coins
    let table : List Bool → List (Verity.Security.Entry _root_.Spot.Tree.D.Gate width) := _root_.Spot.Tree.table
    let x := S.extracted (leafProver g d τ ss turns msg S dz) reruns positive
    let ref := _root_.Spot.reference (x.value dz) (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    let accepted := fun u : List Bool × (Argued.Coins F × Argued.Seed F reruns) =>
      wins g d τ turns (u.1.map msg) (leafCoins S dz u.1 u.2.1)
    let runs := _root_.Spot.joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    let β := hits runs (_root_.Spot.Strays table (x.value dz) ref coins [])
    let lost := hits runs fun u => accepted u ∧ x.lost dz u
    let twofold := hits runs (x.twofold dz table)
    β * β ≤ (_root_.Spot.slots table coins []).length *
        ((_root_.Spot.slots table coins []).map (_root_.Spot.colliding (x.value dz) (trials id))).sum ∧
      hits runs (fun u => accepted u ∧ _root_.Spot.Unexplained dz _root_.Spot.Tree.blocks x table ref coins u.1) ≤
        lost + twofold + β ∧
      (¬(∃ c, _root_.Spot.bad table ref coins _root_.Spot.Tree.blocks eval [] [c]) ∨
        hits runs accepted ≤ 7 * (trials (id : Argued.Coins F × Argued.Seed F reruns → _)).length +
          lost + twofold + β) ∧
      lost ≤ ((_root_.Spot.runs coins).map fun cs => (((dz.selected cs).getD []).map fun b =>
        ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum :=
  spot_flock _root_.Spot.Tree.coverage_pair _root_.Spot.Tree.refined_pair witness ss select widths turns check n
    prepared τ d msg three.symm S total requests reruns positive
    (_root_.Spot.Tree.tables_of _ laid _root_.Spot.Tree.paths_pair) (_root_.Spot.Tree.ported_of _ laid)
    (_root_.Spot.reference_few _ _ _ _) e knows

end FlockArgument.Spot
