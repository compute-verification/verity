module

public import Proofs.Constructions.FlockTyped.OpeningOrder
public import Proofs.Constructions.FlockTyped.OpeningFoldSplit
public import Proofs.Constructions.FlockTyped.Counts.Blocks

/-! `FoldsMiss` at any prover's run of the conversation (`foldsMiss`): with level l's lane coins a block beside the rest
(`Splits`, `setLanes`), the word and the weight before the lanes are fixed by the rest (`OpeningOrder.lean`), so the
lane coins' count `LanesFold` bounds it, once a choice of the rest. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section lanes
variable {E : Type} [OfNat E 0]

/-- **Repetition coins with level l's lane coins q**: a level's below the last, the last level's at it. -/
def setLanes (S : Constraints) (l : Nat) (rc : RepetitionCoins E S) (q : List (Wide E)) : RepetitionCoins E S :=
  { rc with opening := if l < lastIndex S.m then
      { rc.opening with folds := rc.opening.folds.set l { foldCoinsAt rc.opening l with rounds := q } }
    else { rc.opening with rounds := q } }

theorem laneCoins_setLanes (S : Constraints) (l : Nat) (rc : RepetitionCoins E S) (q : List (Wide E))
    (fit : (setLanes S l rc q).opening.Fit S) : laneCoins S (setLanes S l rc q).opening l = q := by
  obtain ⟨-, ff, -⟩ := fit
  rw [length_schedule] at ff
  unfold laneCoins setLanes at *
  split_ifs at * with h
  · have : l < rc.opening.folds.length := by
      simp only [List.length_set] at ff; simp only [lastIndex, length_schedule] at h; omega
    simp [foldCoinsAt, List.getD_eq_getElem?_getD, this]
  · rfl

theorem setLanes_before (S : Constraints) (l : Nat) (rc : RepetitionCoins E S) (q : List (Wide E)) :
    let rc' := setLanes S l rc q
    rc'.zerocheck = rc.zerocheck ∧ rc'.lincheck = rc.lincheck ∧ rc'.ringSwitch = rc.ringSwitch ∧
      rc'.opening.point = rc.opening.point ∧ rc'.opening.batch = rc.opening.batch ∧
        rc'.opening.folds.take l = rc.opening.folds.take l := by
  unfold setLanes
  split_ifs
  · simp [List.take_set, List.set_eq_of_length_le (List.length_take_le l _)]
  · simp

end lanes

/-- An event's count is at most b if it is at most b wherever the event holds once. -/
theorem hits_le_of_one {Q : Type} (qs : List Q) (ev : Q → Prop) (b : Nat) (one : ∀ q ∈ qs, ev q → hits qs ev ≤ b) :
    hits qs ev ≤ b := by
  classical
  by_cases some : ∃ q ∈ qs, ev q
  · obtain ⟨q, hq, e⟩ := some
    exact one q hq e
  · rw [hits.zero _ fun q hq e => some ⟨q, hq, e⟩]
    exact Nat.zero_le _

section miss
variable {E Digest : Type} [Field E] [Extension E] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **FoldsMiss at any prover's run of the conversation**, its words the coins' before each level's cap: where
    the coins are, up to order, each choice of the rest joined to each of level l's lane coins (`split`), at most
    `bound l` lane coins failing to fold any word and weight (`few`, `LanesFold`) fail on at most that many times the
    choices of the rest. Hypotheses by kind. Checks on the draws: `fit`, `split`. A `Prop` still to be proved, or
    proved at the deployed field (`Deployed.lanesFold`): `few`. No assumption on the prover. -/
theorem foldsMiss (rad : Nat → Nat) (lanes : Nat → List (List (Wide E))) (bound : Nat → Nat)
    (outer : Nat → List (RepetitionCoins E (constraints s))) (coins : List (RepetitionCoins E (constraints s)))
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s))
    (split : ∀ l ≤ lastIndex (constraints s).m, Splits coins (outer l) (lanes l) (setLanes (constraints s) l))
    (few : LanesFold packing ω (constraints s) rad lanes bound) :
    FoldsMiss lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) rad coins
      fun l => (outer l).length * bound l := by
  intro l hl w c₀ fit₀ w₀ words
  refine hits_splits coins (outer l) (lanes l) (setLanes (constraints s) l) (split l hl) _ (bound l) fun p hp => ?_
  have fitq : ∀ q ∈ lanes l, (setLanes (constraints s) l p q).opening.Fit (constraints s) := fun q hq =>
    fit _ ((split l hl).mem_iff.mpr (List.mem_map.mpr ⟨(p, q), mem_pairs.mpr ⟨hp, hq⟩, rfl⟩))
  refine hits_le_of_one _ _ _ fun q₁ hq₁ ev₁ => ?_
  obtain ⟨c₁, ag₁, m₁, hm₁, -⟩ := ev₁
  let links : Fin (2 * (constraints s).regions.length) → Claim E E (constraints s) :=
    fun i => (link (constraints s) c₀.points i).lift
  refine (hits.mono_mem _ fun q hq ev => ?_).trans (few l hl
    (wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l - 1)))) l)
    (weightAt ω low (constraints s) (front lagrange skip pinned packing (constraints s) links (m₁.rep w) (c₁.rep w)).1
      (c₁.rep w).opening l))
  obtain ⟨c, ag, m, hm, -, -, -, miss⟩ := ev
  obtain ⟨pts, first, rep⟩ := agree_rep ag
  obtain ⟨pts₁, first₁, rep₁⟩ := agree_rep ag₁
  obtain ⟨z, li, r, pt, bt, fo⟩ := setLanes_before (constraints s) l p q
  obtain ⟨z₁, li₁, r₁, pt₁, bt₁, fo₁⟩ := setLanes_before (constraints s) l p q₁
  have P : c.points = c₁.points := pts.trans pts₁.symm
  have F : w = 1 → c.first = c₁.first := fun h => (first h).trans (first₁ h).symm
  have Ffit : w = 1 → c.first.opening.Fit (constraints s) := fun h => by rw [first h]; exact fit₀ h
  have hz : (c.rep w).zerocheck = (c₁.rep w).zerocheck := by rw [rep, rep₁, z, z₁]
  have hli : (c.rep w).lincheck = (c₁.rep w).lincheck := by rw [rep, rep₁, li, li₁]
  have hr : (c.rep w).ringSwitch = (c₁.rep w).ringSwitch := by rw [rep, rep₁, r, r₁]
  have hpt : (c.rep w).opening.point = (c₁.rep w).opening.point := by rw [rep, rep₁, pt, pt₁]
  have hbt : (c.rep w).opening.batch = (c₁.rep w).opening.batch := by rw [rep, rep₁, bt, bt₁]
  have hfo : (c.rep w).opening.folds.take l = (c₁.rep w).opening.folds.take l := by rw [rep, rep₁, fo, fo₁]
  have fc : (c.rep w).opening.Fit (constraints s) := by rw [rep]; exact fitq q hq
  have fc₁ : (c₁.rep w).opening.Fit (constraints s) := by rw [rep₁]; exact fitq q₁ hq₁
  have W := weight_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω low w l
    c c₁ links P F Ffit hz hli hr hpt hbt hfo m m₁ hm hm₁
  have wd : wordAt w₀ (fun l => words l (coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1)))) l =
      wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l - 1)))) l := by
    unfold wordAt
    split_ifs with h0
    · rfl
    · beta_reduce
      rw [word_coinsBefore coin numberBits _ w l (Nat.one_le_iff_ne_zero.mpr h0) c c₁
        (lanes_coinsBefore coin numberBits _ w l hl c c₁ P F Ffit fc fc₁ hz hli hr hpt hbt hfo)]
  have lc : laneCoins (constraints s) (c.rep w).opening l = q := by
    rw [rep]; exact laneCoins_setLanes _ l p q (fitq q hq)
  rw [wd, W, lc] at miss
  exact miss

end miss

end Constructions.FlockTyped
