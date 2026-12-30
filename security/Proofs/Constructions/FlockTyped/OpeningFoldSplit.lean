import Proofs.Constructions.FlockTyped.OpeningSound

/-! Level l's lanes (`FoldProximity`) as two counts: the lanes fail to fold the word (`FoldsMiss`, mutual correlated
agreement), or a table near the word that the claim was off is put on it by the lane rounds (`LanesSum`, the
sumcheck), and the first from a count of the lane coins alone (`LanesFold`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-- **(c2a) FoldsMiss**, a `Prop` still to be proved, at each level l up to the last: the coins on which level l's lane
    coins fail to fold the level's word (`Folds`) number at most `bound l`. Rests on `LanesFold`, the lane coins'
    count, with the word and the weight fixed by the coins before the lanes (`before`, and the order of the front's
    messages); `Splits` with the lanes as the block. Strictly smaller than `FoldProximity`: no claim. -/
def FoldsMiss [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (bound : Nat → Nat) : Prop :=
  ∀ l ≤ lastIndex S.m, OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins (bound l)
    (fun _ => []) fun _ _ w₀ ws b _ c _ =>
      ¬ Folds packing ω S rad (wordAt w₀ ws l) l (weightAt ω low S b c l) (laneCoins S c l)

/-- **(c2b) LanesSum**, a `Prop` still to be proved, at each level l up to the last: the coins on which level l is
    entered doomed and some table near its word, folded, is on the claim after the lanes number at most `bound l`.
    Rests on the lane rounds' counting core (`rounds_sound`: a table's sum off the claim stays off but at two values
    of a round's coin) for each table near the word, the round messages fixed by the coins before them, and a bound
    on the tables near a word. Strictly smaller than `FoldProximity`: no fold of the word. -/
def LanesSum [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (bound : Nat → Nat) : Prop :=
  ∀ l ≤ lastIndex S.m, OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins (bound l)
    (fun _ => []) fun _ _ w₀ ws b r c o => Entered packing ω low S rad w₀ ws b r c o l ∧
      ∃ g, Near packing ω (levelOf S.m l) (rad l) (wordAt w₀ ws l) g ∧
        (claimLanes packing low S b r c o l).1 = (foldedAt (weightAt ω low S b c l) (laneCoins S c l) g).inner

/-- **(c2c) LanesFold**, of the lane coins alone, proved at the deployed field (`Deployed.lanesFold`): at each
    level l up to the last, for any word and weight, the choices of the level's lane coins in `lanes l` that fail to
    fold the word number at most `bound l`. The mutual correlated agreement of the level's code at its radius (`prCoin_fold_mca_le`,
    LigeritoMCA.lean:135; `mcaError_le_bchks25`, JohnsonMCA.lean:137). No run, no prover. -/
def LanesFold (S : Constraints) (rad : Nat → Nat) (lanes : Nat → List (List (Wide E))) (bound : Nat → Nat) : Prop :=
  ∀ l ≤ lastIndex S.m, ∀ (word : Nat → List Word) (W : Front E),
    hits (lanes l) (fun r => ¬ Folds packing ω S rad word l W r) ≤ bound l

/-- **FoldProximity from its two counts**: the lanes that leave a doomed level not doomed either fail to fold the word
    or put a near table on the claim. -/
theorem foldProximity_of [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (eMiss eSum : Nat → Nat)
    (miss : FoldsMiss lagrange skip pinned packing ω node leaf saltBits low S run before rad coins eMiss)
    (sum : LanesSum lagrange skip pinned packing ω node leaf saltBits low S run before rad coins eSum) :
    FoldProximity lagrange skip pinned packing ω node leaf saltBits low S run before rad coins
      fun l => eMiss l + eSum l := by
  intro l hl w c₀ fit₀ w₀ words
  refine (hits.split _ ?_).trans (Nat.add_le_add (miss l hl w c₀ fit₀ w₀ words) (sum l hl w c₀ fit₀ w₀ words))
  rintro rc ⟨c, ag, m, hm, o, bit, rows, entered, notDoomed⟩
  by_cases hf : Folds packing ω S rad (wordAt w₀ (fun l => words l (before w l c)) l) l
      (weightAt ω low S (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
        (c.rep w).opening l) (laneCoins S (c.rep w).opening l)
  · refine .inr ⟨c, ag, m, hm, o, bit, rows, entered, ?_⟩
    by_contra none
    simp only [not_exists, not_and] at none
    exact notDoomed ⟨hf, none⟩
  · exact .inl ⟨c, ag, m, hm, o, bit, rows, hf⟩

end Constructions.FlockTyped
