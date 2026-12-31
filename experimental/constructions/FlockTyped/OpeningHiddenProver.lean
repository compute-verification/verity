module

public import constructions.FlockTyped.OpeningHidden

/-! Masked Flock's opening, the prover's side. Level 0 is committed hidden (`hiddenCommit`). Its lane rounds are
Flock's but for the message after the last coin; after that coin the prover sends its pair's sums against the weight,
then at the pair's coins blinds the folded word, W* = W + ρ₀·R + ρ₁·R', and sends W*'s claim T' and the padding's
combination. From the split W* on, every level is Flock's (`levelsFrom`, `lastLevel`) in the clear: level 0's lane
rounds are done, so its coins hand the shared levels none. The numbers sent before T' get their pads from the inner
argument's side. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

section prover
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]

/-- The padding's combination at the lanes' coins and the pair's: coefficient i is Σ_l eq(coins, l)·μ_l,i plus the
    pair's coefficients at their coins. -/
def Blinds.padding (bl : Blinds E) (lv : Level) (rep : Nat) (coins : List (Wide E)) (ρ : Wide E × Wide E) :
    List (Wide E) :=
  (List.range lv.tPad).map fun i => (List.range (2 ^ lv.lanes)).foldl (fun acc l => acc + eqList coins l * bl.pad l i)
    (ρ.1 * bl.pad (2 ^ lv.lanes + 2 * rep) i + ρ.2 * bl.pad (2 ^ lv.lanes + 2 * rep + 1) i)

/-- Extra lane e as a word of K, column by column. -/
def Blinds.word (bl : Blinds E) (e : Nat) : Nat → Wide E := fun c => Wide.ofE (bl.extra e c)

/-- **Masked level 0's lane rounds and hand-over**, of repetition `rep`: Flock's lane rounds without the message after
    the last coin; the pair's sums against the weight; the blinded word, its claim and the padding's combination at
    the pair's coins; and the blinded word, split, the next level's table. -/
def hiddenRounds (lv : Level) (bl : Blinds E) (rep : Nat) (f : Front E) (coins : List (Wide E)) (ρ : Wide E × Wide E) :
    Front E × List (Said E) × HandOver E E :=
  let (f, ms) := f.rounds false coins.dropLast
  let f := (f.halve (coins.getLastD 0)).tabled
  let sum := fun e => ({ f with word := bl.word e } : Front E).inner
  let blinded : Front E := { f with word := fun c => f.word c + bl.word (2 * rep) c * ρ.1 + bl.word (2 * rep + 1) c * ρ.2 }
  let blinded := blinded.tabled
  (blinded.split.tabled, ms, ⟨sum (2 * rep), sum (2 * rep + 1), blinded.inner, bl.padding lv rep coins ρ⟩)

omit [Inv E] in
theorem hiddenRounds_eq (lv : Level) (bl : Blinds E) (rep : Nat) (f : Front E) (coins : List (Wide E))
    (ρ : Wide E × Wide E) : hiddenRounds lv bl rep f coins ρ =
      let r := f.rounds false coins.dropLast
      let f := r.1.halve (coins.getLastD 0)
      let sum := fun e => ({ f with word := bl.word e } : Front E).inner
      let blinded : Front E :=
        { f with word := fun c => f.word c + bl.word (2 * rep) c * ρ.1 + bl.word (2 * rep + 1) c * ρ.2 }
      (blinded.split, r.2, ⟨sum (2 * rep), sum (2 * rep + 1), blinded.inner, bl.padding lv rep coins ρ⟩) := by
  simp only [hiddenRounds, Front.tabled_eq]

variable (ω : Nat → E) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (low : E → Nat) (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

/-- **Masked Flock's opening** of repetition `rep`, from what the hidden commitment keeps, `cm`: level 0's front, its
    lane rounds and hand-over, then Flock's levels from the split blinded word, level 0's lane coins spent, and Flock's
    last level. Its first component is the openings. -/
def hiddenOpening (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E) (rep : Nat)
    (b : Batched E E S) (k : HiddenCoins E) : Openings Digest × HiddenResponse Digest E E :=
  let sch := hiddenSchedule S.m
  let lv := sch.getD 0 noLevel
  let table := memo (2 ^ (S.m - 7)) (packed pack w)
  let (f₀, value) := firstFront S table.fn b k.opening
  let (f, ms, h) := hiddenRounds lv bl rep f₀ k.opening.lanes0 k.pair
  let spent := k.opening.folds.modifyHead fun fc => { fc with rounds := [] }
  let (f', cm, folds, os) := levelsFrom ω node leaf low saltBits unpack sch w.tape f cm spent
  let (last, word, o) := lastLevel ω low sch f' cm k.opening
  (os ++ [o], ⟨value, f₀.message, ms, h, f.message, folds, last, word⟩)

theorem hiddenOpening_eq (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E) (rep : Nat)
    (b : Batched E E S) (k : HiddenCoins E) : hiddenOpening ω node leaf low saltBits pack unpack S w cm bl rep b k =
      let sch := hiddenSchedule S.m
      let lv := sch.getD 0 noLevel
      let start := firstFront S (packed pack w) b k.opening
      let r := hiddenRounds lv bl rep start.1 k.opening.lanes0 k.pair
      let spent := k.opening.folds.modifyHead fun fc => { fc with rounds := [] }
      let x := levelsFrom ω node leaf low saltBits unpack sch w.tape r.1 cm spent
      let l := lastLevel ω low sch x.1 x.2.1 k.opening
      (x.2.2.2 ++ [l.2.2],
        ⟨start.2, start.1.message, r.2.1, r.2.2, r.1.message, x.2.2.1, l.1, l.2.1⟩) := by
  simp only [hiddenOpening, memo_fn]

end prover

/-! ## The law -/
section law
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  [Inhabited Digest] [DecidableEq Digest] (ω : Nat → E) (c : E) (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat) (pack : Word → E) (unpack : E → Word)

/-- **The masked opening's law**, at the hidden commitment: for m from 25 to 35, a true batched claim, coins of the
    masked schedule's lengths with the pair's independent, a repetition below two and a tape that holds the salts,
    where `pack` reads back what `unpack` writes, the last equation holds, the hand-over's equations hold of the
    numbers sent before the pads, and every path verifies. -/
def HiddenHolds : Prop := ∀ (S : Constraints) (w : Witness S) (bl : Blinds E) (rep : Nat) (b : Batched E E S)
  (k : HiddenCoins E), 25 ≤ S.m → S.m ≤ 35 → k.opening.FitAt (hiddenSchedule S.m) S → independent k.pair = true →
  rep < 2 → w.Salted saltBits → (∀ e, pack (unpack e) = e) → b.Holds pack w.table →
  let r := hiddenOpening ω node leaf low saltBits pack unpack S w
    (hiddenCommit ω c node leaf saltBits pack unpack S w bl).1 bl rep b k
  let v := checkHidden ω pack low c node leaf saltBits S rep (hiddenCommitment ω c node leaf saltBits pack unpack S w bl)
    b r.2 k r.1
  Hold v.1 ∧ Hold v.2.1 ∧ v.2.2 = true

end law

end Constructions.FlockTyped
