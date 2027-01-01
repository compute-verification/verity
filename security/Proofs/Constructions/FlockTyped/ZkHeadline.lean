module

public import Proofs.Constructions.FlockTyped.ZkAssemble
public import Proofs.Flock.Soundness.ZK.RealLeaves
public import Proofs.Constructions.FlockTyped.ZkLinkSlices

/-! The links from masked Flock's session to the zero-knowledge core's one table
(`FlockSoundness.ZK.Table.table_shvzk_hm96`) at `tableAt`, each a named statement, and what the table's hypotheses need
of the coins. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common Game
open scoped ENNReal

section links
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

/-- The statements the headline covers: constraints whose regions are of whole words, on a slot of whole words they do
    not read, at 25 ≤ m ≤ 35. -/
def Covered (s : DecidedStatement D commit) : Prop :=
  (constraints s).WholeWords ∧ (slot s).Aligned (constraints s) ∧ (slot s).Unread (constraints s) ∧
    25 ≤ (constraints s).m ∧ (constraints s).m ≤ 35

/-- **Link 1: the honest response is the core's real view, assembled.** At a covered statement, a satisfying encoded
    table and coins of the deployed lengths where the prover does not stop, the masked prover's response over its
    window and `assemble` of the real view with real leaves (`Hm96.viewR`) over the core's randomness give every event
    the same probability. -/
def HonestAssembled : Prop := ∀ (M : Hm96Leaf leaf saltBits) s a (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → Satisfies (constraints s) (encode s a) → c.Fit →
  c.stops packing pinned (slot s) = false →
  ∀ Ev : MaskedSessionResponse Digest F (constraints s) → Prop,
  prCoin (fun t : Window F (constraints s) (slot s) saltBits =>
      Ev (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
        point low s a (window t) c).1) =
    prCoin (fun p : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (slot s) c M).Rand × ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        (constraints s) (slot s) c M).Hid → SaltBits saltBits) =>
      Ev (assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
          M).viewR (encode s a) p.1 p.2)))

/-- **Link 2: the simulator's response is the core's simulated view, assembled.** At a covered statement and coins of
    the deployed lengths where the prover does not stop, the simulator's response over its window and `assemble` of
    `S_shvzk`'s view with real leaves (`Hm96.simR`) on the public table give every event the same probability. Proved as
    `sim_assembled` (`ZkSimSplit.lean`). -/
def SimAssembled : Prop := ∀ (M : Hm96Leaf leaf saltBits) s (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → c.Fit → c.stops packing pinned (slot s) = false →
  ∀ Ev : MaskedSessionResponse Digest F (constraints s) → Prop,
  prCoin (fun t : SimWindow F (constraints s) (slot s) saltBits =>
      Ev (simResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot
        s (simWindow saltBits t) c)) =
    prCoin (fun p : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (slot s) c M).SimRand × ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        (constraints s) (slot s) c M).Hid → SaltBits saltBits) =>
      Ev (assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
          M).simR (publicTable (constraints s)) p.1 p.2)))

/-- **Link 5: the honest pads satisfy the replayed inner row** (`Table.InnerHolds`): at a covered statement, a
    satisfying encoded table and coins of the deployed lengths where the prover does not stop. -/
def InnerAt : Prop := ∀ (M : Hm96Leaf leaf saltBits) s a (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → Satisfies (constraints s) (encode s a) → c.Fit →
  c.stops packing pinned (slot s) = false →
  (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
    M).InnerHolds (encode s a)

/-- **Link 6: the rank test gives the core's rank** (`Table.Rank`): where the mask slot's rank test passes at a
    covered statement, the masked claims' weights on the slot reach every vector of their values. Proved as `rank_at`
    (`ZkRank.lean`). -/
def RankAt : Prop := ∀ (M : Hm96Leaf leaf saltBits) s (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → c.Fit → maskRanked packing pinned (constraints s) (slot s) [c.first, c.second] →
  (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M).Rank

omit [CharP F 2] [Extension F] [DecidableEq F] [Fintype F] in
/-- **The codes separate the positions they open**, a check on the parameters, at every covered size: the pads code's
    points are distinct and nonzero, and level 0's domain points are distinct, its first `cols` normalisers nonzero
    and its padding factor `padding + Ŵ_cols` nonzero at every row. Without it the paddings need not reach the opened
    positions: at a constant `point` a repetition's pads-code rows are all one row. -/
def CodesSeparate : Prop :=
  (∀ S : Constraints, 25 ≤ S.m → S.m ≤ 35 →
    ∀ i < 2 ^ innerDepth (padCount S), ∀ j < 2 ^ innerDepth (padCount S), point i = point j → i = j) ∧
  (∀ S : Constraints, 25 ≤ S.m → S.m ≤ 35 → ∀ j < 2 ^ innerDepth (padCount S), point j ≠ 0) ∧
  ∀ m, 25 ≤ m → m ≤ 35 →
    (∀ p < 2 ^ (hiddenLevel0 m).d, ∀ p' < 2 ^ (hiddenLevel0 m).d, ω p = ω p' → p = p') ∧
    (∀ i < (hiddenLevel0 m).cols, (svTable ω ((hiddenLevel0 m).cols + 1)).getD i 0 ≠ 0) ∧
    ∀ p < 2 ^ (hiddenLevel0 m).d,
      padding + (whats ω (svTable ω ((hiddenLevel0 m).cols + 1)) p ((hiddenLevel0 m).cols + 1)).getD
        (hiddenLevel0 m).cols 0 ≠ 0

/-- **Link 7: the codes' paddings reach the opened positions** (`Table.PadOnto`, `Table.PadsOnto`): where the codes
    separate their positions, level 0's padding at the rows both repetitions open, and each repetition's pads-code
    padding at the columns it shows, at a covered statement and coins of the deployed lengths. Proved as `padding_at`
    (`ZkPadding.lean`). -/
def PaddingAt : Prop := CodesSeparate ω padding point → ∀ (M : Hm96Leaf leaf saltBits) s
  (c : MaskedSessionCoins F (constraints s)), Covered D commit constraints slot s → c.Fit →
  (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
    M).PadOnto ∧
  (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
    M).PadsOnto

end links

/-! ## What the table's hypotheses need of the coins -/

/-- The ring switch's claim past the two masked ones is the link claim. -/
theorem gather_linkClaim {E A : Type} {S : Constraints} (ab cc : Claim E A S) (L : Fin (2 * S.regions.length) → Claim E A S)
    (j : Fin (2 * S.regions.length)) : gather ab cc L (linkClaim S j) = L j := by
  simp only [gather, linkClaim]
  split_ifs <;> first | omega | rfl


section facts
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

omit [CharP F 2] [Extension F] [DecidableEq F] in
/-- A link claim's slices read only the link claims. -/
theorem ringSwitch_slices_link (z : Table S) (ab cc ab' cc' : Claim F F S) (L : Fin (2 * S.regions.length) → Claim F F S)
    (rc : RingSwitchCoins F S) (j : Fin (2 * S.regions.length)) :
    (ringSwitch packing S z (gather ab cc L) rc).2.slices (linkClaim S j) =
      (ringSwitch packing S z (gather ab' cc' L) rc).2.slices (linkClaim S j) := by
  simp only [ringSwitch_eq]
  rw [gather_linkClaim, gather_linkClaim]

/-- **The region claims send the public slices** (`hreg`): at a table holding public region data whose regions are of whole words,
    on a slot they do not read. -/
theorem sReg_eq (w : Table S) (whole : S.WholeWords) (unread : sl.Unread S) (hz : RegionsPublic S w) :
    (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).sReg w =
      (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).pubReg := by
  funext i v
  show slicesAt lagrange skip pinned packing S sl c _ w _ v = slicesAt lagrange skip pinned packing S sl c _ (publicTable S) _ v
  simp only [slicesAt, frontPhases, regionClaim']
  rw [link_slices_at packing S sl w (fun _ => false) (fun _ => false) c.points _ _ _ _ v whole unread hz,
    ringSwitch_slices_link]

/-- The pair's coins, independent over F, make W^r bijective. -/
theorem pair_bijective [Fintype F] (ρ : Wide F × Wide F) (h : independent ρ = true) :
    Function.Bijective fun p : F × F => ρ.1 * ofERing p.1 + ρ.2 * ofERing p.2 := by
  rw [Fintype.bijective_iff_injective_and_card]
  refine ⟨?_, Fintype.card_congr Wide.equiv.symm⟩
  obtain ⟨⟨p0, p1⟩, ⟨q0, q1⟩⟩ := ρ
  simp only [independent, Bool.not_eq_true', decide_eq_false_iff_not] at h
  rintro ⟨a, b⟩ ⟨a', b'⟩ e
  have e0 := congrArg Wide.c0 e
  have e1 := congrArg Wide.c1 e
  have hO : ∀ x : F, ofERing x = Wide.ofE x := fun _ => rfl
  simp only [hO, wide_add, wide_mul, wide_ofE, mul_zero, zero_mul, add_zero] at e0 e1
  have ha : (p0 * q1 + p1 * q0) * (a - a') = 0 := by
    linear_combination q1 * e0 + q0 * e1 + q0 * q1 * (b' - b) * two_eq_zero' (F := F)
  have hb : (p0 * q1 + p1 * q0) * (b - b') = 0 := by
    linear_combination p0 * e1 - p1 * e0 + p1 * q0 * (b - b') * two_eq_zero' (F := F)
  rw [mul_eq_zero, sub_eq_zero] at ha hb
  exact Prod.ext (ha.resolve_left h) (hb.resolve_left h)

end facts

end Constructions.FlockTyped
