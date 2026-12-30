import Proofs.Constructions.FlockTyped.ZkAssemble
import Proofs.Flock.Soundness.ZK.RealLeaves
import Proofs.Constructions.FlockTyped.ZkLinkSlices

/-! Masked Flock is honest-verifier zero knowledge on its ordinary functions, from the zero-knowledge core's one table
(`FlockSoundness.ZK.Table.table_shvzk_hm96`) at `tableAt`: the links from the masked session to that table, each a named
statement, and the headline (`masked_flock_zk`) from them, with the leaf hash's hiding (`LeafHides`, δ a leaf) the only
idealized primitive. -/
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
  (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : CircuitStatement D commit → MaskSlot)

/-- The statements the headline covers: constraints whose regions are of whole words, on a slot of whole words they do
    not read, at 25 ≤ m ≤ 35. -/
def Covered (s : CircuitStatement D commit) : Prop :=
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
    `S_shvzk`'s view with real leaves (`Hm96.simR`) on the public table give every event the same probability. -/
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
    covered statement, the masked claims' weights on the slot reach every vector of their values. -/
def RankAt : Prop := ∀ (M : Hm96Leaf leaf saltBits) s (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → c.Fit → maskRanked packing pinned (constraints s) (slot s) [c.first, c.second] →
  (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M).Rank

/-- **Link 7: the codes' paddings reach the opened positions** (`Table.PadOnto`, `Table.PadsOnto`): level 0's padding
    at the rows both repetitions open, and each repetition's pads-code padding at the columns it shows. -/
def PaddingAt : Prop := ∀ (M : Hm96Leaf leaf saltBits) s (c : MaskedSessionCoins F (constraints s)),
  Covered D commit constraints slot s → c.Fit →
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
  simp only [ringSwitch]
  rw [gather_linkClaim, gather_linkClaim]

/-- **The region claims send the public slices** (`hreg`): at a satisfying table whose regions are of whole words,
    on a slot they do not read. -/
theorem sReg_eq (w : Table S) (whole : S.WholeWords) (unread : sl.Unread S) (hz : Satisfies S w) :
    (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).sReg w =
      (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).pubReg := by
  funext i v
  show slicesAt lagrange skip pinned packing S sl c _ w _ v = slicesAt lagrange skip pinned packing S sl c _ (publicTable S) _ v
  simp only [slicesAt, frontRun, regionClaim']
  rw [link_slices_public packing S sl w (fun _ => false) (fun _ => false) c.points _ _ _ _ v whole unread hz,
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

/-! ## The headline -/

theorem headD_le_sum (l : List ℕ) : l.headD 0 ≤ l.sum := by
  cases l <;> simp

open Classical in
/-- A constant event has its own probability over any finite nonempty type. -/
theorem prCoin_const {C : Type} [Fintype C] [Nonempty C] (P : Prop) : prCoin (fun _ : C => P) = if P then 1 else 0 :=
  avg_const _

section headline
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1)
  (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : CircuitStatement D commit → MaskSlot)

omit [CharP F 2] [Extension F] [DecidableEq F] [Fintype F] [Inhabited Digest] [DecidableEq Digest] in
/-- The prover's window holds both repetitions' salts. -/
theorem window_salted (s : CircuitStatement D commit) (a : Opening D (Blind := Blind))
    (t : Window F (constraints s) (slot s) saltBits) (r : ℕ) (hr : r < 2) :
    ((maskedWitness D commit constraints encode slot s a (window t)).repetition saltBits r).Salted saltBits := by
  have h := headD_le_sum ((schedule (constraints s).m).map fun lv => 2 ^ lv.d * saltBits)
  simp only [Witness.Salted, Witness.repetition, maskedWitness, window, List.length_append, List.length_take,
    List.length_drop]
  rw [List.length_ofFn]
  simp only [maskedTapeLength]
  rcases (by omega : r = 0 ∨ r = 1) with rfl | rfl <;> simp only [zero_mul, one_mul] <;> omega

include facts fixed pf in
/-- **Masked Flock is honest-verifier zero knowledge** on the ordinary functions, from the links: at a covered
    statement and coins of the deployed lengths, for every opening whose encoded table satisfies the constraints and
    every event, the masked session's answer over the prover's window and the simulator's over its own, given the
    coins and no opening, have probabilities within 2·N·δ of each other, N the leaves nobody opens (level 0's other rows
    and both repetitions' unshown pads columns), where the leaf hash hides up to δ a leaf (`LeafHides`). Where the
    prover stops at the coins, both stop. -/
theorem masked_flock_zk {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (honest : HonestAssembled lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
      constraints encode slot)
    (simulated : SimAssembled lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
      constraints slot)
    (inner : InnerAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
      encode slot)
    (rank : RankAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot)
    (pads : PaddingAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
      slot)
    (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (c : MaskedSessionCoins F (constraints s))
    (cov : Covered D commit constraints slot s) (hz : Satisfies (constraints s) (encode s a)) (hc : c.Fit)
    (Ev : Option (MaskedSessionResponse Digest F (constraints s)) → Prop) :
    let ε : ℝ≥0∞ := 2 * ((c.hidden0 low).length + 2 * (2 ^ innerDepth (padCount (constraints s)) - innerQueries) : ℕ) * δ
    prCoin (fun t : Window F (constraints s) (slot s) saltBits =>
        Ev (maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
          saltBits point low s a (window t) c)) ≤
      prCoin (fun t : SimWindow F (constraints s) (slot s) saltBits =>
        Ev (simulate lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot s
          (simWindow saltBits t) c)) + ε ∧
    prCoin (fun t : SimWindow F (constraints s) (slot s) saltBits =>
        Ev (simulate lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot s
          (simWindow saltBits t) c)) ≤
      prCoin (fun t : Window F (constraints s) (slot s) saltBits =>
        Ev (maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
          saltBits point low s a (window t) c)) + ε := by
  intro ε
  obtain ⟨M, hM⟩ := hide
  have : Inhabited F := ⟨0⟩
  have : Nonempty (SimWindow F (constraints s) (slot s) saltBits) :=
    ⟨⟨Classical.ofNonempty, fun _ => ⟨fun _ => 0, fun _ _ => 0, 0, 0, fun _ => 0, fun _ => 0, fun _ _ => false,
      fun _ => false⟩⟩⟩
  cases hst : c.stops packing pinned (slot s)
  · have hH : ∀ t : Window F (constraints s) (slot s) saltBits,
        maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
          point low s a (window t) c =
        some (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
          saltBits point low s a (window t) c).1 := fun t => by
      have h := masked_session_answers lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits
        point low D commit constraints encode slot s a (window t) c hz cov.2.2.1 cov.2.2.2.1 cov.2.2.2.2 hc.1 hc.2
        (fun r hr => window_salted saltBits D commit constraints encode slot s a t r hr) hst
      revert h
      unfold maskedSession
      split <;> simp
    have hS : ∀ t : SimWindow F (constraints s) (slot s) saltBits,
        simulate lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot s
          (simWindow saltBits t) c =
        some (simResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
          slot s (simWindow saltBits t) c) := fun t => by
      simp only [simulate, hst, Bool.false_eq_true, ite_false]
    simp only [hH, hS]
    have ranked : maskRanked packing pinned (constraints s) (slot s) [c.first, c.second] = true := by
      revert hst; simp only [MaskedSessionCoins.stops]; cases maskRanked packing pinned _ _ _ <;> simp
    have hs₁ : c.first.stops = false := by
      revert hst; simp only [MaskedSessionCoins.stops]; cases c.first.stops <;> simp
    have hs₂ : c.second.stops = false := by
      revert hst; simp only [MaskedSessionCoins.stops]; cases c.second.stops <;> simp
    have hβ₁ : c.first.inner.β ≠ 0 := by revert hs₁; simp [MaskedCoins.stops]
    have hβ₂ : c.second.inner.β ≠ 0 := by revert hs₂; simp [MaskedCoins.stops]
    have ind₁ : independent c.first.pair = true := by
      revert hs₁; simp only [MaskedCoins.stops, MaskedCoins.degenerate]; cases independent c.first.pair <;> simp
    have ind₂ : independent c.second.pair = true := by
      revert hs₂; simp only [MaskedCoins.stops, MaskedCoins.degenerate]; cases independent c.second.pair <;> simp
    have hβ : ∀ r, (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (slot s) c M).β r ≠ 0 := fun r => by
      fin_cases r
      · exact hβ₁
      · exact hβ₂
    have hW : ∀ r, Function.Bijective fun p : F × F => (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf
        saltBits point low (constraints s) (slot s) c M).Wr r p.1 p.2 := fun r => by
      fin_cases r
      · exact pair_bijective _ ind₁
      · exact pair_bijective _ ind₂
    have key := FlockSoundness.ZK.Table.table_shvzk_hm96 _
      (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M) hM
      (rank M s c cov hc ranked) (pads M s c cov hc).1 hW (pads M s c cov hc).2 hβ (encode s a)
      (sReg_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M
        (encode s a) cov.1 cov.2.2.1 hz)
      (inner M s a c cov hz hc hst)
      (publicTable (constraints s))
      (fun v => Ev (some (assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        (constraints s) (slot s) c M v)))
    rw [honest M s a c cov hz hc hst (fun m => Ev (some m)), simulated M s c cov hc hst (fun m => Ev (some m))]
    have card : Fintype.card (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        (constraints s) (slot s) c M).Hid =
        (c.hidden0 low).length + 2 * (2 ^ innerDepth (padCount (constraints s)) - innerQueries) := by
      simp [FlockSoundness.ZK.Table.Hid, tableAt, Fintype.card_sum, Fintype.card_prod]
    rw [card] at key
    exact key
  · have hH : ∀ t : Window F (constraints s) (slot s) saltBits,
        maskedSession (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
          tauLeaf saltBits point low s a (window t) c = none := fun t => by
      simp [maskedSession, maskedStops, hst]
    have hS : ∀ t : SimWindow F (constraints s) (slot s) saltBits,
        simulate (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
          constraints slot s (simWindow saltBits t) c = none := fun t => by
      simp [simulate, hst]
    simp only [hH, hS, prCoin_const]
    exact ⟨le_self_add, le_self_add⟩

end headline

end Constructions.FlockTyped
