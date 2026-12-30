import Proofs.Constructions.FlockTyped.ZkInner
import Proofs.Constructions.FlockTyped.ZkSimSplit
import Proofs.Constructions.FlockTyped.Completeness
import Proofs.Constructions.FlockTyped.ZkPadding
import Proofs.Constructions.FlockTyped.ZkRank

/-! **Masked Flock is honest-verifier zero knowledge** on the ordinary functions (`masked_flock_zk`), from the
zero-knowledge core's one table at `tableAt`, with the leaf hash's hiding (`LeafHides`, δ a leaf) the only idealized
primitive, where the codes separate their positions (`CodesSeparate`, a check on the parameters). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common Game
open scoped ENNReal

/-! ## The headline -/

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
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

omit [CharP F 2] [Extension F] [DecidableEq F] [Fintype F] [Inhabited Digest] [DecidableEq Digest] in
/-- The prover's window holds both repetitions' salts. -/
theorem window_salted (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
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
    and both repetitions' unshown pads columns), where the leaf hash hides up to δ a leaf (`LeafHides`) and the codes
    separate their positions (`CodesSeparate`). Where the prover stops at the coins, both stop. -/
theorem masked_flock_zk {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (codes : CodesSeparate ω padding point)
    (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (c : MaskedSessionCoins F (constraints s))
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
        (fun r hr => window_salted saltBits D commit constraints encode slot s a t r hr) (window_pads_salted t) hst
      revert h
      unfold maskedSession
      simp only [hst, Bool.false_eq_true, ite_false]
      split <;> simp_all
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
    have pads := padding_at lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
      constraints slot codes M s c cov hc
    have key := FlockSoundness.ZK.Table.table_shvzk_hm96 _
      (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M) hM
      (rank_at lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot pf M
        s c cov hc ranked) pads.1 hW pads.2 hβ (encode s a)
      (sReg_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M
        (encode s a) cov.1 cov.2.2.1 hz)
      (inner_at lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits point low D commit
        constraints encode slot M s a c cov hz hc hst)
      (publicTable (constraints s))
      (fun v => Ev (some (assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        (constraints s) (slot s) c M v)))
    rw [honest_assembled lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
      encode slot (honest_pointwise lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D
      commit constraints encode slot) (window_splits lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low D commit constraints slot) M s a c cov hz hc hst (fun m => Ev (some m)),
      sim_assembled lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot
        M s c cov hc hst (fun m => Ev (some m))]
    have card : Fintype.card (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        (constraints s) (slot s) c M).Hid =
        (c.hidden0 low).length + 2 * (2 ^ innerDepth (padCount (constraints s)) - innerQueries) := by
      simp [FlockSoundness.ZK.Table.Hid, tableAt, Fintype.card_sum, Fintype.card_prod]
    rw [card] at key
    exact key
  · have hH : ∀ t : Window F (constraints s) (slot s) saltBits,
        maskedSession (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
          tauLeaf saltBits point low s a (window t) c = none := fun t => by
      simp [maskedSession, hst]
    have hS : ∀ t : SimWindow F (constraints s) (slot s) saltBits,
        simulate (Digest := Digest) lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
          constraints slot s (simWindow saltBits t) c = none := fun t => by
      simp [simulate, hst]
    simp only [hH, hS, prCoin_const]
    exact ⟨le_self_add, le_self_add⟩

end headline

end Constructions.FlockTyped
