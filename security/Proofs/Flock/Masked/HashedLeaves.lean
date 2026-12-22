module

public import Proofs.Flock.Masked.IdealLeaves
public import Proofs.Core.Game.StatClose
public import Proofs.Flock.Soundness.ZK.Abort

/-!
# One masked Flock table with hashed leaves, at every coin vector

`rep_shvzk` is exact where every unopened leaf is ideal. Here the leaves are the real hm96 leaves of what they
commit, and the coin vector is any: on the model of one masked table (`FlockSoundness.ZK.Table`, with `Table.Hm96`),
what the honest prover sends and what the simulator outputs are within `2·|Pre|·δ₁` in total variation, `δ₁` the hm96
hiding bound per leaf and `Pre` every pre-final leaf (level 0's tree, both pads trees, both commitments to `τ`).

* `proverSends`: **what the honest prover sends**: its whole view where it refuses nothing (`full`), and otherwise the
  prefix it sent before it stopped (`Table.abort` at the sent messages `S`).
* `simulatorOutputs`: **the simulator**: `S_shvzk` with real leaves where the prover refuses nothing, and otherwise the honest
  prefix on a dummy witness with the public region values. Which branch runs is `full`, a fact of the coins.
* `proverSends_statClose`: the two are `StatClose` at `2·|Pre|·δ₁`. Where the prover refuses nothing it is Lemma B with real
  leaves (`table_shvzk_hm96`, `2·|Hid|·δ₁`, T1 on the unopened leaves); where it refuses, Lemma A with T1 on every pre-final
  leaf (`table_abort_hm96`).

The deployed `ZkEveryCoin.coin_close_le` is this statement at the executable's tables (`Composed.coinedOf`), where `full`
is `CoinedSetup.Admits` and `ZkParams` and `InnerHolds` come from `CoinedOK`.
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity FlockSoundness FlockSoundness.ZK FlockSoundness.ZK.Table
open scoped ENNReal

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {F K W Salt B D Hi VL C : Type} [Field F] [Field K] [AddCommGroup B]
  {T : Table F K W Salt (B × Salt) D Hi VL} [CharP F 2]

open Classical in
/-- **What the honest prover sends** on witness `w`, randomness `p.1` and hidden salts `p.2`: its view where it refuses
nothing, and otherwise the prefix of that view it sent before it stopped. -/
noncomputable def proverSends (M : T.Hm96 C) (S : T.Sent) (full : Prop) (w : W) (p : T.Rand × (T.Hid → Salt)) :
    T.View ⊕ T.Cut :=
  if full then .inl (M.viewR w p.1 p.2) else .inr (T.abort S (M.viewR w p.1 p.2))

open Classical in
/-- **The simulator's output** on the dummy witness `w0`: `S_shvzk` with real leaves where the prover refuses nothing,
and otherwise the honest prefix on `w0`, at `S_shvzk`'s dummy randomness, with the public region values. -/
noncomputable def simulatorOutputs (M : T.Hm96 C) (S : T.Sent) (full : Prop) (w0 : W)
    (p : T.SimRand × (T.Hid → Salt)) : T.View ⊕ T.Cut :=
  if full then .inl (M.simR w0 p.1 p.2) else .inr (T.pubAbort S (M.viewR w0 (T.dummyOf p.1) p.2))

variable [AddCommGroup Salt] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K]
  [Fintype Salt] [DecidableEq Salt] [Fintype B] [DecidableEq B] [Fintype Hi] [DecidableEq Hi]

/-- **One masked table with hashed leaves, at every coin vector.** With the messages the table sent admitted by its
coins (`hS`) and, where the prover refuses nothing, the table's parameter conditions and the witness's pads honest
(`hfull`, `hinner`): on a witness whose region claims send the public values, what the prover sends and what the
simulator outputs on any dummy witness are within `2·|Pre|·δ₁` in total variation. -/
theorem proverSends_statClose (M : T.Hm96 C) (digT : F → B) (hT : ∀ t y, T.leafT t y = M.H (digT t + M.My y, M.cs y))
    {δ₁ : ℝ≥0∞} (hT1 : Claims.Hm96Hiding M.My M.cs δ₁) (S : T.Sent) (hS : T.Admits S) (full : Prop)
    (hfull : full → ZkParams T) (w : W) (hreg : T.sReg w = T.pubReg) (hinner : full → T.InnerHolds w) (w0 : W) :
    StatClose (2 * Fintype.card T.Pre * δ₁)
      ((PMF.uniformOfFintype (T.Rand × (T.Hid → Salt))).map (proverSends M S full w))
      ((PMF.uniformOfFintype (T.SimRand × (T.Hid → Salt))).map (simulatorOutputs M S full w0)) := by
  refine StatClose.of_prCoin fun E => ?_
  by_cases hf : full
  · simp only [proverSends, simulatorOutputs, hf, ↓reduceIte]
    obtain ⟨h1, h2⟩ := T.table_shvzk_hm96 M hT1 (hfull hf).rank (hfull hf).padOnto (hfull hf).wr (hfull hf).padsOnto
      (hfull hf).beta w hreg (hinner hf) w0 fun v => E (.inl v)
    have hle : 2 * (Fintype.card T.Hid : ℝ≥0∞) * δ₁ ≤ 2 * Fintype.card T.Pre * δ₁ := by
      gcongr
      exact_mod_cast Fintype.card_le_of_injective (Sum.inr : T.Hid → T.Pre) Sum.inr_injective
    exact ⟨h1.trans (add_le_add le_rfl hle), h2.trans (add_le_add le_rfl hle)⟩
  · simp only [proverSends, simulatorOutputs, hf, ↓reduceIte]
    exact T.table_abort_hm96 M digT hT hT1 S hS w hreg w0 fun v => E (.inr v)

end FlockArgument.Masked
