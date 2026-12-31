module

public import Proofs.Constructions.FlockTyped.DeployedHiddenConversePaths

/-! **Masked Flock's level 0, converse**: the deployed claim and polynomial after level 0's padded consistency round,
on coins of the deployed counts, track the typed masked level 0's claim (`hidden_tracks0`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round Poly LState)
open FlockSoundness.Refine (positions_size)
open FlockSoundness.Discharge.ZkExec (kOf consE0 extraE)

variable {C : Array (Array F128)} {word : F128 → Word}

/-- **Level 0's deployed claim tracks the typed masked one**: where the opened rows are the positions' and each is
`2^k₀ + 4` wide, the deployed claim and polynomial after level 0, read at rounds counted from k, track
`hiddenLevel0T`'s claim. -/
theorem hidden_tracks0 (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (low : 25 ≤ m) (high : m ≤ 35)
    (sch : _root_.Flock.Schedule) (tPad : ℕ) (hH : HiddenMatches m sch tPad) (p : LigeritoProof)
    (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ) (hr : r < 2) (k : ℕ) (hans : HiddenAnswered m C k)
    (hybar : z.ybar.size = 2 * hiddenQueries m)
    (hrw : p.initialProof.rows.size =
      (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!).size)
    (hrl : ∀ j < (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!).size,
      p.initialProof.rows[j]!.size = 2 ^ (sch.levels.getD 0 default).lanes + _root_.Flock.Zk.EXTRA_LANES)
    (y₁ y₂ : F128) (hy₁ : p.oodValues[1]! = y₁) (hy₂ : p.oodValues[2]! = y₂) (mA mB mq : F256 × F256)
    (hmA : p.messages[firstLanes m + 1]! = mA) (hmB : p.messages[firstLanes m + 2]! = mB)
    (hmq : p.messages[firstLanes m + 3]! = mq) :
    Tracks (hiddenLevel0T m word p z (roundsOf C) k r).1.claim
      (z.tPrime + (F256.ofF y₁).smul (C[k + 1 + 1 + sch.k0 + 2 + 1]!.getD 0 0) +
          (F256.ofF y₂).smul (C[k + 1 + 1 + sch.k0 + 2 + 1 + 1 + 1]!.getD 0 0) +
        (consE0 p.initialProof.rows (sch.levels.getD 0 default).q (2 ^ (sch.levels.getD 0 default).lanes)
            C[k + 8 + firstLanes m + 1]! (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray) +
          extraE p.initialProof.rows (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!)
            (2 ^ (sch.levels.getD 0 default).lanes) r (sch.levels.getD 0 default).cols
            (kOf C[k + 1 + 1 + sch.k0]!, kOf C[k + 1 + 1 + sch.k0 + 1]!) C[k + 8 + firstLanes m + 1]! z.ybar).smul
          (C[k + 8 + firstLanes m + 1 + 1]!.getD 0 0))
      ((((Poly.ofMsg p.messages[0 + 1 + sch.k0 - 1]! z.tPrime).addScaled (Poly.ofMsg mA (F256.ofF y₁))
            (C[k + 1 + 1 + sch.k0 + 2 + 1]!.getD 0 0)).addScaled (Poly.ofMsg mB (F256.ofF y₂))
            (C[k + 1 + 1 + sch.k0 + 2 + 1 + 1 + 1]!.getD 0 0)).addScaled
        (Poly.ofMsg mq (consE0 p.initialProof.rows (sch.levels.getD 0 default).q (2 ^ (sch.levels.getD 0 default).lanes)
            C[k + 8 + firstLanes m + 1]! (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray) +
          extraE p.initialProof.rows (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!)
            (2 ^ (sch.levels.getD 0 default).lanes) r (sch.levels.getD 0 default).cols
            (kOf C[k + 1 + 1 + sch.k0]!, kOf C[k + 1 + 1 + sch.k0 + 1]!) C[k + 8 + firstLanes m + 1]! z.ybar))
        (C[k + 8 + firstLanes m + 1 + 1]!.getD 0 0)) := by
  obtain ⟨hM, hseam0, hq0, hcols0, hla0, hd0, hc0, hs0, hq2, hfl, hcc, h13, h4c, htP⟩ := hH
  have hk0 := hM.2.1
  have h3 := hM.2.2.2.2.2.1
  have hq0' : (hiddenLevel0 m).queries = hiddenQueries m := by
    rw [hiddenLevel0, hiddenSchedule_getD m 0 (by omega)]; rfl
  have hfl6 : firstLanes m ≤ 6 := by unfold firstLanes; split_ifs <;> omega
  have hcol : (hiddenLevel0 m).cols = m - 7 - firstLanes m := hcc
  rw [hk0]
  have e5 : C[k + 1 + 1 + firstLanes m + 2 + 1]!.getD 0 0 = oneAt (roundsOf C) (k + 5 + firstLanes m) := by
    rw [oneAt, coinsAt_roundsOf, show k + 1 + 1 + firstLanes m + 2 + 1 = k + 5 + firstLanes m by omega]
  have e7 : C[k + 1 + 1 + firstLanes m + 2 + 1 + 1 + 1]!.getD 0 0 = oneAt (roundsOf C) (k + 7 + firstLanes m) := by
    rw [oneAt, coinsAt_roundsOf, show k + 1 + 1 + firstLanes m + 2 + 1 + 1 + 1 = k + 7 + firstLanes m by omega]
  have e10 : C[k + 8 + firstLanes m + 1 + 1]!.getD 0 0 = oneAt (roundsOf C) (k + 10 + firstLanes m) := by
    rw [oneAt, coinsAt_roundsOf, show k + 8 + firstLanes m + 1 + 1 = k + 10 + firstLanes m by omega]
  have e9 : C[k + 8 + firstLanes m + 1]! = (coinsAt (roundsOf C) (k + 9 + firstLanes m)).toList.toArray := by
    rw [Array.toArray_toList, coinsAt_roundsOf, show k + 9 + firstLanes m = k + 8 + firstLanes m + 1 by omega]
  have hP0 : _root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]! =
      (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m)
        (coinsAt (roundsOf C) (k + 8 + firstLanes m)).toList).toArray := by
    rw [positions_deployed (hiddenLevel0 m) _ hs0.symm hd0.symm _ (by
      rw [Array.length_toList, coinsAt_roundsOf, hans.queries.1, hq0']), Array.toArray_toList, coinsAt_roundsOf]
  have hpos0 : (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m)
      (coinsAt (roundsOf C) (k + 8 + firstLanes m)).toList).length = (sch.levels.getD 0 default).q := by
    rw [← List.size_toArray, ← hP0, positions_size _ hseam0]
  rw [positions_size _ hseam0] at hrw hrl
  have hα0 : (sch.levels.getD 0 default).q ≤ 2 ^ (coinsAt (roundsOf C) (k + 9 + firstLanes m)).toList.length := by
    rw [Array.length_toList, coinsAt_roundsOf, hans.queries.2.1, hq0, hq0']
    have := Nat.lt_log2_self (n := hiddenQueries m - 1); have := hseam0.q_ne_zero; rw [hq0, hq0'] at this; omega
  have hw : (widesFrom (roundsOf C) (k + 2) (firstLanes m)).length = firstLanes m := by simp [widesFrom]
  have hE : consE0 p.initialProof.rows (sch.levels.getD 0 default).q (2 ^ (sch.levels.getD 0 default).lanes)
      C[k + 8 + firstLanes m + 1]! (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) (firstLanes m)).map wide).toArray) =
      wide (enforced packing.pack (widesFrom (roundsOf C) (k + 2) (firstLanes m))
        (coinsAt (roundsOf C) (k + 9 + firstLanes m)).toList
        ((p.initialProof.rows.toList.map (·.toList.map word)).map (·.take (2 ^ firstLanes m)))) := by
    have := enforced0_deployed packing.pack word hpw (widesFrom (roundsOf C) (k + 2) (firstLanes m))
      (coinsAt (roundsOf C) (k + 9 + firstLanes m)).toList p.initialProof.rows _ hrw
      (fun j hj => by rw [hrl j hj, hla0, hfl, hw, _root_.Flock.Zk.EXTRA_LANES]; omega) hα0
    rw [hw] at this
    rw [hla0, hfl, e9, ← this]
    simp
  have hpair : (unwide (kOf C[k + 1 + 1 + firstLanes m]!), unwide (kOf C[k + 1 + 1 + firstLanes m + 1]!)) =
      (hiddenCoins m (roundsOf C) k).pair := by
    simp only [hiddenCoins, wideAt, coinsAt_roundsOf, unwide, kOf, show k + 1 + 1 = k + 2 by omega,
      show k + 2 + firstLanes m + 1 = k + 3 + firstLanes m by omega]
  have hyb : z.ybar.size ≤ 2 ^ (hiddenLevel0 m).cols := by
    rw [hybar, hcol]
    have : hiddenQueries m ≤ 277 := by unfold hiddenQueries; split_ifs <;> omega
    have : 2 ^ 12 ≤ 2 ^ (m - 7 - firstLanes m) := Nat.pow_le_pow_right (by omega) (by omega)
    omega
  have hX : extraE p.initialProof.rows (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!)
      (2 ^ (sch.levels.getD 0 default).lanes) r (sch.levels.getD 0 default).cols
      (kOf C[k + 1 + 1 + firstLanes m]!, kOf C[k + 1 + 1 + firstLanes m + 1]!) C[k + 8 + firstLanes m + 1]! z.ybar =
      wide (blindSum omega packing.pack _root_.Flock.Zk.PAD_C (hiddenLevel0 m) r
        (hiddenCoins m (roundsOf C) k).pair (z.ybar.toList.map unwide)
        (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m) (coinsAt (roundsOf C) (k + 8 + firstLanes m)).toList)
        (coinsAt (roundsOf C) (k + 9 + firstLanes m)).toList
        (p.initialProof.rows.toList.map (·.toList.map word))) := by
    rw [hP0, hla0, hcols0, e9, extra_deployed packing.pack word hpw (hiddenLevel0 m) (by rw [hcol]; omega)
      p.initialProof.rows _ r hr _ _ _ hyb (by rw [hrw, hpos0])
      (fun j hj => by rw [hrl j (by rw [← hpos0]; exact hj), hla0]; rfl) (by rw [hpos0]; exact hα0), hpair]
  rw [e5, e7, e10, hE, hX, hiddenLevel0T_eq]
  dsimp only [hiddenStartT]
  rw [hy₁, hy₂, ← hmA, ← hmB, ← hmq, show 0 + 1 + firstLanes m - 1 = firstLanes m by omega]
  exact hidden_tracks _ _ _ _ _ _ _ y₁ y₂ _ _ _

/-- **The deployed state after masked level 0 is level 1's**: on coins of the deployed counts, the deployed state and
transcript after level 0's padded consistency round are `Sim` at level 1 of the typed masked level 0. -/
theorem hidden_sim0 (hpw : ∀ x, packing.pack (word x) = x) (m : ℕ) (low : 25 ≤ m) (high : m ≤ 35)
    (sch : _root_.Flock.Schedule) (tPad : ℕ) (hH : HiddenMatches m sch tPad) (p : LigeritoProof)
    (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ) (hr : r < 2) (k : ℕ) (hans : HiddenAnswered m C k)
    (hybar : z.ybar.size = 2 * hiddenQueries m)
    {ms : _root_.Flock.MerkleScheme} {cap : Array ByteArray}
    (hmc0 : _root_.Flock.merkleCheck ms cap (sch.levels.getD 0 default).cap (sch.levels.getD 0 default).d
      (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!) p.initialProof.rows
      p.initialProof.siblings p.initialProof.salts
      (2 ^ (sch.levels.getD 0 default).lanes + _root_.Flock.Zk.EXTRA_LANES) =
      .ok ())
    (y₁ y₂ : F128) (hy₁ : p.oodValues[0 + 1]! = y₁) (hy₂ : p.oodValues[0 + 1 + 1]! = y₂)
    (mA mB mq : F256 × F256)
    (hmA : p.messages[0 + 1 + sch.k0]! = mA) (hmB : p.messages[0 + 1 + sch.k0 + 1]! = mB)
    (hmq : p.messages[0 + 1 + sch.k0 + 1 + 1]! = mq) (st : LState) (kk : ℕ)
    (hk : kk = k + 8 + firstLanes m + 1 + 1 + 1)
    (hs : st.s = (z.tPrime + (F256.ofF y₁).smul (C[k + 1 + 1 + sch.k0 + 2 + 1]!.getD 0 0) +
          (F256.ofF y₂).smul (C[k + 1 + 1 + sch.k0 + 2 + 1 + 1 + 1]!.getD 0 0) +
        (consE0 p.initialProof.rows (sch.levels.getD 0 default).q (2 ^ (sch.levels.getD 0 default).lanes)
            C[k + 8 + firstLanes m + 1]! (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray) +
          extraE p.initialProof.rows (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!)
            (2 ^ (sch.levels.getD 0 default).lanes) r (sch.levels.getD 0 default).cols
            (kOf C[k + 1 + 1 + sch.k0]!, kOf C[k + 1 + 1 + sch.k0 + 1]!) C[k + 8 + firstLanes m + 1]! z.ybar).smul
          (C[k + 8 + firstLanes m + 1 + 1]!.getD 0 0)))
    (hq : st.q = ((((Poly.ofMsg p.messages[0 + 1 + sch.k0 - 1]! z.tPrime).addScaled (Poly.ofMsg mA (F256.ofF y₁))
            (C[k + 1 + 1 + sch.k0 + 2 + 1]!.getD 0 0)).addScaled (Poly.ofMsg mB (F256.ofF y₂))
            (C[k + 1 + 1 + sch.k0 + 2 + 1 + 1 + 1]!.getD 0 0)).addScaled
        (Poly.ofMsg mq (consE0 p.initialProof.rows (sch.levels.getD 0 default).q (2 ^ (sch.levels.getD 0 default).lanes)
            C[k + 8 + firstLanes m + 1]! (#[] ++ ((widesFrom (roundsOf C) (k + 1 + 1) sch.k0).map wide).toArray) +
          extraE p.initialProof.rows (_root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]!)
            (2 ^ (sch.levels.getD 0 default).lanes) r (sch.levels.getD 0 default).cols
            (kOf C[k + 1 + 1 + sch.k0]!, kOf C[k + 1 + 1 + sch.k0 + 1]!) C[k + 8 + firstLanes m + 1]! z.ybar))
        (C[k + 8 + firstLanes m + 1 + 1]!.getD 0 0)))
    (hmsg : st.msg = 0 + 1 + sch.k0 + 1 + 1 + 1) (hood : st.ood = 0 + 1 + 1 + 1) (hcbn : st.cbn = 0 + 1 + 1 + 1 + 1)
    (hqn : st.qn = 0 + 1) (hcn : st.cn = 0 + 1)
    (hoods : st.oods = ((#[].push ⟨C[k]!, C[k + 1]!.getD 0 0, none⟩).push
      ⟨C[k + 1 + 1 + sch.k0 + 2]!, C[k + 1 + 1 + sch.k0 + 2 + 1]!.getD 0 0, some 0⟩).push
      ⟨C[k + 1 + 1 + sch.k0 + 2 + 1 + 1]!, C[k + 1 + 1 + sch.k0 + 2 + 1 + 1 + 1]!.getD 0 0, some 0⟩)
    (hconss : st.conss = #[].push ⟨sch.n - sch.k0, _root_.Flock.positions (sch.levels.getD 0 default)
      C[k + 8 + firstLanes m]!, C[k + 8 + firstLanes m + 1]!, C[k + 8 + firstLanes m + 1 + 1]!.getD 0 0, 0⟩) :
    Sim m p (roundsOf C) (k + 2) 1 (sch.n - sch.k0 + 1, p.recursiveCaps[0]!, #[], 0) st
      ⟨roundsOf C, kk, ByteArray.empty⟩ (hiddenLevel0T m word p z (roundsOf C) k r).1 := by
  obtain ⟨hrw, hrl⟩ := FlockSoundness.Refine.merkleCheck_rows hmc0
  have hM := hH.1
  have hk0 := hM.2.1
  have hn := hM.1
  have h3 := hM.2.2.2.2.2.1
  have hcc := hH.2.2.2.2.2.2.2.2.2.2.1
  have hcol : (hiddenLevel0 m).cols = m - 7 - firstLanes m := hcc
  have hfl6 : firstLanes m ≤ 6 := by unfold firstLanes; split_ifs <;> omega
  refine ⟨rfl, ?_, ?_, ?_, by rw [hood], by rw [hcbn], by rw [hqn], by rw [hcn], ?_, ?_, ?_, rfl, ?_, by simp,
    by simp⟩
  · show kk = startAt m (k + 2) 1
    rw [hk]; simp [startAt]; omega
  · rw [hs, hq]
    rw [hk0] at hmA hmB hmq
    exact hidden_tracks0 hpw m low high sch tPad hH p z r hr k hans hybar hrw hrl y₁ y₂ hy₁ hy₂ mA mB mq
      (by rw [← hmA, Nat.zero_add, Nat.add_comm]) (by rw [← hmB, Nat.zero_add, Nat.add_comm 1])
      (by rw [← hmq, Nat.zero_add, Nat.add_comm 1])
  · rw [hmsg, hk0]; simp [msgAt]; omega
  · rw [hoods, hiddenLevel0T_eq, hk0]
    simp only [hiddenStartT, List.cons_append, List.nil_append, List.map_cons, List.map_nil, oodCtx, oneAt,
      coinsAt_roundsOf, Array.toArray_toList, show k + 1 + 1 + firstLanes m + 2 = k + 4 + firstLanes m by omega,
      show k + 4 + firstLanes m + 1 = k + 5 + firstLanes m by omega,
      show k + 5 + firstLanes m + 1 = k + 6 + firstLanes m by omega,
      show k + 6 + firstLanes m + 1 = k + 7 + firstLanes m by omega]
    rfl
  · rw [hconss, hiddenLevel0T_eq]
    have hP0 : _root_.Flock.positions (sch.levels.getD 0 default) C[k + 8 + firstLanes m]! =
        (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m)
          (coinsAt (roundsOf C) (k + 8 + firstLanes m)).toList).toArray := by
      have hq0' : (hiddenLevel0 m).queries = hiddenQueries m := by
        rw [hiddenLevel0, hiddenSchedule_getD m 0 (by omega)]; rfl
      rw [positions_deployed (hiddenLevel0 m) _ hH.2.2.2.2.2.2.2.1.symm hH.2.2.2.2.2.1.symm _ (by
        rw [Array.length_toList, coinsAt_roundsOf, hans.queries.1, hq0']), Array.toArray_toList, coinsAt_roundsOf]
    simp only [List.map_cons, List.map_nil, consCtx, hP0, oneAt, coinsAt_roundsOf, Array.toArray_toList,
      show k + 8 + firstLanes m + 1 = k + 9 + firstLanes m by omega,
      show k + 9 + firstLanes m + 1 = k + 10 + firstLanes m by omega, hn, hk0, hcol]
    rfl
  · show sch.n - sch.k0 + 1 = (levelAt m 1).cols + 4
    rw [hn, hk0]
    have : (levelAt m 1).cols + 3 = (levelAt m 0).cols := hH.2.2.2.2.2.2.2.2.2.2.2.1
    have : (levelAt m 0).cols = m - 7 - firstLanes m := rfl
    omega
  · rw [hiddenLevel0T_eq]; rfl

end Constructions.FlockTyped.Deployed.Converse
