module

public import Proofs.Constructions.FlockTyped.OpeningQueryWeight
public import Proofs.Constructions.FlockTyped.Parameters

/-! The deployed coins: every number of F128 once (`coinList`), whose low bits, read by `low`, are uniform below 2^t
for every t ≤ 64 (`coinList_uniform`), so below 2^d at every level of the schedule (`coinList_uniformAt`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Finset
open Constructions.Common (hits_map hits_congr hits_append)
open _root_.Flock (F128)

/-- The numbers of F128 whose words are both below N, the low word outermost. -/
noncomputable def coinsBelow (N : ℕ) : List F128 :=
  (List.range N).flatMap fun a => (List.range N).map fun b => ⟨UInt64.ofNat a, UInt64.ofNat b⟩

/-- **The deployed coins**: every number of F128. -/
noncomputable def coinList : List F128 := coinsBelow (2 ^ 64)

theorem coinsBelow_length (N : ℕ) : (coinsBelow N).length = N * N := by
  rw [coinsBelow, length_flatMap_const _ _ N fun _ => by rw [List.length_map, List.length_range], List.length_range]

theorem coinList_length : coinList.length = 2 ^ 128 := by
  rw [coinList, coinsBelow_length, ← pow_add]

theorem ofNat_inj {a b : ℕ} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64) (h : UInt64.ofNat a = UInt64.ofNat b) : a = b := by
  have := congrArg UInt64.toNat h
  simp only [UInt64.toNat_ofNat'] at this
  rwa [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at this

theorem coinsBelow_nodup (N : ℕ) (hN : N ≤ 2 ^ 64) : (coinsBelow N).Nodup := by
  refine List.nodup_flatMap.mpr ⟨fun a ha => ?_, List.Pairwise.imp_of_mem (fun {a b} ha hb ne => ?_) List.nodup_range⟩
  · refine (List.nodup_range).map_on fun x hx y hy h => ?_
    exact ofNat_inj (by have := List.mem_range.mp hx; omega) (by have := List.mem_range.mp hy; omega)
      (congrArg F128.hi h)
  · intro x hx hy
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
    obtain ⟨_, _, h⟩ := List.mem_map.mp hy
    exact ne (ofNat_inj (by have := List.mem_range.mp ha; omega) (by have := List.mem_range.mp hb; omega)
      (congrArg F128.lo h).symm)

theorem coinList_nodup : coinList.Nodup := coinsBelow_nodup _ le_rfl

/-- Of the first n·b numbers, n leave the remainder v mod b. -/
theorem hits_mod (b v : ℕ) (hv : v < b) : ∀ n, hits (List.range (n * b)) (fun a => a % b = v) = n
  | 0 => by simp [hits]
  | n + 1 => by
    rw [Nat.succ_mul, List.range_add, hits_append, hits_mod b v hv n, hits_map,
      hits_congr _ (F := fun y => y = v) fun y hy => by
        rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (List.mem_range.mp hy)],
      hits_range_card, filter_eq']
    simp [hv]

/-- The coins below N = n·2^t, t ≤ 64: their low bits leave each remainder below 2^t on n·N of them. -/
theorem coinsBelow_uniform (n t : ℕ) (ht : t ≤ 64) (v : ℕ) (hv : v < 2 ^ t) :
    hits (coinsBelow (n * 2 ^ t)) (fun x => low x % 2 ^ t = v) = n * (n * 2 ^ t) := by
  rw [coinsBelow, hits_reads _ _ (n * 2 ^ t) (fun a => a % 2 ^ t = v) _ (fun _ => by simp) fun a c hc => ?_]
  · rw [hits_mod _ v hv]
  · obtain ⟨_, _, rfl⟩ := List.mem_map.mp hc
    simp only [low, UInt64.toNat_ofNat']
    rw [Nat.mod_mod_of_dvd _ (pow_dvd_pow 2 ht)]

/-- **The deployed coins' low bits are uniform** below 2^t, for every t ≤ 64. -/
theorem coinList_uniform : ∀ t ≤ 64, ∀ v < 2 ^ t,
    hits coinList (fun x => low x % 2 ^ t = v) * 2 ^ t = coinList.length := by
  intro t ht v hv
  have hsplit : (2 : ℕ) ^ 64 = 2 ^ (64 - t) * 2 ^ t := by rw [← pow_add, Nat.sub_add_cancel ht]
  rw [coinList_length, coinList, hsplit, coinsBelow_uniform _ _ ht v hv, show (128 : ℕ) = 64 + 64 from rfl,
    pow_add, hsplit]
  ring

theorem levelOf_prop (P : Level → Prop) (m l : Nat) (h0 : P noLevel) (h : ∀ j < levelsAt m, P (levelAt m j)) :
    P (levelOf m l) := by
  by_cases hl : l < levelsAt m
  · rw [levelOf, schedule_getD m l hl]; exact h l hl
  · rw [levelOf, List.getD, List.getElem?_eq_none (by simp [schedule]; omega)]
    exact h0

/-- Every level's rows of a schedule at m ≤ 35 number at most 2^64. -/
theorem levelOf_d_le (m l : ℕ) (hm : m ≤ 35) : (levelOf m l).d ≤ 64 := by
  have h7 : levelsAt m ≤ 7 := by unfold levelsAt; split_ifs <;> omega
  apply levelOf_prop (fun lv => lv.d ≤ 64) m l (by simp [Level.d])
  intro j hj
  simp only [levelAt, Level.d]; split_ifs <;> omega

/-- **The deployed coins' low bits are uniform** below 2^d, d any level's of a schedule at m ≤ 35. -/
theorem coinList_uniformAt (m l : ℕ) (hm : m ≤ 35) : ∀ t ≤ (levelOf m l).d, ∀ v < 2 ^ t,
    hits coinList (fun x => low x % 2 ^ t = v) * 2 ^ t = coinList.length :=
  fun t ht => coinList_uniform t (ht.trans (levelOf_d_le m l hm))

end Constructions.FlockTyped.Deployed
