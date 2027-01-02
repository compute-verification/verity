module

public import Proofs.Constructions.FlockTyped.ConversationSound
public import Proofs.Constructions.FlockTyped.OpeningFirstSample

/-! Distinct tables have distinct packed messages. The level-zero list bound therefore
also bounds every list of distinct nearby tables. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

section tables
variable {E : Type} [Field E] (packing : Packing E) (ω : Nat → E)

/-- **Distinct tables pack apart**: where reading a packed element's bits gives the bits, two distinct tables' packed
    tables differ at an entry below 2^(m − 7). -/
theorem packed_ne (S : Constraints) (facts : PackingFacts packing) (z z' : Table S) (h : z ≠ z') :
    ∃ y < 2 ^ (S.m - 7),
      packed packing.pack (⟨z, []⟩ : Witness S) y ≠ packed packing.pack (⟨z', []⟩ : Witness S) y := by
  obtain ⟨a, b, hab⟩ : ∃ a b, z a b ≠ z' a b := by
    by_contra hn
    simp only [not_exists, not_not] at hn
    exact h (funext fun a => funext fun b => hn a b)
  let n := a.val * 2 ^ S.kLog + b.val
  have hb := b.isLt
  have ha := a.isLt
  have hdiv : n / 2 ^ S.kLog = a.val := by
    simp only [n]
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt hb, Nat.zero_add]
  have hmod : n % 2 ^ S.kLog = b.val := by
    simp only [n]
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]
  have hn : n < 2 ^ S.m := by
    have : n < 2 ^ S.blocksLog * 2 ^ S.kLog := by
      simp only [n]
      calc a.val * 2 ^ S.kLog + b.val < a.val * 2 ^ S.kLog + 2 ^ S.kLog := by omega
        _ = (a.val + 1) * 2 ^ S.kLog := by ring
        _ ≤ 2 ^ S.blocksLog * 2 ^ S.kLog := Nat.mul_le_mul_right _ ha
    rwa [← pow_add] at this
  have bitAt : ∀ t : Table S, bit t n = t a b := fun t => by
    unfold bit
    have hd : n / 2 ^ S.kLog < 2 ^ S.blocksLog := by rw [hdiv]; exact ha
    simp only [hd, ↓reduceDIte]
    congr 1
    · exact Fin.ext hdiv
    · exact Fin.ext hmod
  refine ⟨n / 128, ?_, fun he => hab ?_⟩
  · have hm : 2 ^ S.m = 2 ^ (S.m - 7) * 128 ∨ S.m < 7 := by
      by_cases h7 : 7 ≤ S.m
      · exact .inl (by rw [show (128 : Nat) = 2 ^ 7 by norm_num, ← pow_add, Nat.sub_add_cancel h7])
      · exact .inr (by omega)
    rcases hm with hm | hm
    · rw [hm] at hn
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hn)
    · have : 2 ^ S.m ≤ 2 ^ 6 := Nat.pow_le_pow_right (by norm_num) (by omega)
      have : n / 128 = 0 := Nat.div_eq_of_lt (by omega)
      rw [this]; exact Nat.two_pow_pos _
  · have hv := congrArg (fun e => packing.bit e ⟨n % 128, Nat.mod_lt _ (by norm_num)⟩) he
    simp only [packed, facts.bit_pack, Nat.div_add_mod] at hv
    rwa [bitAt, bitAt] at hv

/-- **The list size on tables from `ListSize` at level 0**: at 22 ≤ m ≤ 35, distinct tables whose level-0 codewords
    are each within `rad 0` of a word number at most `L 0`. Hypotheses by kind. Of the parameters: `h1`, `h2`, `facts`.
    The list bound is supplied by `size`. -/
theorem size_of_listSize (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (facts : PackingFacts packing)
    (rad L : Nat → Nat) (size : ListSize packing ω S rad L) (w : Nat → List Word) (zs : List (Table S))
    (nd : zs.Nodup)
    (near : ∀ z ∈ zs, hits (List.range (2 ^ ((schedule S.m).getD 0 noLevel).d))
      (fun q => w q ≠ codeword packing ω S z q) ≤ rad 0) : zs.length ≤ L 0 := by
  have hs := schedule_shape S.m h1 h2
  have l0 : levelOf S.m 0 = levelAt S.m 0 := schedule_getD _ 0 (by omega)
  have hN : (levelOf S.m 0).cols + (levelOf S.m 0).lanes = S.m - 7 := by
    rw [l0]; simp only [levelAt, ↓reduceIte]; omega
  rw [← List.length_map (fun z => packed packing.pack (⟨z, []⟩ : Witness S))]
  refine size 0 (Nat.zero_le _) w _ ?_ ?_
  · refine List.Pairwise.map _ (fun z z' hzz => ?_) nd
    rw [hN]
    exact packed_ne packing S facts z z' hzz
  · intro g hg
    obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hg
    exact near z hz

end tables

end Constructions.FlockTyped
