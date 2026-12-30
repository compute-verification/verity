import Proofs.Constructions.FlockTyped.ConversationSound
import Proofs.Constructions.FlockTyped.OpeningFirstSample

/-! The list size on tables that `conversation_sound_exhaustive` takes, from `ListSize` at level 0 (`size_of_listSize`):
a table's level-0 codeword is the code's row of its packed table, and distinct tables pack to tables that differ on
level 0's entries (`packed_ne`, where reading a packed element's bits gives the bits). With it, the exhaustive
soundness at `ListSize` (`conversation_sound_exhaustive_listSize`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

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
    A `Prop` still to be proved: `size` (`ListSize`). -/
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

section front
variable {E Digest : Type} [Field E] [CharP E 2] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **Flock's soundness on its conversation, for any prover, with an extractor whose running time is not bounded, at
    `ListSize`**: `conversation_sound_exhaustive` with its list size on tables from `ListSize` at level 0
    (`size_of_listSize`), the radius `rad 0` and the list `L 0`. It is NOT knowledge soundness with an efficient
    extractor: the witness is extracted by a search over every table. Hypotheses by kind. Of the statement: `decodes`.
    Of the parameters: `h1`, `h2`, `none`, `indep`, `P`, `facts`. Of the draws: `nodup`, `fit`, `front`, `link`.
    `Prop`s still to be proved: `size` (`ListSize`) and `openingSound` at the run of every prover σ. -/
theorem conversation_sound_exhaustive_listSize (s : DecidedStatement D commit) (rad L : Nat → Nat) (elements : List E)
    (openings : List (OpeningCoins E)) (seeds : List (List (SessionCoins E (constraints s)))) (e : Errors)
    (decodes : DecodeCorrect D eval commit constraints decode)
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → E) (W O V : Fin 64 → Polynomial E) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing) (size : ListSize packing ω (constraints s) rad L)
    (nodup : elements.Nodup) (fit : ∀ oc ∈ openings, oc.Fit (constraints s))
    (front : frontBound (constraints s) elements.length * openings.length ≤ e.zerocheck + e.lincheck + e.ringSwitch)
    (link : (24 + (constraints s).blocksLog) * elements.length ^ (23 + (constraints s).blocksLog) *
      elements.length ^ (24 + (constraints s).blocksLog) ≤ e.link)
    (openingSound : ∀ σ, OpeningSound lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) (rad 0)
      ((Transfer.pairs (frontCoinDraws elements (constraints s)) openings).map fun (t, oc) => frontCoins oc t)
      e.opening) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D eval commit constraints lagrange skip pinned
      packing ω node leaf saltBits low s (draws (draws elements (24 + (constraints s).blocksLog)) 2)
      ((Transfer.pairs (frontCoinDraws elements (constraints s)) openings).map fun (t, oc) => frontCoins oc t) seeds
      (fun _ => True) e (L 0) :=
  conversation_sound_exhaustive coin numberBits digest digestBits D eval commit constraints decode lagrange skip pinned
    packing ω node leaf saltBits low s (rad 0) (L 0) elements openings seeds e decodes (by omega) none indep d W O V P
    facts
    (size_of_listSize packing ω (constraints s) h1 h2 facts rad L size) nodup fit front link openingSound

end front

end Constructions.FlockTyped
