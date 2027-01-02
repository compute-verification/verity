module

public import Proofs.Constructions.FlockTyped.MaskedCosts
import security.Proofs.Counting

/-! Fix the extractor's reruns. Only the row error still depends on them. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

def InvalidPads {Digest : Type} {S : Constraints} (second : Bool)
    (pads : LinkPoints F128 S → MaskedCoins F128 S → Fin (padCount S) → F128)
    (c : MaskedSessionCoins F128 S) (m : MaskedSessionResponse Digest F128 S) : Prop :=
  let k := if second then c.second else c.first
  let u := if second then m.second else m.first
  let h := pads c.points (if second then c.first else c.second)
  ¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
     ∀ e ∈ maskedRows lagrange skip pinned packing (link S c.points) u.covered u.inner.c k.plain k.pair,
       e.1.eval h = e.2.eval h)

private theorem count_four {α : Type} (xs : List α) {bad a b c d : α → Prop} {C D : ℕ}
    (hc : hits xs c ≤ C) (hd : hits xs d ≤ D)
    (cover : ∀ x ∈ xs, bad x → a x ∨ b x ∨ c x ∨ d x) :
    hits xs bad ≤ hits xs a + (hits xs b + (C + D)) := by
  refine (hits.mono_mem xs cover).trans ?_
  exact (hits.split xs (fun _ h => h)).trans (Nat.add_le_add le_rfl
    ((hits.split xs (fun _ h => h)).trans (Nat.add_le_add le_rfl
      ((hits.split xs (fun _ h => h)).trans (Nat.add_le_add hc hd)))))

noncomputable def maskedAlgebraCost (S : Constraints) (N : ℕ) :=
  maskedHandoverCost S coinList (maskedRadius S) (listAt S) (lanesBound S) N +
    maskedEarlyCost S coinList N

theorem masked_count {Digest : Type} [Inhabited Digest] [DecidableEq Digest]
    {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
    (decodes : DecodeCorrect D eval commit constraints decode)
    (s : DecidedStatement D commit) (padding : F128) (second : Bool)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F128)
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : MaskedSessionResponse Digest F128 (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (large : 25 ≤ (constraints s).m) (small : (constraints s).m ≤ 35)
    (later : Bool × Fin (levelsAt (constraints s).m - 1) →
      MaskedSessionCoins F128 (constraints s) → List (Entry Digest))
    (stable : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b)
    (pads : LinkPoints F128 (constraints s) → MaskedCoins F128 (constraints s) →
      Fin (padCount (constraints s)) → F128)
    (seed : List (MaskedSessionCoins F128 (constraints s))) (fits : ∀ c ∈ seed, c.Fit) :
    let S := constraints s
    let cs := everyMaskedSession coinList S
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let pass := fun c m => maskedFlock D commit constraints lagrange skip pinned packing omega padding
      node leaf tauLeaf saltBits point low s m c = true
    let lv := fun l => (hiddenSchedule S.m).getD l noLevel
    let size := fun l => 2 ^ (lv l).lanes + if l = 0 then extraLanes else 0
    let root := seed.flatMap fun c => maskedEntries low c (run c)
    let rep := if second then 1 else 0
    hits cs (fun c => ∃ m, run c = some m ∧ pass c m ∧
      ¬ ∃ a, (maskedExtractor node leaf saltBits padding rep (decode s) seed).extract
        (fun t => (t, run t)) = some a ∧ Relation D eval commit s.toCircuitStatement a) ≤
      hits cs (fun c => ∃ m, run c = some m ∧ pass c m ∧ InvalidPads second pads c m) +
      (hits cs (fun c => ∃ r, ∃ l < (hiddenSchedule S.m).length,
        rowDisagrees node leaf saltBits (lv l) (size l) l
          (maskedPools root later c r l) (laterEntries low r c (run c))) +
       maskedAlgebraCost S cs.length) := by
  intro S cs run pass lv size root rep
  let word := fun cap => recoveredWord node leaf saltBits cap (lv 0) (size 0) root
  have many : 0 < coinList.length := by rw [coinList_length]; positivity
  have big : 22 ≤ S.m := Nat.le_trans (by decide : 22 ≤ 25) large
  have early := masked_early_count coin bits digest width large small coinList coinList_nodup many
    padding second pads word σ d shape run
    (fun c m => masked_sent_reads coin bits digest width D commit constraints s σ c d m shape)
  have fold := masked_handover_count coin bits digest width lagrange skip pinned packing omega padding
    node leaf tauLeaf saltBits point low (maskedRadius S) (listAt S) (lanesBound S)
    D commit constraints s σ d shape coinList many coinList_nodup later stable big small
    (masked_lists S big small) (masked_folds S big small) (fun l _ => coinList_uniformAt S.m l small)
    second root
  refine count_four cs fold early ?_
  rintro c mem ⟨m, parsed, ok, fail⟩
  rcases masked_extract D eval commit constraints decode decodes s padding second node leaf tauLeaf
    saltBits point coin bits digest width σ d shape seed fits c (fit_maskedSession mem) m
    large small (maskedRadius S) later pads parsed ok fail with pad | rows | level | rest
  · exact .inl ⟨m, parsed, ok, pad⟩
  · exact .inr (.inl ⟨second, rows⟩)
  · exact .inr (.inr (.inl ⟨m, parsed, ok, level⟩))
  · exact .inr (.inr (.inr ⟨m, parsed, rest⟩))

end Constructions.FlockTyped.Deployed
