module

public import Proofs.Constructions.FlockTyped.MaskedCount
import Proofs.Constructions.FlockTyped.SessionSupport
import security.Proofs.Transfer.Finite

/-! Average over the extractor's independent reruns. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

private theorem sum_trials {α β : Type} (cs : List α) (seeds : List β)
    {bad rows : α × β → Prop} {pad cost : ℕ}
    (each : ∀ seed ∈ seeds, hits cs (fun c => bad (c, seed)) ≤
      pad + (hits cs (fun c => rows (c, seed)) + cost)) :
    hits (Transfer.pairs cs seeds) bad ≤
      seeds.length * (pad + cost) + hits (Transfer.pairs cs seeds) rows := by
  rw [Transfer.pairs, hits.columns, hits.columns]
  refine (sum_le seeds (g := fun seed => pad + cost + hits cs (fun c => rows (c, seed))) ?_).trans_eq ?_
  · intro seed mem
    exact (each seed mem).trans_eq (by rw [Nat.add_comm _ cost, Nat.add_assoc])
  · rw [sum_add, sum_const]

theorem masked_trials {Digest : Type} [Inhabited Digest] [DecidableEq Digest]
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
    (n : ℕ) (pos : 0 < n) (error : ℝ) :
    let S := constraints s
    let cs := everyMaskedSession coinList S
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let pass := fun c m => maskedFlock D commit constraints lagrange skip pinned packing omega padding
      node leaf tauLeaf saltBits point low s m c = true
    let lv := fun l => (hiddenSchedule S.m).getD l noLevel
    let size := fun l => 2 ^ (lv l).lanes + if l = 0 then extraLanes else 0
    let answers := fun c => maskedEntries low c (run c)
    let root := fun seed : List (MaskedSessionCoins F128 S) => seed.flatMap answers
    let rep := if second then 1 else 0
    let seeds := seqs cs n
    let trials := Transfer.pairs cs seeds
    (hits cs (fun c => ∃ i : Bool × Fin (levelsAt S.m - 1),
      rowDisagrees node leaf saltBits (lv (i.2.val + 1)) (2 ^ (lv (i.2.val + 1)).lanes)
        (i.2.val + 1) (later i c) (laterEntries low i.1 c (run c))) : ℝ) ≤ error * cs.length →
    (hits trials (fun t => ∃ m, run t.1 = some m ∧ pass t.1 m ∧
      ¬ ∃ a, (maskedExtractor node leaf saltBits padding rep (decode s) t.2).extract
        (fun c => (c, run c)) = some a ∧ Relation D eval commit s.toCircuitStatement a) : ℝ) ≤
      ↑(seeds.length * (hits cs (fun c => ∃ m, run c = some m ∧ pass c m ∧ InvalidPads second pads c m)
        + maskedAlgebraCost S cs.length)) +
      ((error + ((2 ^ (lv 0).d : ℕ) : ℝ) / (Real.exp 1 * n)) * trials.length +
        hits trials (fun t => (findRowCollision node leaf saltBits (lv 0) (size 0) 0
          (root t.2) (answers t.1)).isSome)) := by
  intro S cs run pass lv size answers root rep seeds trials bound
  have many : coinList ≠ [] := List.length_pos_iff.mp (by rw [coinList_length]; positivity)
  obtain ⟨first, hf⟩ := List.exists_mem_of_ne_nil _ (masked_session_ne_nil many S)
  let phase := maskedSessionPhase coin bits digest width S
  let cap := (phase.sent d σ first).root
  have fixed (c : MaskedSessionCoins F128 S) (r) (fit : c.Fit) (parsed : run c = some r) :
      r.root = cap ∧ r.first.covered.opening.Shaped S.m ∧ r.second.covered.opening.Shaped S.m := by
    rw [← masked_sent_reads coin bits digest width D commit constraints s σ c d r shape parsed]
    exact ⟨masked_root_fixed coin bits digest width σ d c first fit (fit_maskedSession hf),
      (maskedSessionPhase_shaped ..).mp (phase.fill_shaped d _ shape)⟩
  have rows := masked_with_root run cap fixed low node leaf saltBits coinList n pos later error bound
  refine le_trans ?_ (add_le_add_right rows _)
  rw [← Nat.cast_add]
  apply Nat.cast_le.mpr
  refine sum_trials cs seeds ?_
  intro seed mem
  exact masked_count D eval commit constraints decode decodes s padding second node leaf tauLeaf
    saltBits point coin bits digest width σ d shape large small later stable pads seed
    fun c hc => fit_maskedSession (((mem_seqs cs).mp mem).2 c hc)

end Constructions.FlockTyped.Deployed
