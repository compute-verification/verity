import constructions.ForcedReads.Point
import constructions.ForcedReads.Numbers

/-! The parameter point's two figures in a reader's units, each one statement: 96 GiB of memory (3·2^20
    blocks of 2^18 bits), at most 2^64 passes, 2^19 reads sampled a pass, at most 2^19 pairs decoded a
    pass, the error over all passes, and the share of memory a pass that is not short loads. Beside each,
    a reading it does not give, proved false at a point. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

/-- The memory: 96 GiB, in bits, is 3·2^20 blocks of 2^18 bits. -/
theorem memory_bits : 96 * 2^30 * 8 = 3 * 2^20 * 2^18 := by decide

/-- The share's arithmetic, off `loadsFew` at the parameter point. -/
private theorem unloaded {d young space loads b F R o g : Nat} (le : R ≤ 3 * 2^20) (opened : o ≤ 2^19)
    (notFew : ¬ b * loads < 2^18 * d - space - b*F - (40*(R + o) + 2^18*767 + 170))
    (blocks : d + young = 3 * 2^20) (work : b * F * g ≤ 67 * (96 * 2^30 * 8))
    (dynamic : young * 4 * 300000 ≤ g * 4 * (3 * 2^20)) :
    2^18 * young + b * F + (40*(3 * 2^20 + 2^19) + 2^18*767 + 170) + space + b * loads ≥ 96 * 2^30 * 8 := by
  have := Nat.mul_le_mul_left 40 (Nat.add_le_add le opened)
  omega

set_option maxRecDepth 100000 in
/-- **3.05%: what an accepted pass loads, and how often it fails.** Memory of 96 GiB (3·2^20 blocks
    of 2^18 bits), at most 2^64 passes, 2^19 = 4096·128 reads sampled a pass, at most 2^19 pairs decoded
    a pass, digests and seeds of 256 bits, under 2^40 steps a pass. The executions on which the run is
    short (`runShort`) are at most 2^-62 of all, and κ more, those on which the finder `runCollision`
    returns a break. On every other execution, in an accepted run no pass is short (`loadsFew` false); in
    such a pass, with the forward calls' bits
    at most 67/4500 of memory's (an encode of all memory 4.5 s, a pass 67 ms) and the young blocks at
    most 1/4 · 18/300 of memory (a re-key period of 18 s, a quarter of memory with lifetime 5 minutes),
    the bits of memory the device does not load are at most `space` and 3.05% of memory. Hypotheses
    as in `point`, by kind as in `headline_rules`. -/
theorem figure_3_05 {N n R k Load space b κ : Nat} (le : R ≤ 3 * 2^20) (events : List (List Event))
    (few : events.length ≤ 2^64)
    (dev : List (Pass R (2^256) (2^256)) → Device (N*n) R (2^256) (2^(2^18)) (2^256) k Load space b)
    (H0 : Fin (2^256) × Fin (2^(2^18)) → Fin (2^256)) (commit : Nat → Nat → Nat)
    (reveal : List (Pass R (2^256) (2^256)) → Oracles (N*n) (2^(2^18)) R (2^256) → Nat → List Nat)
    (coins C O : Nat) (slots : 0 < N*n)
    (F : Nat)
    (sched : Nat → Timed) (scheduled : ∀ p, (sched p).map (·.2) = upTo events p)
    (sorted : ∀ p, (sched p).Pairwise fun x y => x.1 ≤ y.1) {P T : Nat} (time : Nat → Nat) (horizon : ∀ p, time p ≤ T)
    (expire : ∀ p, KeysExpire (sched p) P T)
    (hard : ∀ h, (dev h).Hardware (upTo events h.length) (keyCount (events.take h.length).flatten))
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (count : ∀ h, (dev h).steps+1 ≤ 2^40)
    (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots)
    (decodable : ∀ h, ∀ σ ∈ (dev h).opens, Current (sched h.length) (time h.length) n σ)
    (opened : ∀ h, (dev h).opens.length ≤ 2^19)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (starts : events.flatten.head? ≠ some .read) (wide : R^(2^19) ≤ coins) (pos : 0 < b)
    (succeeds : hits ((tables (N*n) (2^(2^18))).flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M))
      (Finder.Finds (runCollision events dev H0 commit reveal C O slots)) ≤ κ) :
    let runs := (tables (N*n) (2^(2^18))).flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M)
    runs.countP (fun w => runShort events dev H0 commit reveal (2^19) coins C O slots (fun h => declaredCredit P n sched time h.length) (2^18) F 40 767 170 w.1 w.2) *
        2^62 ≤ runs.length + κ * 2^62 ∧
    ∀ h z es cr x young, loadsFew (dev h) z H0 es slots cr (2^18) F 40 767 170 x = false →
      pairsNamed (posOf es) (slotOf es slots) cr ((dev h).ends z H0 es slots x) + young = 3 * 2^20 →
      b * F * 4500 ≤ 67 * (96 * 2^30 * 8) → young * 4 * 300000 ≤ 18000 * (3 * 2^20) →
      (96 * 2^30 * 8 - b * (deviceCalls (dev h) z H0 es slots x).countP isLoad - space) * 2000 ≤ 61 * (96 * 2^30 * 8) := by
  refine ⟨?_,fun h z es cr x young notFew blocks fw dyn => ?_⟩
  · have v := point le events few dev H0 commit reveal coins C O slots F sched scheduled sorted time horizon
      expire hard work count writer decodable opened reads room starts (by simpa using wide) pos succeeds
    have len : ((tables (N*n) (2^(2^18))).flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M)).length =
        (tables (N*n) (2^(2^18))).length * ((2^256)^R * ((2^256)^R * coins))^events.length := by
      simp only [length_product,length_seqs,passes,length_tables,List.length_range]
    simp only [show 4096*128 = 2^19 by decide] at v
    rw [len]
    generalize List.countP _ _ = G at v ⊢
    replace v := less v
    refine charge ?_
    generalize G - κ = G at v ⊢
    generalize events.length = P at v few
    generalize (tables (N*n) (2^(2^18))).length * ((2^256)^R * ((2^256)^R * coins))^P = T at v ⊢
    have e : (2:Nat)^126 = 2^62 * 2^64 := by rw [← Nat.pow_add]
    refine Nat.le_of_mul_le_mul_right (c := 2^64) ?_ (Nat.pow_pos (by decide))
    calc G * 2^62 * 2^64 = G * 2^126 := by rw [e,Nat.mul_assoc]
      _ ≤ P * T := v
      _ ≤ 2^64 * T := Nat.mul_le_mul_right _ few
      _ = T * 2^64 := Nat.mul_comm ..
  · simp only [loadsFew,decide_eq_false_iff_not] at notFew
    have := unloaded le (opened h) notFew blocks (g := 4500) fw (by omega)
    omega

set_option maxRecDepth 100000 in
/-- Must not conclude from `figure_3_05` that a pass loads 96.95% of memory: `space` is not small. A
    pass that carries all of memory loads nothing and meets every hypothesis of its second half. -/
theorem not_without_space : ¬ ∀ d young space loads b F : Nat,
    ¬ b * loads < 2^18 * d - space - b*F - (40*(3 * 2^20 + 2^19) + 2^18*767 + 170) → d + young = 3 * 2^20 →
    b * F * 4500 ≤ 67 * (96 * 2^30 * 8) → young * 4 * 300000 ≤ 18000 * (3 * 2^20) →
    (96 * 2^30 * 8 - b * loads) * 2000 ≤ 61 * (96 * 2^30 * 8) := fun all => by
  have := all (3 * 2^20) 0 (96 * 2^30 * 8) 0 1 0 (by omega) rfl (by omega) (by omega)
  omega

set_option maxRecDepth 100000 in
/-- **11%: the same at the existing codec**, 32 s an encode, so a re-key period of 128 s: the forward
    calls' bits at most 67/32000 of memory's and the young blocks at most 1/4 · 128/300 of memory; the
    bits not loaded are at most `space` and 11% of memory. The error is `figure_3_05`'s. -/
theorem figure_11 {N n R k Load space b κ : Nat} (le : R ≤ 3 * 2^20) (events : List (List Event))
    (few : events.length ≤ 2^64)
    (dev : List (Pass R (2^256) (2^256)) → Device (N*n) R (2^256) (2^(2^18)) (2^256) k Load space b)
    (H0 : Fin (2^256) × Fin (2^(2^18)) → Fin (2^256)) (commit : Nat → Nat → Nat)
    (reveal : List (Pass R (2^256) (2^256)) → Oracles (N*n) (2^(2^18)) R (2^256) → Nat → List Nat)
    (coins C O : Nat) (slots : 0 < N*n)
    (F : Nat)
    (sched : Nat → Timed) (scheduled : ∀ p, (sched p).map (·.2) = upTo events p)
    (sorted : ∀ p, (sched p).Pairwise fun x y => x.1 ≤ y.1) {P T : Nat} (time : Nat → Nat) (horizon : ∀ p, time p ≤ T)
    (expire : ∀ p, KeysExpire (sched p) P T)
    (hard : ∀ h, (dev h).Hardware (upTo events h.length) (keyCount (events.take h.length).flatten))
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (count : ∀ h, (dev h).steps+1 ≤ 2^40)
    (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots)
    (decodable : ∀ h, ∀ σ ∈ (dev h).opens, Current (sched h.length) (time h.length) n σ)
    (opened : ∀ h, (dev h).opens.length ≤ 2^19)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (starts : events.flatten.head? ≠ some .read) (wide : R^(2^19) ≤ coins) (pos : 0 < b)
    (succeeds : hits ((tables (N*n) (2^(2^18))).flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M))
      (Finder.Finds (runCollision events dev H0 commit reveal C O slots)) ≤ κ) :
    let runs := (tables (N*n) (2^(2^18))).flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M)
    runs.countP (fun w => runShort events dev H0 commit reveal (2^19) coins C O slots (fun h => declaredCredit P n sched time h.length) (2^18) F 40 767 170 w.1 w.2) *
        2^62 ≤ runs.length + κ * 2^62 ∧
    ∀ h z es cr x young, loadsFew (dev h) z H0 es slots cr (2^18) F 40 767 170 x = false →
      pairsNamed (posOf es) (slotOf es slots) cr ((dev h).ends z H0 es slots x) + young = 3 * 2^20 →
      b * F * 32000 ≤ 67 * (96 * 2^30 * 8) → young * 4 * 300000 ≤ 128000 * (3 * 2^20) →
      (96 * 2^30 * 8 - b * (deviceCalls (dev h) z H0 es slots x).countP isLoad - space) * 100 ≤ 11 * (96 * 2^30 * 8) := by
  refine ⟨(figure_3_05 le events few dev H0 commit reveal coins C O slots F sched scheduled sorted time horizon
    expire hard work count writer decodable opened reads room starts wide pos succeeds).1,fun h z es cr x young notFew blocks fw dyn => ?_⟩
  simp only [loadsFew,decide_eq_false_iff_not] at notFew
  have := unloaded le (opened h) notFew blocks (g := 32000) fw (by omega)
  omega

set_option maxRecDepth 100000 in
/-- Must not conclude 3.05% at the existing codec: at 32 s an encode, a pass with the most young blocks
    the hypotheses allow, that loads exactly the forced bits, leaves more than 3.05% of memory unloaded. -/
theorem not_3_05_at_32_seconds : ¬ ∀ d young space loads b F : Nat,
    ¬ b * loads < 2^18 * d - space - b*F - (40*(3 * 2^20 + 2^19) + 2^18*767 + 170) → d + young = 3 * 2^20 →
    b * F * 32000 ≤ 67 * (96 * 2^30 * 8) → young * 4 * 300000 ≤ 128000 * (3 * 2^20) →
    (96 * 2^30 * 8 - b * loads - space) * 2000 ≤ 61 * (96 * 2^30 * 8) := fun all => by
  have := all (3 * 2^20 - 335544) 335544 0 (2^18 * (3 * 2^20 - 335544) - (40*(3 * 2^20 + 2^19) + 2^18*767 + 170)) 1 0
    (by omega) (by omega) (by omega) (by omega)
  omega

end Constructions.ForcedReads
