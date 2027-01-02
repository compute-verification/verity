module

public import Proofs.Constructions.FlockTyped.TranscriptSimulation

/-! Complete a stopped transcript by trying public challenge suffixes.
Only draws preceding the last delivered reply need to stay fixed. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

theorem drawsBeforeSend_mono (ts : List Move) {i j : Nat} (h : i ≤ j) :
    drawsBeforeSend ts i ≤ drawsBeforeSend ts j := by
  induction ts generalizing i j with
  | nil => exact Nat.le_refl _
  | cons m ts ih =>
    cases m with
    | draw => exact Nat.add_le_add_left (ih h) _
    | send =>
      cases i with
      | zero => exact Nat.zero_le _
      | succ i =>
        cases j with
        | zero => omega
        | succ j => exact ih (Nat.le_of_succ_le_succ h)

/-- For n delivered replies, the number of verifier draws on which they can depend. -/
def usedDraws (ts : List Move) : Nat → Nat
  | 0 => 0
  | n + 1 => drawsBeforeSend ts n

theorem take_usedDraws (ts : List Move) (n : Nat) (x y : List Message) :
    x.take (usedDraws ts n) = y.take (usedDraws ts n) ↔
      ∀ k < n, x.take (drawsBeforeSend ts k) = y.take (drawsBeforeSend ts k) := by
  cases n with
  | zero => simp [usedDraws]
  | succ n =>
    exact ⟨fun h k hk => take_prefix (drawsBeforeSend_mono ts (Nat.le_of_lt_succ hk)) h,
      fun h => h n (Nat.lt_succ_self _)⟩

variable {E : Type} (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits)
  (back : ∀ e, coin.decode (coin.encode e) = some e)
  {S : Constraints}

/-- Keep j draws from c and read the remaining draws from d. -/
def spliceDraws (j : Nat) (c d : FitCoins (E := E) S) (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) : FitCoins (E := E) S :=
  let ds := (maskedSessionDraws coin numberBits c.1).take j ++ (maskedSessionDraws coin numberBits d.1).drop j
  ⟨((Draws.maskedSession (Format.number coin numberBits) S).all ds.flatten).getD c.1, by
    obtain ⟨e, fit, eq⟩ := (mixes_maskedSession coin numberBits S).2 c.1 d.1 c.2 d.2 j
    dsimp only [ds]
    rw [← eq, Draws.maskedSession_back coin numberBits long back S e fit]
    exact fit⟩

theorem spliceDraws_eq (j : Nat) (c d : FitCoins (E := E) S) :
    maskedSessionDraws coin numberBits (spliceDraws coin numberBits j c d long back).1 =
      (maskedSessionDraws coin numberBits c.1).take j ++ (maskedSessionDraws coin numberBits d.1).drop j := by
  obtain ⟨e, fit, eq⟩ := (mixes_maskedSession coin numberBits S).2 c.1 d.1 c.2 d.2 j
  simp only [spliceDraws, ← eq, Draws.maskedSession_back coin numberBits long back S e fit, Option.getD_some]

variable [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E]
  (pinned : Fin 7 → E) (packing : Packing E) (sl : MaskSlot)

/-- The last reply fixes exactly the prefix needed by the causal proof. -/
def completeFrom (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (pinned : Fin 7 → E) (packing : Packing E)
    (sl : MaskSlot) (c d : FitCoins (E := E) S) : FitCoins (E := E) S :=
  let ts := maskedSessionTurns S numberBits
  let j := usedDraws ts (sentBefore ts (c.1.stopsAt pinned packing sl numberBits))
  spliceDraws coin numberBits j c d long back

theorem completeFrom_preserves (c d : FitCoins (E := E) S) :
    PreservesReplies coin numberBits pinned packing sl c.1
      (completeFrom coin numberBits long back pinned packing sl c d).1 := by
  apply (take_usedDraws _ _ _ _).mp
  unfold completeFrom
  rw [spliceDraws_eq]
  generalize usedDraws _ _ = j
  by_cases h : j ≤ (maskedSessionDraws coin numberBits c.1).length
  · rw [List.take_append_of_le_length (by simp [h]), List.take_take, Nat.min_self]
  · have len := (mixes_maskedSession coin numberBits S).1 c.1 d.1 c.2 d.2
    rw [List.drop_eq_nil_of_le (by omega), List.append_nil, List.take_take, Nat.min_self]

theorem completeFrom_eq (c d : FitCoins (E := E) S)
    (same : PreservesReplies coin numberBits pinned packing sl c.1 d.1) :
    completeFrom coin numberBits long back pinned packing sl c d = d := by
  have eq := (take_usedDraws _ _ _ _).mpr same
  apply Subtype.ext
  simp only [completeFrom, spliceDraws, eq, List.take_append_drop,
    Draws.maskedSession_back coin numberBits long back S d.1 d.2, Option.getD_some]

/-- Try public suffixes until a session runs to completion. Always try the
original draws first, so a failed search costs at most the original stop probability. -/
def trySuffixes (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (pinned : Fin 7 → E) (packing : Packing E)
    (sl : MaskSlot) (refs : List (FitCoins (E := E) S)) (c : FitCoins (E := E) S) : FitCoins (E := E) S :=
  let fill := completeFrom coin numberBits long back pinned packing sl c
  match (c :: refs).find? (fun d => !(fill d).1.stops packing pinned sl) with
  | some d => fill d
  | none => c

theorem trySuffixes_preserves (refs : List (FitCoins (E := E) S)) (c : FitCoins (E := E) S) :
    PreservesReplies coin numberBits pinned packing sl c.1
      (trySuffixes coin numberBits long back pinned packing sl refs c).1 := by
  unfold trySuffixes
  dsimp only
  split
  · exact completeFrom_preserves coin numberBits long back pinned packing sl c _
  · exact fun _ _ => rfl

theorem trySuffixes_stops (refs : List (FitCoins (E := E) S)) (c : FitCoins (E := E) S) :
    (trySuffixes coin numberBits long back pinned packing sl refs c).1.stops packing pinned sl = true ↔
      ∀ d ∈ c :: refs, (completeFrom coin numberBits long back pinned packing sl c d).1.stops packing pinned sl = true := by
  let fill := completeFrom coin numberBits long back pinned packing sl c
  let ok := fun d => !(fill d).1.stops packing pinned sl
  have self : fill c = c := completeFrom_eq _ _ _ _ _ _ _ _ _ (fun _ _ => rfl)
  unfold trySuffixes
  dsimp only
  cases h : (c :: refs).find? (fun d => !(completeFrom coin numberBits long back pinned packing sl c d).1.stops packing pinned sl) with
  | none =>
    have all := List.find?_eq_none.mp h
    change ∀ d ∈ c :: refs, ¬ ok d = true at all
    simp only [ok, Bool.not_eq_true', Bool.not_eq_false] at all
    exact iff_of_true (by simpa only [self] using all c List.mem_cons_self) all
  | some d =>
    have good := List.find?_some h
    change ok d = true at good
    simp only [ok, Bool.not_eq_true'] at good
    exact iff_of_false (Bool.eq_false_iff.mp good) (fun all => Bool.noConfusion
      (good.symm.trans (all d (List.mem_of_find?_eq_some h))))

/-- With exhaustive public references, failure means precisely that no
live response has the challenge prefix required by this simulation.
This makes no claim that another simulator would need a live response. -/
theorem trySuffixes_exact (refs : List (FitCoins (E := E) S))
    (covers : ∀ d, d ∈ refs) (c : FitCoins (E := E) S) :
    (trySuffixes coin numberBits long back pinned packing sl refs c).1.stops packing pinned sl = false ↔
      ∃ d : FitCoins (E := E) S, PreservesReplies coin numberBits pinned packing sl c.1 d.1 ∧
        d.1.stops packing pinned sl = false := by
  constructor
  · exact fun live => ⟨_, trySuffixes_preserves coin numberBits long back pinned packing sl refs c, live⟩
  · rintro ⟨d, same, live⟩
    apply Bool.eq_false_iff.mpr
    intro stopped
    have h := (trySuffixes_stops coin numberBits long back pinned packing sl refs c).mp stopped d
      (List.mem_cons_of_mem _ (covers d))
    rw [completeFrom_eq coin numberBits long back pinned packing sl c d same, live] at h
    contradiction

end Constructions.FlockTyped
