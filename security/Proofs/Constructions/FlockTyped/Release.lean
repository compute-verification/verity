module
public import Proofs.Constructions.FlockTyped.SessionChecks
public import Proofs.Constructions.FlockTyped.MaskedSessionLaw

/-! Masked Flock checks public challenges only when a reply needs them. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
def maskedRepetitionCount (S : Constraints) := (maskedRepFrames S).tests.length

/-- Number of released replies through the pair of sums, before testing
the two blinding challenges. The next reply contains the blinded cap. -/
def beforeBlinding (S : Constraints) :=
  1 + (Network.frontLengths S).length + 2 + (lanesAt S.m 0 - 1) + 1

variable (S : Constraints)

/-- The shared root and the two repetitions precede both openings. -/
def openingIndex := 1 + 2 * maskedRepetitionCount S

theorem maskedFrameCount : (maskedFraming S).tests.length = openingIndex S + 2 := by
  dsimp +instances only [maskedFraming,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.one]
  rw [List.length_append,List.length_singleton,List.length_append,List.length_append]
  change 1 + (_ + (_ + 2)) = _
  unfold openingIndex maskedRepetitionCount
  omega

/-- At the last lincheck challenge the ring switch has sent no slices. -/
def beforeRank := 1 + ((Network.frontLengths S).length - S.claims)

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E]
    (pinned : Fin 7 → E) (packing : Packing E) (sl : MaskSlot)

/-- Check each challenge only when the next reply requires it.
The index is global and base is the number of replies already sent
when this repetition starts. -/
def release (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S) (base k : Nat) : Bool :=
  (decide (k < base + 1) || !(List.finRange (S.m - 13)).any fun i => decide (c.plain.zerocheck.outer i = 1)) &&
  (decide (k < base + beforeRank S) || maskRanked packing pinned S sl (earlier ++ [c])) &&
  (decide (k < base + beforeBlinding S) || independent c.pair) &&
  (decide (k < base + (maskedRepetitionCount S - 1)) || !decide (c.inner.β = 0))

/-- The cap, two repetitions, and two openings. No reply can follow
the second opening or the first public refusal. -/
def releaseReply (c : MaskedSessionCoins E S) (k : Nat) : Bool :=
  decide (k < openingIndex S + 2) &&
    (release S pinned packing sl [] c.first 1 k &&
      release S pinned packing sl [c.first] c.second (1 + maskedRepetitionCount S) k)

private theorem release_of_go (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S)
    (go : c.stopsAfter packing pinned sl earlier = false) (base k : Nat) :
    release S pinned packing sl earlier c base k = true := by
  simp only [MaskedCoins.stopsAfter,MaskedCoins.stops,MaskedCoins.degenerate,
    Bool.or_eq_false_iff,Bool.not_eq_false'] at go
  simp [release,go.1,go.2.1.1,go.2.1.2,go.2.2]

theorem releaseReply_of_go (c : MaskedSessionCoins E S) (k : Nat)
    (go : ¬ c.stops packing pinned sl = true) :
    releaseReply S pinned packing sl c k = true ↔ k < (maskedFraming S).tests.length := by
  rw [Bool.not_eq_true,stops_staged,Bool.or_eq_false_iff] at go
  rw [releaseReply,release_of_go S pinned packing sl _ _ go.1,release_of_go S pinned packing sl _ _ go.2,
    Bool.and_true,Bool.and_true,decide_eq_true_eq,maskedFrameCount]

private theorem release_after (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S)
    (base k : Nat) (done : base + maskedRepetitionCount S ≤ k) :
    release S pinned packing sl earlier c base k = !c.stopsAfter packing pinned sl earlier := by
  have size : beforeBlinding S ≤ maskedRepetitionCount S := by
    unfold beforeBlinding maskedRepetitionCount
    dsimp +instances only [maskedRepFrames,hiddenFrames,id,inferInstance,Format.Framed.map,
      Format.Framed.pair,Format.Framed.many,Format.Framed.one]
    simp [front_tests]
    omega
  have rank : beforeRank S ≤ beforeBlinding S := by unfold beforeRank beforeBlinding; omega
  have first : 1 ≤ beforeRank S := Nat.le_add_right _ _
  rw [release,decide_eq_false (by omega),decide_eq_false (by omega),decide_eq_false (by omega),
    decide_eq_false (by omega)]
  simp only [Bool.false_or,MaskedCoins.stopsAfter,MaskedCoins.stops,MaskedCoins.degenerate,
    Bool.not_or,Bool.not_not,Bool.and_assoc]
  rw [Bool.and_left_comm]

/-- Both final openings are available exactly when neither repetition stopped. -/
theorem releaseReply_opening (c : MaskedSessionCoins E S) (k : Nat)
    (done : openingIndex S ≤ k) (inBounds : k < openingIndex S + 2) :
    releaseReply S pinned packing sl c k = !c.stops packing pinned sl := by
  unfold openingIndex at done
  rw [releaseReply,decide_eq_true inBounds,Bool.true_and,release_after _ _ _ _ _ _ _ _ (by omega),
    release_after _ _ _ _ _ _ _ _ (by omega),stops_staged,Bool.not_or]

end Constructions.FlockTyped.Deployed
