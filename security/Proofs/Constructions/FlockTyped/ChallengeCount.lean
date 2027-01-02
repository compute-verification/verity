module

public import Proofs.Constructions.FlockTyped.ChallengeSchedule
public import Proofs.Constructions.FlockTyped.OpeningLevelsAgree
public import Proofs.Constructions.FlockTyped.DeployedHiddenLevel

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

theorem drawCount_front (S : Constraints) (bits : ℕ) :
    drawCount (frontTurns S bits) =
      (2 + (S.m - 6)) + (3 + (S.kLog - 6)) + (S.claims + 1) := by
  simp only [frontTurns, phase, drawCount_append, drawCount_send, drawCount_draw,
    drawCount_rounds, show drawCount [] = 0 from rfl]
  omega

private theorem fold_count (m bits : ℕ) (ls : List ℕ) (pos : ∀ l ∈ ls, 0 < l) :
    drawCount (ls.flatMap fun l => laneTurns m l bits ++ foldTurns m l bits) = 11 * ls.length := by
  induction ls with
  | nil => rfl
  | cons l ls ih =>
    have lanes : lanesAt m l = 4 := by simp [lanesAt, levelAt, Nat.ne_of_gt (pos l (by simp))]
    rw [List.flatMap_cons, drawCount_append, drawCount_append, drawCount_laneTurns, lanes,
      ih (fun i hi => pos i (by simp [hi])), List.length_cons]
    simp only [foldTurns, closeTurns, drawCount_send, drawCount_draw, show drawCount [] = 0 from rfl]
    omega

/-- The masked opening adds two challenge blocks at the first level.
Every later fold has the same eleven challenges in either mode. -/
theorem drawCount_openings (m bits : ℕ) :
    drawCount (openingTurns m bits) = firstLanes m + 5 + 11 * (levelsAt m - 1) ∧
    drawCount (hiddenOpeningPhase .nothing bits .nothing 0 m).turns =
      firstLanes m + 7 + 11 * (levelsAt m - 1) := by
  have levels := levelsAt_ge m
  have lanes : lanesAt m (levelsAt m - 1) = 4 := by simp [lanesAt, levelAt, show levelsAt m - 1 ≠ 0 by omega]
  let ls := List.range' 1 (levelsAt m - 2)
  have pos : ∀ l ∈ ls, 0 < l := by
    intro l h
    obtain ⟨i, _, rfl⟩ := List.mem_range'.mp h
    omega
  have split : List.range (levelsAt m - 1) = 0 :: ls := by
    rw [List.range_eq_range', show levelsAt m - 1 = levelsAt m - 2 + 1 by omega, List.range']
  change drawCount ([.draw ((m - 7) * bits), .send, .draw bits, .send] ++
    (((List.range (levelsAt m - 1)).flatMap fun l => laneTurns m l bits ++ foldTurns m l bits) ++
      (laneTurns m (levelsAt m - 1) bits ++ lastTurns m bits))) = _ ∧
    drawCount ([.draw ((m - 7) * bits), .send, .draw bits, .send] ++
    (laneTurns m 0 bits ++ ([.send, .draw (2 * bits), .draw (2 * bits)] ++
    (closeTurns (hiddenQueries m) (levelAt m 1).cols bits ++
    ((ls.flatMap fun l => laneTurns m l bits ++ foldTurns m l bits) ++
    (laneTurns m (levelsAt m - 1) bits ++ lastTurns m bits)))))) = _
  simp only [split, List.flatMap_cons, drawCount_append, drawCount_laneTurns, fold_count m bits ls pos, lanes,
    show lanesAt m 0 = firstLanes m from rfl, show foldTurns m 0 bits = closeTurns (levelAt m 0).queries (levelAt m 1).cols bits from rfl,
    closeTurns, lastTurns,
    drawCount_send, drawCount_draw, show drawCount [] = 0 from rfl]
  have len : ls.length = levelsAt m - 2 := List.length_range'
  omega

theorem drawCount_maskedRepetition (S : Constraints) (bits : ℕ) :
    drawCount (maskedRepetitionTurns S bits) =
      drawCount (frontTurns S bits) + (firstLanes S.m + 7 + 11 * (levelsAt S.m - 1)) + 4 := by
  change drawCount (.send :: ((frontPhase .nothing bits S).append
    ((hiddenOpeningPhase .nothing bits .nothing 0 S.m).append
      (innerPhase .nothing bits .nothing 0))).turns) = _
  rw [drawCount_send, Phase.turns_append, Phase.turns_append, drawCount_append, drawCount_append,
    (drawCount_openings S.m bits).2, show drawCount (innerPhase .nothing bits .nothing 0).turns = 4 from rfl]
  simp only [frontTurns, Nat.add_assoc]

theorem drawCount_session (S : Constraints) (bits : ℕ) :
    drawCount (sessionTurns S bits) = 1 + 2 * drawCount (repetitionTurns S bits) := by
  rw [sessionTurns_eq]
  simp only [drawCount_append, drawCount_send, drawCount_draw, show drawCount [] = 0 from rfl]
  omega

theorem drawCount_maskedSession (S : Constraints) (bits : ℕ) :
    drawCount (maskedSessionTurns S bits) = 1 + 2 * drawCount (maskedRepetitionTurns S bits) := by
  rw [maskedSessionTurns_eq]
  simp only [drawCount_append, drawCount_send, drawCount_draw, show drawCount [] = 0 from rfl]
  omega

namespace Deployed
open _root_.Flock (Stmt SessionSpec Schedule)
open Claims.ZKMal (refK sessOf)

/-- The deployed zerocheck draws a six-element block before the outer
coordinates. The typed zerocheck starts at the outer coordinates. -/
theorem repRounds_eq (S : Constraints) (spec : SessionSpec) (st : Stmt)
    (points : spec.points = 2) (m : S.m = st.m) (k : S.kLog = st.c.kLog)
    (regions : S.regions.length = st.regions.size)
    (narrow : st.wideLeaf = false) (low : 25 ≤ st.m) (high : st.m ≤ 35)
    {sch : Schedule} {pad : ℕ} (ok : _root_.Flock.Zk.schedule false st.m = .ok (sch, pad)) :
    FlockDeploy.repRounds true spec st = drawCount (maskedRepetitionTurns S 128) + 1 := by
  have layout := (hiddenMatches_of st.m low high sch pad ok).1
  rw [drawCount_maskedRepetition, drawCount_front, Constraints.claims, regions, m, k]
  simp only [FlockDeploy.repRounds, points, narrow, ok, ↓reduceIte, layout.2.1, layout.2.2.2.1]
  omega

theorem plain_repRounds_eq (S : Constraints) (spec : SessionSpec) (st : Stmt)
    (points : spec.points = 2) (m : S.m = st.m) (k : S.kLog = st.c.kLog)
    (regions : S.regions.length = st.regions.size)
    (low : 22 ≤ st.m) (high : st.m ≤ 35)
    {sch : Schedule} (ok : _root_.Flock.fast100 st.m = some sch) :
    FlockDeploy.repRounds false spec st = drawCount (repetitionTurns S 128) + 1 := by
  have layout := matches_of st.m low high sch ok
  rw [repetitionTurns_eq, drawCount_append, drawCount_front, (drawCount_openings S.m 128).1,
    Constraints.claims, regions, m, k]
  simp only [FlockDeploy.repRounds, points, ok, Bool.false_eq_true, ↓reduceIte, layout.2.1, layout.2.2.2.1]
  omega

theorem refK_eq {x : Claims.Msg} {spec : SessionSpec} {st : Stmt}
    (session : sessOf x = some (spec, #[st])) (S : Constraints)
    (count : FlockDeploy.repRounds true spec st = drawCount (maskedRepetitionTurns S 128) + 1) :
    refK x = drawCount (maskedSessionTurns S 128) + 2 := by
  rw [refK, session, drawCount_maskedSession]
  have one : FlockDeploy.rounds true spec #[st] = 2 * FlockDeploy.repRounds true spec st := by
    simp [FlockDeploy.rounds]
  change 1 + FlockDeploy.rounds true spec #[st] = _
  rw [one, count]
  omega

end Deployed
end Constructions.FlockTyped
