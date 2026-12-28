import Flock.Verify
import evidence.Constructions.Flock.Session

/-! How many claims a statement adds at the link points: one for each region
    and point. The record's check S9 fixes the points, so the number is known
    before any message. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock

theorem points_of {b : Bool} {why : String} {pts : Array (Array F128)} {n : Nat}
    (h : Record.check (pts.size == n && b) why = .ok ()) : pts.size = n := by
  unfold Record.check at h
  split at h
  · rename_i yes
    exact beq_iff_eq.mp (Bool.and_eq_true_iff.mp yes).1
  · cases h

set_option maxHeartbeats 1000000 in
theorem decode_points {spec : SessionSpec} {text : String} {sess : RunRecord} (h : Record.decode spec text = .ok sess) :
    sess.points.size = spec.points := by
  unfold Record.decode at h
  dsimp only at h
  repeat' (first | (obtain ⟨_,_,h⟩ := bind_ok h) | (split at h))
  all_goals
    first
    | cases h; done
    | (cases h; exact points_of (by assumption))

/-- A loop in V whose every turn grows the array by a known amount. -/
theorem grows {ι α : Type} (l : List ι) (body : ι → Array α → V (ForInStep (Array α))) (k : Nat)
    (each : ∀ i s r, body i s = .ok r → ∃ s', r = .yield s' ∧ s'.size = s.size + k) (s s' : Array α)
    (h : forIn l s body = .ok s') : s'.size = s.size + l.length*k := by
  induction l generalizing s with
  | nil => cases h; simp
  | cons i l ih =>
    rw [List.forIn_cons] at h
    obtain ⟨r,first,h⟩ := bind_ok h
    obtain ⟨t,rfl,size⟩ := each i s r first
    rw [ih t h,size,List.length_cons,Nat.succ_mul]
    omega

theorem extraClaims_size {t : Stmt} {pts : Array (Array F128)} {extras : Array Claim} (h : t.extraClaims pts = .ok extras) :
    extras.size = t.regions.size*pts.size := by
  unfold Stmt.extraClaims at h
  simp only [bind_pure,← Array.forIn_toList] at h
  have := grows _ _ pts.size (fun reg s r h => by
    obtain ⟨s',inner,h⟩ := bind_ok h
    cases h
    refine ⟨s',rfl,?_⟩
    have := grows _ _ 1 (fun p s r h => by
      obtain ⟨value,_,h⟩ := bind_ok h
      cases h
      exact ⟨_,rfl,Array.size_push ..⟩) _ _ inner
    simpa using this) _ _ h
  simpa using this

end Verity.Flock.Argument.Verifier
