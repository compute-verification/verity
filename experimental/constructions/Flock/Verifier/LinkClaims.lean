module

public import Flock.Verify
public import constructions.Flock.Verifier.RecordSteps

/-! How many claims a statement adds at the link points: one for each region
    and point. The record's check S9 fixes the points, so the number is known
    before any message. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local (bind_eq_ok)

theorem decode_points {spec : SessionSpec} {text : String} {sess : RunRecord} (h : Record.decode spec text = .ok sess) :
    sess.points.size = spec.points := by
  rw [decode_steps] at h
  simp only [decodeSteps,bind_eq_ok] at h
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,shape,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,h⟩ := h
  cases h
  have := check_ok shape
  simp only [Bool.and_eq_true,beq_iff_eq] at this
  exact this.1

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
