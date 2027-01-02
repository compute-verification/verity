module

public import security.Proofs.Endpoint.View
public import Proofs.Core.Game.StatClose

public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L V : Type} [DecidableEq L] (a b : L) {A : L → Type}

open Game
open scoped ENNReal

/-- Any simulated record from which the auditor can recover its log
simulates all interruptions jointly. Charge a failed recovery once. -/
theorem replayView_close {Ω R T : Type} (real : PMF Ω)
    (net : Ω → ∀ l, Endpoint L V (A l))
    (idle : ∀ ω l, l ≠ a → l ≠ b → ∃ x, net ω l = .done x)
    (read : Endpoint L V (A b) → R → List (L × V)) (q : T → Endpoint L V (A b)) (t : T)
    (fixed : ∀ ω, net ω b = q t)
    (record : Ω → R) {sim : PMF R} {ε δ : ℝ≥0∞}
    (close : StatClose ε (real.map record) sim)
    (bad : Set Ω) (small : real.toOuterMeasure bad ≤ δ)
    (correct : ∀ ω, ω ∉ bad → read (q t) (record ω) = (connect a b (net ω a) (net ω b)).1) :
    StatClose (δ + ε) (real.map fun ω => (t,interruptions b (net ω)))
      (sim.map fun r => replayView a b read q (t,r)) := by
  have h := close.map fun r => replayView a b read q (t,r)
  rw [PMF.map_comp] at h
  refine StatClose.trans ?_ h
  refine StatClose.mono (ε := 0 + real.toOuterMeasure bad) ?_ (by rw [zero_add]; exact small)
  unfold PMF.map
  apply StatClose.bind_except
  intro ω ok
  have view := replayView_of_log a b (idle ω) read q t _ (fixed ω) (correct ω ok)
  simp only [Function.comp_def,view]
  apply StatClose.refl

/-- A single joint simulation of all interruptions is equivalent to
simulation of the unrestricted log, with the same error. The reverse
direction reads successive prefixes of the same sample. It does not
apply to separately sampled simulators for individual schedules. -/
theorem prefixes_private_iff {W Ω T : Type} (supported : W → Prop)
    (real : W → PMF Ω) (ps : W → Ω → ∀ l, Endpoint L V (A l))
    (q : T → Endpoint L V (A b)) (tape : Ω → T)
    (fixed : ∀ w ω, ps w ω b = q (tape ω))
    (idle : ∀ w ω l, l ≠ a → l ≠ b → ∃ x, ps w ω l = .done x)
    (ε : ℝ≥0∞) :
    (∃ sim : PMF (T × Interruptions L V (A b)),
      ∀ w, supported w → StatClose ε ((real w).map fun ω =>
        (tape ω, interruptions b (ps w ω))) sim) ↔
    (∃ sim : PMF (T × List (L × V)), ∀ w, supported w →
      StatClose ε ((real w).map fun ω =>
        (tape ω,(connect a b (ps w ω a) (ps w ω b)).1)) sim) := by
  constructor
  · rintro ⟨sim,close⟩
    let read := fun (x : T × Interruptions L V (A b)) =>
      (x.1,recoverView a b (q x.1) x.2)
    refine ⟨sim.map read,?_⟩
    intro w hw
    have h := (close w hw).map read
    rw [PMF.map_comp] at h
    simp only [Function.comp_def,read,← fixed w,recover_prefix a b _ (idle w _)] at h
    exact h
  · rintro ⟨sim,close⟩
    let view := fun (x : T × List (L × V)) =>
      (x.1,fun ss guard => replayPair a b (q x.1) ss guard x.2)
    refine ⟨sim.map view,?_⟩
    intro w hw
    have h := (close w hw).map view
    rw [PMF.map_comp] at h
    simp only [Function.comp_def,view,← fixed w,replayPair_eq (idle w _)] at h
    exact h

/-- Exact simulation criterion for a fixed adaptive observer, including
refusals. No frame lengths or communication schedule are assumed. -/
theorem compact_private_iff {W Ω T : Type} (supported : W → Prop)
    (real : W → PMF Ω) (ps : W → Ω → ∀ l, Endpoint L V (A l))
    (q : T → Endpoint L V (A b)) (tape : Ω → T)
    (fixed : ∀ w ω, ps w ω b = q (tape ω))
    (idle : ∀ w ω l, l ≠ a → l ≠ b → ∃ x, ps w ω l = .done x)
    (ε : ℝ≥0∞) :
    (∃ sim : PMF (T × Interruptions L V (A b)),
      ∀ w, supported w → StatClose ε ((real w).map fun ω =>
        (tape ω, interruptions b (ps w ω))) sim) ↔
    (∃ sim : PMF (T × Nat × List V), ∀ w, supported w → StatClose ε ((real w).map fun ω =>
      (tape ω,compactLog a b (connect a b (ps w ω a) (ps w ω b)).1)) sim) := by
  rw [prefixes_private_iff a b supported real ps q tape fixed idle ε]
  constructor
  · rintro ⟨sim,close⟩
    let keep := fun z : T × List (L × V) => (z.1,compactLog a b z.2)
    refine ⟨sim.map keep,fun w hw => ?_⟩
    simpa only [PMF.map_comp,Function.comp_def,keep] using (close w hw).map keep
  · rintro ⟨sim,close⟩
    let read := fun z : T × Nat × List V => (z.1,recover a b (q z.1) (readDelivery a b z.2))
    refine ⟨sim.map read,fun w hw => ?_⟩
    simpa only [PMF.map_comp,Function.comp_def,read,← fixed w,recover_compactLog] using
      (close w hw).map read

end Verity.Endpoint
