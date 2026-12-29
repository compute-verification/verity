module

public import Proofs.Constructions.Flock.Direct.LincheckRun
public import Proofs.Flock.Claims.Complete.Zk.PadAlgebra

/-!
# Holding behind the pads undoes masked sending

`behind_undoes`: at the pads `h`, a number sent plus its pad and held as an affine form evaluates to itself, so holding
undoes sending. `sumchecks_complete` there: no tie refuses, and each constraint left for the inner proof vanishes at the
pads. The pads are any `h` on the layout with `h_ab = h_a·h_b`; the honest prover's are (`FlockComplete.padsOf_size`,
`padsOf_hab`). The layout holds the statement's rounds; `PadLayout.new` does, with equality.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript FlockLevel3 FlockComplete FlockComplete.Replay
open Verity.Flock.Argument
open FlockSoundness FlockSoundness.Refine
open FlockSoundness.Discharge.Composed.Zerocheck (eq_of_of get_map_range)
open FlockSoundness.Discharge.Composed.ZerocheckMasked

/-- Every slot's pad is one of the layout's. -/
theorem pad_lt_len {lay : Zk.PadLayout} {n k : ℕ} (hn : n ≤ lay.nMlv) (hk : k ≤ lay.nLc) (s : Verifier.Slot)
    (hs : Within n k s) : s.pad lay < lay.len := by
  cases s <;> simp only [Within] at hs <;>
    simp only [Verifier.Slot.pad, Zk.PadLayout.r1ab, Zk.PadLayout.r1c, Zk.PadLayout.ml, Zk.PadLayout.fa,
      Zk.PadLayout.fb, Zk.PadLayout.fc, Zk.PadLayout.lc, Zk.PadLayout.zp, Zk.PadLayout.hab, Zk.PadLayout.tw,
      Zk.PadLayout.len] <;> omega

/-- **Holding behind the pads undoes adding them**, where `h_ab = h_a·h_b`. -/
theorem behind_undoes (lay : Zk.PadLayout) (h : Array F128) {n k : ℕ} (hs : h.size = lay.len) (hn : n ≤ lay.nMlv)
    (hk : k ≤ lay.nLc) (hab : h[lay.hab]! = h[lay.fa]! * h[lay.fb]!) :
    Undoes (Verifier.behind lay) (Prover.behind lay h) n k (fun l x => l.a.size = lay.len ∧ evalL l h = x)
      (ConsHold · h) := by
  have one : ∀ s x, Within n k s → evalL (Zk.Lin.masked (x + h[s.pad lay]!) (s.pad lay) lay.len) h = x :=
    fun s x w => by rw [evalL_masked _ _ _ (pad_lt_len hn hk s w), add_add_self]
  have entry : ∀ (s : ℕ → Verifier.Slot) (xs : Array F128), ∀ i < 64,
      ((Verifier.behind lay).row ((Prover.behind lay h).row s xs) s)[i]! =
        Zk.Lin.masked (xs[i]! + h[(s i).pad lay]!) ((s i).pad lay) lay.len := fun s xs i hi => by
    show ((Array.range 64).map _)[i]! = _
    rw [get_map_lin _ hi, get_map_range _ hi]
  have combine : ∀ (ws xs : Array F128) (f : ℕ → Zk.Lin), ws.size = 64 →
      (∀ i < 64, (f i).a.size = lay.len ∧ evalL (f i) h = xs[i]!) →
      (Zk.Lin.combo ws ((Array.range 64).map f) lay.len).a.size = lay.len ∧
        evalL (Zk.Lin.combo ws ((Array.range 64).map f) lay.len) h = dot ws xs := fun ws xs f hw hf => by
    refine ⟨size_combo _ _ _, ?_⟩
    rw [evalL_combo _ _ _ _ fun l hl => by obtain ⟨i, hi, rfl⟩ := mem_map_range hl; exact (hf i hi).1]
    refine dot_congr _ _ _ 64 hw fun i hi => ?_
    rw [get_map' _ _ i (by simpa using hi), get_map_lin _ hi, (hf i hi).2]
  exact {
    one := fun s x w => ⟨size_masked _ _ _, one s x w⟩
    row := fun s xs ws w hw => combine ws xs _ hw fun i hi => by
      rw [get_map_range _ hi]
      exact ⟨size_masked _ _ _, one _ _ (w i hi)⟩
    rows := fun s s' xs xs' ws w w' hw => combine ws _ _ hw fun i hi => by
      rw [entry s xs i hi, entry s' xs' i hi, get_map_range _ hi]
      exact ⟨by simp, by rw [evalL_add _ _ h (by simp), one _ _ (w i hi), one _ _ (w' i hi)]⟩
    add := fun ha hb => ⟨by simp [ha.1, hb.1], by rw [evalL_add _ _ h (ha.1.trans hb.1.symm), ha.2, hb.2]⟩
    times := fun r ha => ⟨by simp [ha.1], by rw [evalL_scale, ha.2]⟩
    shift := fun {a x} r ha => ⟨ha.1, by
      rw [← ha.2]
      apply eq_of_of
      simp only [evalL, Zk.Lin.addConst, of_add]
      ring⟩
    product := fun a b => ⟨by simp, by
      refine (evalL_prodL lay ⟨#[], #[], #[], a + h[lay.fa]!, b + h[lay.fb]!, 0⟩ h).trans ?_
      rw [hab]
      apply eq_of_of
      simp only [of_add, of_mul]
      linear_combination (GF128.of a * GF128.of h[lay.fb]! + GF128.of b * GF128.of h[lay.fa]! +
        2 * GF128.of h[lay.fa]! * GF128.of h[lay.fb]!) *
          FlockSoundness.Discharge.Composed.Zerocheck.two_eq_zero'⟩
    tie := fun e ha hb => ⟨_, rfl, fun q hq => by
      obtain rfl := Array.mem_singleton.1 hq
      exact ⟨by simp [ha.1, hb.1, hs], by rw [evalL_add _ _ h (ha.1.trans hb.1.symm), ha.2, hb.2, add_self']⟩⟩
    append := ConsHold.append }

end FlockArgument.Direct
