import Proofs.Constructions.Flock.Direct.LincheckRun
import Proofs.Flock.Claims.Complete.Zk.PadAlgebra

/-!
# The masked sumchecks accept what the honest masked prover recorded

`behind_undoes`: at the pads `h`, a number sent plus its pad and held as an affine form evaluates to itself, so holding
undoes sending. `masked_sumchecks_accepts` is `sumchecks_complete` there: no tie refuses, and each constraint left for
the inner proof vanishes at the pads.
-/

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

/-- **The masked sumchecks accept the honest masked prover's**: on the trace of a witness of a statement its circuit
fold realizes, satisfying `a·b = c` bitwise, where no coordinate of the zerocheck's point is `1`, the verifier's whole
`sumchecks` behind the pads, on any proof carrying the prover's masked reduce parts, run on the rounds the prover
recorded, returns, every round read, and every constraint it leaves for the inner proof vanishes at the pads `h`; its
points are the prover's, and the two claims' values it holds evaluate at the pads to the prover's true ones.

The pads are any `h` on the layout with `h_ab = h_a·h_b`; the honest prover's are (`FlockComplete.padsOf_size`,
`padsOf_hab`). The layout holds the statement's rounds; `PadLayout.new` does, with equality. -/
theorem masked_sumchecks_accepts {C : Type} (ch : Prover.Channel C) (st : Verifier.Reducing) (lay : Zk.PadLayout)
    (h : Array F128) (hs : h.size = lay.len) (hn : st.m - 6 ≤ lay.nMlv) (hn' : st.kLog - 6 ≤ lay.nLc)
    (hpad : h[lay.hab]! = h[lay.fa]! * h[lay.fb]!) (root cap : ByteArray) (tr : Prover.Trace) (hm : 14 ≤ st.m)
    (hk : st.kLog = st.fold.kLog) (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!)
    (S : Model.Statement) (hc : FoldRealizes st.fold S)
    (hfd : ∀ (α β : F128) (lw ρ ts v : Array F128), st.fold.fold α lw ρ = .ok v → ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (hmS : st.m = S.m) (w : Model.Witness S.m) (hpin : ∀ o, S.block w o S.pin = 1)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : FlockLevel3.GF128))
    (ha : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.az a.val = ((aVec S w a).val : FlockLevel3.GF128))
    (hb : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.bz a.val = ((bVec S w a).val : FlockLevel3.GF128))
    {s : Prover.Talk C} {r : Prover.Reduced} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.reduce ch (Prover.behind lay h) st (some root) cap tr) s = .ok ((r, t), c))
    (hr : ∀ k < r.zc.rRest.size, r.zc.rRest[k]! ≠ 1) (P : _root_.Flock.Proof)
    (hcap : P.cap.foldl (· ++ ·) ByteArray.empty = cap) (hPz : P.zerocheck = r.zerocheck)
    (hPl : P.lincheck = r.lincheck) :
    ∃ red, Mirrors (Verifier.sumchecks (Verifier.behind lay) st (some root) P) s.1 red t ∧
      ConsHold red.constraints h ∧ red.zerocheck = ⟨r.zc.z, r.zc.rho, r.zc.rRest⟩ ∧
      red.lincheck = ⟨r.lc.rPrime, r.lc.rIn⟩ ∧ (red.w.a.size = lay.len ∧ evalL red.w h = r.lc.w) ∧
      (red.c.a.size = lay.len ∧ evalL red.c h = r.zc.vC) :=
  sumchecks_complete ch st (behind_undoes lay h hs hn hn' hpad) (some root) cap tr hm hk hab S hc hfd hmS w hpin hz ha hb
    hrun hr P hcap hPz hPl

end FlockArgument.Direct
