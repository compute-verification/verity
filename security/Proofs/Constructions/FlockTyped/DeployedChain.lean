module

public import Proofs.Constructions.FlockTyped.DeployedLink

/-! **One deployed repetition's three phases, read by the typed checks**: the zerocheck, the lincheck and the ring switch
on the claims `Flock.verifyRep` gathers, `abcClaims ++ extras`, which are the typed `gather` of the lincheck's claim,
the zerocheck's c and the link claims. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 ZcOut LcOut CircuitFold Switched bindAndZerocheck abcClaims)

/-- The claims the deployed ring switch takes are the typed ones, in `gather`'s order. -/
theorem gather_isClaim (S : Constraints) (abc extras : Array _root_.Flock.Claim) (ab c : Claim F128 F128 S)
    (links : Fin (2 * S.regions.length) → Claim F128 F128 S) (habc : abc.size = 2) (h₀ : IsClaim S abc[0]! ab)
    (h₁ : IsClaim S abc[1]! c) (hx : extras.size = 2 * S.regions.length)
    (hl : ∀ i : Fin (2 * S.regions.length), IsClaim S extras[i.val]! (links i)) :
    (abc ++ extras).size = S.claims ∧ ∀ k : Fin S.claims, IsClaim S (abc ++ extras)[k.val]! (gather ab c links k) := by
  refine ⟨by rw [Array.size_append, habc, hx]; rfl, fun k => ?_⟩
  have hk := k.isLt
  unfold Constraints.claims at hk
  rw [getElem!_pos _ k.val (by rw [Array.size_append, habc, hx]; exact hk)]
  unfold gather
  by_cases lt : k.val < 2
  · rw [dite_eq_left lt, Array.getElem_append_left (by rw [habc]; exact lt)]
    by_cases z : k.val = 0
    · rw [ite_eq_left z, ← getElem!_pos abc k.val (by omega)]; simp only [z]; exact h₀
    · rw [ite_eq_right z, ← getElem!_pos abc k.val (by omega), show k.val = 1 by omega]; exact h₁
  · rw [dite_eq_right lt, Array.getElem_append_right (by rw [habc]; omega)]
    have e := hl ⟨k.val - 2, by omega⟩
    rw [getElem!_pos extras _ (by rw [hx]; omega)] at e
    simpa [habc] using e

/-- **The zerocheck, the lincheck and the ring switch of one accepting deployed repetition, read by the typed checks.**
    With the link claims the typed ones (`extraClaims_link`), the three typed checks hold on the proof's numbers and
    the record's coins, each phase's from where the last left the record, and the ring switch hands its opening the
    typed total and the switched claims at its coins. -/
theorem phases_ringSwitch (S : Constraints) (hm : 14 ≤ S.m) (c : CircuitFold) (realizes : FoldRealizes c S.model)
    (digest cap : ByteArray) (p : _root_.Flock.Proof) (t t₁ t₂ t₃ : _root_.Flock.Transcript) (zc : ZcOut) (lc : LcOut)
    (wf : RoundsWF t.rounds) (first : bindAndZerocheck S.m digest cap p.zerocheck t = .ok (zc, t₁))
    (second : _root_.Flock.lincheck c zc p.lincheck t₁ = .ok (lc, t₂))
    (extras : Array _root_.Flock.Claim) (links : Fin (2 * S.regions.length) → Claim F128 F128 S)
    (hx : extras.size = 2 * S.regions.length) (hl : ∀ i, IsClaim S extras[i.val]! (links i))
    (T : F128) (sws : Array Switched)
    (third : _root_.Flock.ringSwitch S.m (abcClaims S.m S.kLog zc lc ++ extras) p.ringSwitches t₂ = .ok ((T, sws), t₃)) :
    let r := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    let b := checkRingSwitch packing S (gather q.1 (r.1.cClaim lagrange) links)
      (ringSwitchResponse S p.ringSwitches) (ringSwitchCoins S t.rounds (t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6)))
    r.2.Holds ∧ Hold q.2 ∧ Hold b.2 ∧ T = b.1.total ∧
      (∀ k : Fin S.claims, IsClaim S (abcClaims S.m S.kLog zc lc ++ extras)[k.val]!
        (gather q.1 (r.1.cClaim lagrange) links k)) ∧
      t₃.rounds = t.rounds ∧ t₃.k = t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6) + S.claims + 1 ∧
      sws = (Array.range S.claims).map fun k =>
        ({ gamma := (t.rounds[t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6) + S.claims]!).coins[k]!,
           rpp := (t.rounds[t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6) + k]!).coins,
           z := (abcClaims S.m S.kLog zc lc ++ extras)[k]!.x.extract 1
             (abcClaims S.m S.kLog zc lc ++ extras)[k]!.x.size } : Switched) := by
  intro r q b
  obtain ⟨hz, hq, h₀, h₁, rounds, k⟩ := phases_run S hm c realizes digest cap p t t₁ t₂ zc lc wf first second
  obtain ⟨size, same⟩ := gather_isClaim S (abcClaims S.m S.kLog zc lc) extras q.1 (r.1.cClaim lagrange) links rfl h₀ h₁
    hx hl
  obtain ⟨hb, hT, hs⟩ := ringSwitch_accepts S (by omega) _ _ size same p.ringSwitches t₂ t₃ T sws (rounds ▸ wf) third
  obtain ⟨-, -, -, rounds₃, k₃, -⟩ := ringSwitch_out S.m _ p.ringSwitches
    (by rw [size]; unfold Constraints.claims; omega) third
  rw [rounds, k] at hb hT hs
  exact ⟨hz, hq, hb, hT, same, by rw [rounds₃, rounds], by rw [k₃, k, size], hs⟩

end Constructions.FlockTyped.Deployed
