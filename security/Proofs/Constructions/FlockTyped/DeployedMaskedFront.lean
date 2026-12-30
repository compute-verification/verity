import Proofs.Constructions.FlockTyped.DeployedMaskedFrontContract
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontZerocheck
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontLincheck
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontSwitch

/-! **An accepting deployed masked front, read by the typed one** (`front_run`), by its three spans in turn
(`replay_split`, `zcSpan_run`, `lincheckSpan_run`, `switchSpan_run`): the rows the deployed replay collects are the typed
front's five, form by form; the link claims' equations hold; and what the ring switch hands its opening is the unmasked
reading's total and switched claims, which no claim's value enters. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128 Stmt Setup Round Switched Transcript)

/-- The switched claims read the claims' points alone. -/
theorem switched_points (S : Constraints) {cs cs' : Fin S.claims → Claim F128 F128 S}
    (same : ∀ k, (cs k).point = (cs' k).point) (rs : Array Round) (k₀ : ℕ) :
    switched S (claimsOf cs) rs k₀ = switched S (claimsOf cs') rs k₀ := by
  unfold switched
  refine Array.map_congr_left fun i hi => ?_
  have hi : i < S.claims := by simpa using hi
  have e : ∀ cs : Fin S.claims → Claim F128 F128 S, (claimsOf cs)[i]! = claimOf (cs ⟨i, hi⟩) := fun cs => by
    rw [getElem!_pos (claimsOf cs) i (by simpa [claimsOf] using hi)]; simp [claimsOf]
  simp only [e, claimOf, same]

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

theorem front_run : FrontRun st h wf := by
  intro p root P rs points extras o oc rp T sws t' S hm record two size links run f
  have m : S.m = st.m := constraintsOf_m st h wf
  have ms : (Setup.ofCircuit st).m = S.m := m.symm
  have hm' : 14 ≤ S.m := by omega
  have hm7 : 7 ≤ S.m := by omega
  unfold frontProg at run
  rw [replay_split] at run
  obtain ⟨rp', t₂, hrep, run⟩ := bind_ok run
  obtain ⟨x, t₁, hz, hl⟩ := bind_ok hrep
  obtain ⟨⟨T', sws'⟩, t₃, hs, run⟩ := bind_ok run
  obtain ⟨e, rfl⟩ := pure_ok run
  simp only [Prod.mk.injEq] at e
  obtain ⟨rfl, rfl, rfl⟩ := e
  obtain ⟨rfl, -, seam, rows⟩ := zcSpan_run S hm' _ ms p root _ _ record x hz
  have realizes : FoldRealizes (Setup.ofCircuit st).fold S.model := constraints_fold st h _
  obtain ⟨rfl, -, lin⟩ := lincheckSpan_run S _ ms rfl realizes p x _ _ seam _ _ rp hl
  obtain ⟨hx, hlk⟩ := statement_link st h wf points two size extras links
  rw [ms] at hs
  obtain ⟨links', total, sw, coins, rounds, k⟩ := switchSpan_run S hm7 _ _ (link S (linkPoints S points)) _ _ extras
    lin.ab lin.c hx hlk p.ringSwitches _ _ record T sws hs
  obtain ⟨l, cons, last⟩ := lin.row
  refine ⟨links', ?_, ?_, ?_, coins, rounds, k⟩
  -- the five rows: the zerocheck's two, the lincheck's, then the ring switch's two
  · have cAt : ClaimAt S rp.claims[1]!
        (⟨.received p.zerocheck.finalC (Slot.c : Slot S).index,
          lagrange (zerocheckCoins S rs 0).z, outerPoint pinned (zerocheckCoins S rs 0).outer⟩ :
          Claim F128 (Affine F128 (padCount S)) S) := ⟨lin.c.skip_size, lin.c.skip, lin.c.size, lin.c.point⟩
    have tail : RowsAre #[("ring switch ab", rp.abValue.addConst (_root_.Flock.Zk.claimCheck rp.claims[0]! p.ringSwitches[0]!)),
        ("ring switch c", rp.cValue.addConst (_root_.Flock.Zk.claimCheck rp.claims[1]! p.ringSwitches[1]!))] _ :=
      .cons (switchRow_is S hm7 lin.ab lin.abValue p.ringSwitches[0]!)
        (.cons (switchRow_is S hm7 cAt lin.cValue p.ringSwitches[1]!) .nil)
    have all := (rows.append last).append tail
    unfold frontRows
    rw [cons, Array.push_eq_append]
    exact all
  · rw [total]
    unfold rsAt
    rw [checkRingSwitch_eq]
    exact (zero_add _).symm
  · rw [sw, ← span_switched S rp.claims[0]! rp.claims[1]! extras p.ringSwitches]
    obtain ⟨-, same⟩ := spanClaims_are S _ _ _ _ _ extras lin.ab lin.c hx hlk p.ringSwitches
    refine (switched_canonical S _ _ same rs _).trans (switched_points S (fun k => ?_) rs _)
    unfold spanTyped claimsAt
    simp only [gather]
    split_ifs <;> rfl

end statement

end Constructions.FlockTyped.Deployed
