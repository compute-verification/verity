import Proofs.Constructions.FlockTyped.DeployedMaskedFrontRows

/-! **An accepting deployed masked front, read by the typed one** (`front_run`): the rows the deployed replay collects
are the typed front's five, form by form; the link claims' equations hold; and what the ring switch hands its opening is
the unmasked reading's total and switched claims, which no claim's value enters. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open FlockSoundness.Discharge.ZkExec (replay_cons_size append_get!_right)
open FlockSoundness.Discharge.Composed
open _root_.Flock (F128 Stmt Setup Round Switched Transcript)

theorem toList_three {α : Type} [Inhabited α] (a : Array α) (h : a.size = 3) : a.toList = [a[0]!, a[1]!, a[2]!] := by
  obtain ⟨l⟩ := a
  match l, h with
  | [x, y, z], _ => rfl

/-- The typed front's five rows, written out. -/
theorem frontAt_rows (S : Constraints) (points : Array (Array F128)) (p : Flock.Proof)
    (o : HiddenResponse ByteArray F128 F128) (oc : OpeningCoins F128) (R : Array Round) :
    let r := FlockTyped.read (frontMessages S p o)
    let zc := zerocheckCoins S R 0
    let lc := lincheckCoins S R (0 + 3 + (S.m - 6))
    let a := Affine.received p.zerocheck.finalA (Slot.a : Slot S).index
    let b := Affine.received p.zerocheck.finalB (Slot.b : Slot S).index
    let c : Claim F128 (Affine F128 (padCount S)) S :=
      ⟨rowDot (skip.other zc.z) r.zerocheck.rowC, lagrange zc.z, outerPoint pinned zc.outer⟩
    let ab : Claim F128 (Affine F128 (padCount S)) S :=
      ⟨dot r.lincheck.row (skipWeights lagrange lc.last), lagrange lc.last, lincheckPoint S lc.rounds zc.ρ⟩
    let claim := zerocheckRounds (outerPoint pinned zc.outer) (skipRound rowDot (skip.vanishing zc.z) (skip.other zc.z)
      r.zerocheck.rowAB r.zerocheck.rowC) r.zerocheck.rounds zc.ρ
    let cRows := through (Affine.received p.zerocheck.finalC (Slot.c : Slot S).index)
      (switchEquation c (r.ringSwitch.slices ⟨1, by unfold Constraints.claims; omega⟩))
    (frontAt S points p o oc R).2.2 = [cRows.1, Product.row (Slot.product : Slot S).index ⟨claim, a, b⟩,
      (dot r.lincheck.row ((foldedRow lagrange S zc.z zc.ρ lc.α lc.β lc.rounds).toArray.getD · 0),
        claimAfter lc.rounds (a * lc.α + b + lc.β) r.lincheck.rounds),
      switchEquation ab (r.ringSwitch.slices ⟨0, by unfold Constraints.claims; omega⟩), cRows.2] := by
  intro r zc lc a b c ab claim cRows
  rfl
section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

theorem front_run : FrontRun st h wf := by
  intro p root P rs points extras o oc rp T sws t' S hm record two size links run f
  have m : S.m = st.m := constraintsOf_m st h wf
  have six := S.six
  have hkm : S.kLog ≤ S.m := by unfold Constraints.m; omega
  have hm7 : 7 ≤ S.m := by omega
  have ms : (Setup.ofCircuit st).m = S.m := m.symm
  have kls : (Setup.ofCircuit st).kLog = S.kLog := rfl
  unfold frontProg at run
  obtain ⟨rp', t₁, hrep, run⟩ := bind_ok run
  obtain ⟨⟨T', sws'⟩, t₂, hrs, run⟩ := bind_ok run
  obtain ⟨e, rfl⟩ := pure_ok run
  simp only [Prod.mk.injEq] at e
  obtain ⟨rfl, rfl, rfl⟩ := e
  obtain ⟨hr₁, hk₁, n₁⟩ := replay_shape _ _ p root hm hrep
  obtain ⟨c₀, c₁, cl₁, cv⟩ := ZerocheckMasked.replay_zerocheck _ _ p root hm hrep
  obtain ⟨combv, hfold, c₂, abv, cl₀⟩ := Lincheck.replay_lincheck _ _ p root hm hrep
  have size3 := replay_cons_size _ _ p root hrep
  obtain ⟨hx, hl⟩ := statement_link st h wf points two size extras links
  replace hx : extras.size = 2 * S.regions.length := hx
  simp only [ms, kls] at hk₁ n₁ c₁ c₂ abv cl₀ cl₁ hfold hrs
  have hk : t₁.k = switchStart S := by rw [hk₁]; rfl
  -- the coins, as the typed checks read them
  have outer : (rs[0 + 1]!).coins.size = S.m - 13 := coins_size record n₁ (by omega)
  have hr : ∀ i : Fin (S.m - 6), (_root_.Flock.pinned ++ (rs[0 + 1]!).coins)[i.val]! = outerPoint pinned (zerocheckCoins S rs 0).outer i := fun i => outer_eq S _ i
  have hρ : ∀ i : Fin (S.m - 6), (ZerocheckMasked.rhoAt ⟨rs, 0, P⟩ (S.m - 6))[i.val]! = (zerocheckCoins S rs 0).ρ i := fun i => by
    show ((List.range (S.m - 6)).map fun j => (rs[0 + 3 + j]!).coins.getD 0 0).toArray[i.val]! =
      (rs[0 + 3 + i.val]!).coins.getD 0 0
    rw [getElem!_pos _ _ (by simp), List.getElem_toArray, List.getElem_map, List.getElem_range]
  have hρ' : ∀ i : Fin (S.m - 6), (Lincheck.rhoOf S.m ⟨rs, 0, P⟩)[i.val]! = (zerocheckCoins S rs 0).ρ i := fun i => by
    rw [getElem!_pos _ _ (by simp [Lincheck.rhoOf])]
    simp only [Lincheck.rhoOf, Array.getElem_ofFn, Lincheck.coinAt]
    show _ = (rs[0 + 3 + i.val]!).coins.getD 0 0
    rw [Nat.add_assoc]
  have hts : ∀ j : Fin (S.kLog - 6), (Lincheck.tsOf S.m S.kLog ⟨rs, 0, P⟩)[j.val]! = (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds j := fun j => by
    rw [getElem!_pos _ _ (by simp [Lincheck.tsOf])]
    simp only [Lincheck.tsOf, Array.getElem_ofFn, Lincheck.coinAt]
    show _ = (rs[0 + 3 + (S.m - 6) + 2 + j.val]!).coins.getD 0 0
    rw [show 0 + (5 + (S.m - 6) + j.val) = 0 + 3 + (S.m - 6) + 2 + j.val by omega]
  have hα : Lincheck.coinAt ⟨rs, 0, P⟩ (3 + (S.m - 6)) = (lincheckCoins S rs (0 + 3 + (S.m - 6))).α := by
    show (rs[0 + (3 + (S.m - 6))]!).coins.getD 0 0 = (rs[0 + 3 + (S.m - 6)]!).coins.getD 0 0
    rw [Nat.add_assoc]
  have hβ : Lincheck.coinAt ⟨rs, 0, P⟩ (4 + (S.m - 6)) = (lincheckCoins S rs (0 + 3 + (S.m - 6))).β := by
    show (rs[0 + (4 + (S.m - 6))]!).coins.getD 0 0 = (rs[0 + 3 + (S.m - 6) + 1]!).coins.getD 0 0
    rw [show 0 + (4 + (S.m - 6)) = 0 + 3 + (S.m - 6) + 1 by omega]
  have hlast : Lincheck.coinAt ⟨rs, 0, P⟩ (5 + (S.m - 6) + (S.kLog - 6)) = (lincheckCoins S rs (0 + 3 + (S.m - 6))).last := by
    show (rs[0 + (5 + (S.m - 6) + (S.kLog - 6))]!).coins.getD 0 0 =
      (rs[0 + 3 + (S.m - 6) + 2 + (S.kLog - 6)]!).coins.getD 0 0
    rw [show 0 + (5 + (S.m - 6) + (S.kLog - 6)) = 0 + 3 + (S.m - 6) + 2 + (S.kLog - 6) by omega]
  rw [hα, hβ] at hfold c₂
  rw [hlast] at abv cl₀
  have realizes : FoldRealizes st.circuitFold S.model := constraints_fold st h _
  have combSize := folded_size S _ realizes (by simp [Lincheck.tsOf]) hfold
  have combAt := folded_eq S _ realizes _ _ _ _ _ _ (zerocheckCoins S rs 0).ρ (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds (by simp [Lincheck.rhoOf]) hρ'
    (by simp [Lincheck.tsOf]) hts hfold
  -- the two masked claims' points
  have pointC : ∀ v, IsClaim S { rp.claims[1]! with value := v } ⟨v, lagrange (zerocheckCoins S rs 0).z, outerPoint pinned (zerocheckCoins S rs 0).outer⟩ := by
    intro v
    rw [cl₁]
    refine ⟨rfl, skipWeights_size _, fun _ => rfl, ?_, hr⟩
    show (_root_.Flock.pinned ++ (rs[0 + 1]!).coins).size = S.m - 6
    rw [Array.size_append, FlockLevel3.pinned_size, outer]; omega
  have pointAB : ∀ v, IsClaim S { rp.claims[0]! with value := v }
      ⟨v, lagrange (lincheckCoins S rs (0 + 3 + (S.m - 6))).last, lincheckPoint S (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds (zerocheckCoins S rs 0).ρ⟩ := by
    intro v
    rw [cl₀]
    refine ⟨rfl, skipWeights_size _, fun _ => rfl, by simp [Lincheck.lcAbClaim, Lincheck.tsOf, Lincheck.rhoOf]; omega,
      fun i => ?_⟩
    have hi := i.isLt
    show ((Lincheck.tsOf S.m S.kLog ⟨rs, 0, P⟩).reverse ++
      (Lincheck.rhoOf S.m ⟨rs, 0, P⟩).extract (S.kLog - 6) (S.m - 6))[i.val]! = lincheckPoint S (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds (zerocheckCoins S rs 0).ρ i
    rw [getElem!_pos _ i.val (by simp [Lincheck.tsOf, Lincheck.rhoOf]; omega), Array.getElem_append]
    unfold lincheckPoint
    by_cases hc : i.val < S.kLog - 6
    · rw [dite_eq_left (by simpa [Lincheck.tsOf] using hc), dite_eq_left hc, ← hts, Array.getElem_reverse,
        getElem!_pos _ _ (by simp [Lincheck.tsOf]; omega)]
      simp only [Lincheck.tsOf, Array.size_ofFn]
    · rw [dite_eq_right (by simpa [Lincheck.tsOf] using hc), dite_eq_right hc, ← hρ', Array.getElem_extract,
        getElem!_pos _ _ (by simp [Lincheck.rhoOf])]
      congr 1
      simp only [Array.size_reverse, Lincheck.tsOf, Array.size_ofFn]
      omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  -- the link claims' equations, decided in the clear
  · intro e he
    obtain ⟨i, -, rfl⟩ := List.mem_map.mp he
    rw [lift_self]
    have big := (ringSwitch_out _ _ p.ringSwitches (by simp) hrs).1 (i.val + 2) (by have := i.isLt; rw [Array.size_append, hx]; simp; omega)
    have get : (#[{ rp.claims[0]! with value := Flock.Zk.claimCheck rp.claims[0]! p.ringSwitches[0]! },
        { rp.claims[1]! with value := Flock.Zk.claimCheck rp.claims[1]! p.ringSwitches[1]! }] ++ extras)[i.val + 2]! =
        extras[i.val]! := append_get!_right _ _ (by simp [Nat.add_comm]) (by rw [hx]; exact i.isLt)
    rw [RsCheck, get] at big
    exact (equation_iff S hm7 (hl i) p.ringSwitches[i.val + 2]!).mpr (beq_iff_eq.mp big.1)
  -- the five rows, form by form
  · show List.Forall₂ _ (rp.cons ++ _).toList (frontAt S points p o oc rs).2.2
    rw [Array.toList_append, toList_three _ size3, frontAt_rows]
    refine .cons ?_ (.cons ?_ (.cons ?_ (.cons ?_ (.cons ?_ .nil))))
    · rw [c₀]
      exact (computedC_form p o rs).add (received_form _ .c (layoutOf_index S).2.2.2.1)
    · rw [c₁]
      exact (running_form p o rs _ _ hr hρ).add (product_form p _)
    · rw [c₂]
      have hv : ∀ s : Fin 64, combv[s.val]! =
          (foldedRow lagrange S (zerocheckCoins S rs 0).z (zerocheckCoins S rs 0).ρ (lincheckCoins S rs (0 + 3 + (S.m - 6))).α (lincheckCoins S rs (0 + 3 + (S.m - 6))).β (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds).toArray.getD s.val 0 := fun s =>
        (combAt s s.isLt).trans ((foldedRow_eq lagrange S (zerocheckCoins S rs 0).z (zerocheckCoins S rs 0).ρ (lincheckCoins S rs (0 + 3 + (S.m - 6))).α (lincheckCoins S rs (0 + 3 + (S.m - 6))).β (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds s s.isLt).symm.trans
          (by simp [Array.getD_eq_getD_getElem?]))
      exact ((lincheckRunning_form p o rs _ hts).add (row_form (v := fun n => (foldedRow lagrange S (zerocheckCoins S rs 0).z (zerocheckCoins S rs 0).ρ (lincheckCoins S rs (0 + 3 + (S.m - 6))).α (lincheckCoins S rs (0 + 3 + (S.m - 6))).β (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds).toArray.getD n 0) p o combSize hv)).of_eq (affine_add_comm _ _)
    · refine switch_row hm7 (pointAB _) _ ?_
      rw [abv]
      have hv : ∀ s : Fin 64, (_root_.Flock.skipWeights (lincheckCoins S rs (0 + 3 + (S.m - 6))).last)[s.val]! = skipWeights lagrange (lincheckCoins S rs (0 + 3 + (S.m - 6))).last s.val :=
        fun s => by unfold FlockTyped.skipWeights; rw [dite_eq_left s.isLt]; rfl
      exact row_form (v := skipWeights lagrange (lincheckCoins S rs (0 + 3 + (S.m - 6))).last) p o (skipWeights_size _) hv
    · refine switch_row hm7 (pointC _) _ ?_
      rw [cv]
      exact received_form _ .c (layoutOf_index S).2.2.2.1
  -- what the ring switch hands its opening
  all_goals
    obtain ⟨checks, -, -, rounds₂, k₂, -⟩ := ringSwitch_out _ _ p.ringSwitches (by simp) hrs
    let ab' : Claim F128 F128 S := ⟨Flock.Zk.claimCheck rp.claims[0]! p.ringSwitches[0]!,
      lagrange (lincheckCoins S rs (0 + 3 + (S.m - 6))).last,
      lincheckPoint S (lincheckCoins S rs (0 + 3 + (S.m - 6))).rounds (zerocheckCoins S rs 0).ρ⟩
    let c' : Claim F128 F128 S := ⟨Flock.Zk.claimCheck rp.claims[1]! p.ringSwitches[1]!,
      lagrange (zerocheckCoins S rs 0).z, outerPoint pinned (zerocheckCoins S rs 0).outer⟩
    obtain ⟨csize, same⟩ := gather_isClaim S
      #[{ rp.claims[0]! with value := Flock.Zk.claimCheck rp.claims[0]! p.ringSwitches[0]! },
        { rp.claims[1]! with value := Flock.Zk.claimCheck rp.claims[1]! p.ringSwitches[1]! }] extras ab' c'
      (link S (linkPoints S points)) rfl (pointAB _) (pointC _) hx hl
    obtain ⟨-, hT, hsws⟩ := ringSwitch_accepts S hm7 _ _ csize same p.ringSwitches t₁ t' _ _ (hr₁ ▸ record) hrs
    rw [hr₁, hk] at hT hsws checks
    rw [csize] at checks k₂
  · rw [hT]
    unfold rsAt
    rw [checkRingSwitch_eq, checkRingSwitch_eq]
  · rw [hsws]
    refine (switched_canonical S _ _ same rs _).trans (switched_points S (fun k => ?_) rs _)
    unfold claimsAt; simp only [gather]
    split_ifs <;> rfl
  · intro k hk'
    exact coins_size record (checks k hk').2 (by decide)
  · exact rounds₂.trans hr₁
  · rw [k₂, hk]

end statement

end Constructions.FlockTyped.Deployed
