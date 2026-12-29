import Proofs.Flock.Argument.Direct.ZerocheckRun
import Proofs.Flock.Claims.Complete.Replay.LincheckAlgebra

/-!
# The verifier's sumchecks accept what the honest prover recorded

`lincheck_mirror`: the prover's lincheck records its rounds, and the verifier's (`lincheckPart`, the rest of
`sumchecks`, `sumchecks_split`) reads each of them at the prover's coins wherever the circuit fold returns and the
last tie passes. `sumchecks_complete`: for every way of sending that holding undoes (`Undoes`), on the trace of a
statement's witness, the whole `sumchecks` run on the rounds the prover recorded returns, every round read, and its
constraints hold: the prover's lincheck is `Replay.Lc`'s proof as sent, whose algebra `Lc.lcAlgebra_of` gives the fold
and the tie. `sumchecks_accepts` is its clear case.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)
open Verity.Flock.Argument

section Program

variable {A : Type} [Inhabited A] (h : Verifier.Held A)

/-- The verifier's lincheck, after `zerocheckPart`: its coins, its rounds, the circuit fold and the last tie. -/
def lincheckPart (st : Verifier.Reducing) (p : _root_.Flock.Proof)
    (x : Array F128 × F128 × Array F128 × Array (String × A)) : TM (Verifier.Reduced A) := do
  label "flock-lincheck-v0"
  let alpha ← sample
  let beta ← sample
  let cl ← steps ((Verifier.lincheckRounds h).round x.1 p) (st.kLog - 6) (Verifier.lincheckClaim h p (alpha, beta), #[])
  let comb ← Verifier.foldedCircuit st x.2.1 x.2.2.1 (alpha, beta) cl.2
  let third ← h.tie .lincheckFinal cl.1 (h.combine comb (Verifier.partials h p))
  let skip ← Verifier.lastCoin p
  return Verifier.reduced h p ⟨x.2.1, x.2.2.1, x.1⟩ ⟨skip, cl.2.reverse⟩ (x.2.2.2 ++ third)

/-- `sumchecks` is the zerocheck, then the lincheck. -/
theorem sumchecks_split (st : Verifier.Reducing) (pads : Option ByteArray) (p : _root_.Flock.Proof) :
    Verifier.sumchecks h st pads p = zerocheckPart h st pads p >>= lincheckPart h st p := by
  simp only [Verifier.sumchecks, zerocheckPart, lincheckPart, Verifier.lincheckCoins, bind_assoc, pure_bind]

end Program

section Mirror

variable {C : Type} (ch : Prover.Channel C) {A : Type}

theorem mirror_lastCoin (xs : Array F128) {P : _root_.Flock.Proof} (hz : P.lincheck.zPartial = xs)
    {s : Prover.Talk C} {v : F128} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.lastCoin ch xs) s = .ok ((v, t), c)) : Mirrors (Verifier.lastCoin P) s.1 v t := by
  unfold Prover.lastCoin at hrun
  unfold Verifier.lastCoin
  rw [hz]
  obtain ⟨r₁, e₁, hrun⟩ := go_bind_ok hrun
  exact (mirror_absorbSlice _ e₁).bind (mirror_sample ch hrun)

/-- **The lincheck, paired**: from the zerocheck's point `zc`, the prover's lincheck returns its proof part and point,
made of its coins `α`, `β`, the rounds' (`res`) and `r′`, on the tables the circuit fold gives; and the verifier's
lincheck on any proof carrying them reads the recorded rounds wherever its circuit fold returns and its tie passes. -/
theorem lincheck_mirror (h : Verifier.Held A) (send : Prover.Sends) (st : Verifier.Reducing) (tr : Prover.Table)
    (zc : ZcOut) (hk : st.kLog = st.fold.kLog) {s : Prover.Talk C} {out : LincheckProof × LcOut} {t : Transcript}
    {c : C} (hrun : Prover.go (Prover.lincheck ch send st tr zc) s = .ok ((out, t), c)) :
    ∃ (alpha beta rPrime : F128) (tabs : Array F128 × Array F128) (res : Prover.Rounds (Array F128 × Array F128)),
      Prover.lincheckTables st tr zc (alpha, beta) = .ok tabs ∧
      res.2.1.size = st.fold.kLog - 6 ∧ res.2.2.size = st.fold.kLog - 6 ∧
      res.1 = track Prover.lincheckRounds.fold (fun i => res.2.1[i]!) tabs (st.fold.kLog - 6) ∧
      (∀ i < st.fold.kLog - 6, res.2.2[i]! = sentAt send Prover.lincheckRounds i
        (Prover.lincheckRounds.message i zc.rRest (track Prover.lincheckRounds.fold (fun i => res.2.1[i]!) tabs i))) ∧
      out = (⟨res.2.2, send.row .zPartial res.1.2⟩,
        { w := dot (skipWeights rPrime) res.1.2, rPrime, rIn := res.2.1.reverse }) ∧
      ∀ P : _root_.Flock.Proof, P.lincheck = out.1 → ∀ x : Array F128 × F128 × Array F128 × Array (String × A),
        ∀ comb third, Verifier.foldedCircuit st x.2.1 x.2.2.1 (alpha, beta) res.2.1 = .ok comb →
          h.tie .lincheckFinal (claimAt (Verifier.lincheckRounds h) x.1 P (fun i => res.2.1[i]!)
            (Verifier.lincheckClaim h P (alpha, beta)) (st.kLog - 6)) (h.combine comb (Verifier.partials h P)) =
            .ok third →
          Mirrors (lincheckPart h st P x) s.1 (Verifier.reduced h P ⟨x.2.1, x.2.2.1, x.1⟩ ⟨rPrime, res.2.1.reverse⟩
            (x.2.2.2 ++ third)) t := by
  unfold Prover.lincheck Prover.lincheckCoins at hrun
  simp only [bind_assoc, pure_bind] at hrun
  obtain ⟨r₁, h₁, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₂, h₂, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₃, h₃, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₄, h₄, hrun⟩ := go_bind_ok hrun
  obtain ⟨htabs, ht₄, -⟩ := mirror_liftM h₄
  obtain ⟨r₅, h₅, hrun⟩ := go_bind_ok hrun
  obtain ⟨hc, hm, htb, hmsg, hmir⟩ := rounds_mirror ch Prover.lincheckRounds send (Verifier.lincheckRounds h) zc.rRest
    zc.rRest default _ (h.one 0 .finalA) _ _ _ _ _ h₅
  obtain ⟨r₆, h₆, hrun⟩ := go_bind_ok hrun
  obtain ⟨rfl, rfl, -⟩ := go_pure_ok hrun
  refine ⟨r₂.1.1, r₃.1.1, r₆.1.1, r₄.1.1, r₅.1.1, htabs, hc, hm, htb, hmsg, rfl,
    fun P hP x comb third hcomb hthird => ?_⟩
  unfold lincheckPart
  have e : (Prover.after_ r₄).1 = (Prover.after_ r₃).1 := ht₄
  obtain ⟨-, -, -, -, hmir⟩ := rounds_mirror ch Prover.lincheckRounds send (Verifier.lincheckRounds h) zc.rRest
    x.1 P _ (Verifier.lincheckClaim h P (r₂.1.1, r₃.1.1)) _ _ _ _ _ h₅
  rw [e, ← hk] at hmir
  refine (mirror_label _ h₁).bind ((mirror_sample ch h₂).bind ((mirror_sample ch h₃).bind ?_))
  refine (hmir fun i _ => by show P.lincheck.rounds[i]! = _; rw [hP]).bind (Mirrors.lift hcomb (Mirrors.lift hthird ?_))
  exact (mirror_lastCoin ch _ (by rw [hP]) h₆).bind (Mirrors.pure _ _)

end Mirror

/-! ## The last tie passes -/

section Complete

open FlockComplete.Replay FlockLevel3 FlockSoundness FlockSoundness.Refine

variable {C : Type} (ch : Prover.Channel C)

theorem lincheckTables_ok {st : Verifier.Reducing} {tr : Prover.Table} {zc : ZcOut} {α β : F128}
    {tabs : Array F128 × Array F128} (h : Prover.lincheckTables st tr zc (α, β) = .ok tabs) :
    ∃ full, st.fold.fold α (skipWeights zc.z) (zc.rho.extract 0 (st.fold.kLog - 6)) = .ok full ∧
      tabs = (full.modify st.fold.pin (· + β), Lc.zr0 st.fold st.m (traceOf tr) zc) := by
  unfold Prover.lincheckTables at h
  dsimp only at h
  cases hf : st.fold.fold α (skipWeights zc.z) (zc.rho.extract 0 (st.fold.kLog - 6)) with
  | error e => rw [hf] at h; cases h
  | ok full => rw [hf] at h; cases h; exact ⟨full, rfl, rfl⟩

/-- The prover's lincheck coins as `Replay.Lc`'s. -/
def lcChallengesOf (α β rPrime : F128) (ts : Array F128) : Lc.Challenges :=
  ⟨fun _ => α, fun _ => β, fun j _ => ts[j]!, fun _ => rPrime⟩

theorem lincheck_track (c : CircuitFold) (m : Nat) (trc : FlockComplete.Trace) (zc : ZcOut) (full : Array F128)
    (cs : Lc.Challenges) : ∀ i, track Prover.lincheckRounds.fold cs.τ
      (Lc.combT c full cs 0, Lc.zrT c m trc zc cs 0) i = (Lc.combT c full cs i, Lc.zrT c m trc zc cs i)
  | 0 => rfl
  | i + 1 => by rw [track, lincheck_track c m trc zc full cs i]; rfl

theorem pushes_self {α : Type} [Inhabited α] (a : Array α) {n : Nat} (hn : a.size = n) :
    pushes (fun i => a[i]!) n = a :=
  array_ext! (by rw [pushes_size, hn]) fun i hi => by rw [pushes_get _ _ i (by rw [pushes_size] at hi; exact hi)]

/-- The verifier's lincheck fold in the clear is `Refine.lStep`'s. -/
theorem lincheck_claimAt (coordinates : Array F128) (P : _root_.Flock.Proof) (ρ : Nat → F128) (x : F128) :
    ∀ n, claimAt (Verifier.lincheckRounds Verifier.clear) coordinates P ρ x n =
      (Flock.RecAlgebra.lcFold P.lincheck (fun j => #[ρ j]) n x).1
  | 0 => rfl
  | n + 1 => by
    have e : ∀ a b c : F128, a * b * c = a * (b * c) := fun a b c => fOf_injective (by simp only [fOf_mul]; ring)
    rw [claimAt, Lc.lcFold_succ, lincheck_claimAt coordinates P ρ x n]
    simp only [lStep]
    rw [e]
    rfl

/-- **The verifier's sumchecks accept the honest prover's**, for every way of sending that holding undoes: on the trace
of a witness of a statement its circuit fold realizes, satisfying `a·b = c` bitwise, where no coordinate of the
zerocheck's point is `1`, the whole `sumchecks`, on any proof carrying the prover's reduce parts, run on the rounds the
prover recorded, returns, every round read, and the constraints it leaves hold; its points are the prover's, and the
two claims' values it holds read as the prover's true ones. -/
theorem sumchecks_complete {A : Type} [Inhabited A] {h : Verifier.Held A} {send : Prover.Sends}
    {R : A → F128 → Prop} {Q : Array (String × A) → Prop} (st : Verifier.Reducing)
    (U : Undoes h send (st.m - 6) (st.kLog - 6) R Q) (pads : Option ByteArray) (cap : ByteArray)
    (tr : Prover.Table) (hm : 14 ≤ st.m)
    (hk : st.kLog = st.fold.kLog) (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!)
    (S : Model.Statement) (hc : FoldRealizes st.fold S)
    (hfd : ∀ (α β : F128) (lw ρ ts v : Array F128), st.fold.fold α lw ρ = .ok v → ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (hmS : st.m = S.m) (w : Model.Witness S.m) (hpin : ∀ o, S.block w o S.pin = 1)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : FlockLevel3.GF128))
    (ha : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.az a.val = ((aVec S w a).val : FlockLevel3.GF128))
    (hb : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.bz a.val = ((bVec S w a).val : FlockLevel3.GF128))
    {s : Prover.Talk C} {r : Prover.Reduced} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.reduce ch send st pads cap tr) s = .ok ((r, t), c))
    (hr : ∀ k < r.zc.rRest.size, r.zc.rRest[k]! ≠ 1) (P : _root_.Flock.Proof)
    (hcap : P.cap.foldl (· ++ ·) ByteArray.empty = cap) (hPz : P.zerocheck = r.zerocheck)
    (hPl : P.lincheck = r.lincheck) :
    ∃ red, Mirrors (Verifier.sumchecks h st pads P) s.1 red t ∧ Q red.constraints ∧
      red.zerocheck = ⟨r.zc.z, r.zc.rho, r.zc.rRest⟩ ∧ red.lincheck = ⟨r.lc.rPrime, r.lc.rIn⟩ ∧ R red.w r.lc.w ∧
      R red.c r.zc.vC := by
  unfold Prover.reduce at hrun
  obtain ⟨⟨⟨zo, t₁⟩, c₁⟩, hz₁, hrun⟩ := go_bind_ok hrun
  obtain ⟨⟨⟨lo, t₂⟩, c₂⟩, hl₂, hrun⟩ := go_bind_ok hrun
  obtain ⟨rfl, rfl, -⟩ := go_pure_ok hrun
  obtain ⟨cons, hq, mz⟩ := zerocheck_complete ch st U pads cap tr hm hab hz₁ hr P hcap hPz
  obtain ⟨outer, z, res, hsize, hcz, hlen, htb, hmsg, rfl, -⟩ := zerocheck_mirror ch h send st pads cap tr hz₁
  obtain ⟨α, β, rPrime, tabs, res', htabs, hc', hm', htb', hmsg', rfl, hmir⟩ :=
    lincheck_mirror ch h send st tr _ hk hl₂
  obtain ⟨full, hfull, rfl⟩ := lincheckTables_ok htabs
  set zcs := challengesOf outer z res.2.1
  set trc := traceOf tr
  have hcr : zcs.r st.m = pinned ++ outer := by
    simp only [zcs, Zc.Challenges.r, challengesOf, map_range_get outer hsize]
  set zc : ZcOut := ⟨z, res.2.1, pinned ++ outer, res.1.1[0]!, res.1.2[0]!,
    dot (lagrange nodesL den6Inv z) (Prover.firstRows st tr (pinned ++ outer)).2⟩ with hzc
  have hzout : zc = Zc.out st.m zcs trc := by
    have hp : pushes zcs.ρ (st.m - 6) = res.2.1 := pushes_self res.2.1 hcz
    unfold Zc.out Zc.proof
    rw [hcr, hp, hzc, htb, zerocheck_track]
    rfl
  set cs := lcChallengesOf α β rPrime res'.2.1
  have hfold : st.fold.fold (cs.ca 0) (skipWeights (Zc.out st.m zcs trc).z)
      ((Zc.out st.m zcs trc).rho.extract 0 (st.fold.kLog - 6)) = .ok full := by
    rw [← hzout]; exact hfull
  obtain ⟨comb, hcomb, hsz, hfin⟩ := Lc.lcAlgebra_of S st.fold hc hfd st.m hmS w hpin trc hz ha hb zcs cs full hfold
  rw [← hzout] at hcomb hfin
  have htrk : track Prover.lincheckRounds.fold (fun i => res'.2.1[i]!)
      (full.modify st.fold.pin (· + β), Lc.zr0 st.fold st.m trc zc) =
      track Prover.lincheckRounds.fold cs.τ (Lc.combT st.fold full cs 0, Lc.zrT st.fold st.m trc zc cs 0) := rfl
  -- the proof as it would be in the clear
  let P₀ : _root_.Flock.Proof := { P with lincheck := Lc.proof st.fold st.m trc zc full cs }
  have hs : P.lincheck = sentLincheck send (st.kLog - 6) P₀.lincheck := by
    rw [hPl]
    show (⟨res'.2.2, send.row .zPartial res'.1.2⟩ : LincheckProof) = _
    unfold sentLincheck
    simp only [P₀, Lc.proof]
    rw [htb', htrk, lincheck_track]
    refine congrArg (fun x => (⟨x, _⟩ : LincheckProof)) (array_ext! (by simp [hm', sentRounds, hk]) fun i hi => ?_)
    rw [sentRounds_get _ _ _ (by omega), pushes_get _ _ i (by omega), hmsg' i (by omega), htrk, lincheck_track]
    rfl
  have hts : pushes cs.τ (st.fold.kLog - 6) = res'.2.1 := pushes_self _ hc'
  rw [hts] at hcomb
  have hfc : Verifier.foldedCircuit st zc.z zc.rho (α, β) res'.2.1 = .ok comb := by
    have hcomb' : st.fold.folded α β (skipWeights zc.z) (zc.rho.extract 0 (st.fold.kLog - 6)) res'.2.1 = .ok comb :=
      hcomb
    unfold Verifier.foldedCircuit
    rw [hk, hcomb']
    show (if (comb.size == 64) = true then pure comb else throw _ : V _) = _
    rw [hsz]
    rfl
  have hst : zc.vA * α + zc.vB + β = cs.ca 0 * zc.vA + zc.vB + cs.cb 0 := by
    apply fOf_injective
    simp only [fOf_add, fOf_mul]
    show fOf zc.vA * fOf α + fOf zc.vB + fOf β = fOf α * fOf zc.vA + fOf zc.vB + fOf β
    ring
  have hclaim : claimAt (Verifier.lincheckRounds Verifier.clear) zc.rRest P₀ (fun i => res'.2.1[i]!)
      (zc.vA * α + zc.vB + β) (st.kLog - 6) = dot comb P₀.lincheck.zPartial := by
    rw [lincheck_claimAt, hst, hk]
    exact hfin
  have hx : R (Verifier.lincheckClaim h P (α, β)) (zc.vA * α + zc.vB + β) := by
    have hA : P.zerocheck.finalA = send.one .finalA zc.vA := by rw [hPz]
    have hB : P.zerocheck.finalB = send.one .finalB zc.vB := by rw [hPz]
    unfold Verifier.lincheckClaim
    rw [hA, hB]
    exact U.shift _ (U.add (U.times _ (U.one _ _ trivial)) (U.one _ _ trivial))
  obtain ⟨third, e₃, q₃⟩ := U.tie .lincheckFinal
    (hclaim ▸ U.lincheckClaimAt hs zc.rRest (fun i => res'.2.1[i]!) hx) (U.partials hs hsz)
  rw [sumchecks_split]
  refine ⟨_, mz.bind (hmir P hPl _ comb third hfc e₃), U.append hq q₃, rfl, rfl, ?_, ?_⟩
  · have hzp : P₀.lincheck.zPartial = res'.1.2 := by
      simp only [P₀, Lc.proof]
      rw [htb', htrk, lincheck_track]
    have hw := U.partials hs (FlockSoundness.Refine.skipWeights_size rPrime)
    rwa [hzp] at hw
  · show R (Verifier.finalC h P) _
    unfold Verifier.finalC
    rw [hPz]
    exact U.one _ _ trivial

/-- **The clear sumchecks accept the honest prover's**: `sumchecks_complete` where numbers are sent as they are. -/
theorem sumchecks_accepts (st : Verifier.Reducing) (cap : ByteArray) (tr : Prover.Table) (hm : 14 ≤ st.m)
    (hk : st.kLog = st.fold.kLog) (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!)
    (S : Model.Statement) (hc : FoldRealizes st.fold S)
    (hfd : ∀ (α β : F128) (lw ρ ts v : Array F128), st.fold.fold α lw ρ = .ok v → ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (hmS : st.m = S.m) (w : Model.Witness S.m) (hpin : ∀ o, S.block w o S.pin = 1)
    (hz : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.z a.val = ((w a).val : FlockLevel3.GF128))
    (ha : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.az a.val = ((aVec S w a).val : FlockLevel3.GF128))
    (hb : ∀ a : Fin (2 ^ S.m), Zc.bitF tr.bz a.val = ((bVec S w a).val : FlockLevel3.GF128))
    {s : Prover.Talk C} {r : Prover.Reduced} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.reduce ch Prover.clear st none cap tr) s = .ok ((r, t), c))
    (hr : ∀ k < r.zc.rRest.size, r.zc.rRest[k]! ≠ 1) (P : _root_.Flock.Proof)
    (hcap : P.cap.foldl (· ++ ·) ByteArray.empty = cap) (hPz : P.zerocheck = r.zerocheck)
    (hPl : P.lincheck = r.lincheck) :
    ∃ red, Mirrors (Verifier.sumchecks Verifier.clear st none P) s.1 red t :=
  (sumchecks_complete ch st (clear_undoes _ _) none cap tr hm hk hab S hc hfd hmS w hpin hz ha hb hrun hr P hcap hPz
    hPl).imp fun _ h => h.1

end Complete

end FlockArgument.Direct
