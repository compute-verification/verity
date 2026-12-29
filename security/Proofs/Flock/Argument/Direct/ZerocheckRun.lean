import Proofs.Flock.Argument.Direct.Mirror
import Proofs.Flock.Argument.Direct.Undoes
import Proofs.Flock.Claims.Complete.Replay.ZerocheckAlgebra

/-!
# The verifier's zerocheck accepts what the honest prover recorded

`zerocheck_mirror`: the prover's zerocheck (`Prover.zerocheck`, for any way of sending) records its rounds, and the
verifier's zerocheck (`zerocheckPart`, the first part of `sumchecks`, through the `zerocheckFinal` tie), for any way of
holding a number, run on those rounds, reads each of them, at the coins the prover drew, wherever its two ties pass.
`zerocheck_complete`: they pass, for every way of sending that holding undoes (`Undoes`), on a table satisfying
`a·b = c` where no coordinate of the point is `1`; the prover's messages are `Replay.Zc.proof`'s as sent
(`zerocheck_proof`), whose fold `Zc.fold_final` ends at `final_a · final_b`. `zerocheck_accepts` is its clear case.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)
open Verity.Flock.Argument
open FlockArgument.Shared (foldRounds)

section Program

variable {A : Type} [Inhabited A] (h : Verifier.Held A)

/-- The verifier's zerocheck: `sumchecks` through its second tie and the absorbing of the final values. -/
def zerocheckPart (st : Verifier.Reducing) (pads : Option ByteArray) (p : _root_.Flock.Proof) :
    TM (Array F128 × F128 × Array F128 × Array (String × A)) := do
  Verifier.bindStatement st pads p
  let coordinates ← Verifier.outerPoint st
  let z ← Verifier.firstCoin p
  let first ← h.tie .cEval (Verifier.valueC h p z) (Verifier.finalC h p)
  let cp ← steps ((Verifier.zerocheckRounds h).round coordinates p) (st.m - 6) (Verifier.zerocheckClaim h p z, #[])
  let second ← h.tie .zerocheckFinal cp.1 (h.product p.zerocheck.finalA p.zerocheck.finalB)
  absorbF p.zerocheck.finalA
  absorbF p.zerocheck.finalB
  return (coordinates, z, cp.2, first ++ second)

end Program

section Mirror

variable {C : Type} (ch : Prover.Channel C)

theorem mirror_bindStatement (st : Verifier.Reducing) (pads : Option ByteArray) (cap : ByteArray)
    {P : _root_.Flock.Proof} (hcap : P.cap.foldl (· ++ ·) ByteArray.empty = cap) {s : Prover.Talk C} {v : Unit}
    {t : Transcript} {c : C} (hrun : Prover.go (Prover.bindStatement st pads cap : Prover.PM C Unit) s = .ok ((v, t), c)) :
    Mirrors (Verifier.bindStatement st pads P) s.1 v t := by
  unfold Prover.bindStatement at hrun
  unfold Verifier.bindStatement
  rw [hcap]
  obtain ⟨r₁, h₁, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₂, h₂, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₃, h₃, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₄, h₄, hrun⟩ := go_bind_ok hrun
  refine (mirror_label _ h₁).bind ((mirror_absorbBytes _ h₂).bind ((mirror_absorbBytes _ h₃).bind
    ((mirror_label _ h₄).bind ?_)))
  cases pads with
  | none => obtain ⟨rfl, rfl, -⟩ := go_pure_ok hrun; exact Mirrors.pure _ _
  | some root =>
    obtain ⟨r₅, h₅, hrun⟩ := go_bind_ok hrun
    exact (mirror_label _ h₅).bind (mirror_absorbBytes _ hrun)

theorem mirror_outerPoint (st : Verifier.Reducing) {s : Prover.Talk C} {v : Array F128} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.outerPoint ch st) s = .ok ((v, t), c)) :
    ∃ outer : Array F128, outer.size = st.m - 13 ∧ v = pinned ++ outer ∧ Mirrors (Verifier.outerPoint st) s.1 v t := by
  unfold Prover.outerPoint Prover.sampleVec at hrun
  obtain ⟨r₁, h₁, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₂, h₂, hrun⟩ := go_bind_ok hrun
  obtain ⟨rfl, rfl, -⟩ := go_pure_ok hrun
  exact ⟨_, squeeze_size ch _ _ h₂, rfl, (mirror_squeeze ch _ _ h₁).bind ((mirror_squeeze ch _ _ h₂).bind
    (Mirrors.pure _ _))⟩

theorem mirror_firstCoin (rows : Array F128 × Array F128) {P : _root_.Flock.Proof}
    (h₁ : P.zerocheck.round1ab = rows.1) (h₂ : P.zerocheck.round1c = rows.2) {s : Prover.Talk C} {v : F128}
    {t : Transcript} {c : C} (hrun : Prover.go (Prover.firstCoin ch rows) s = .ok ((v, t), c)) :
    Mirrors (Verifier.firstCoin P) s.1 v t := by
  unfold Prover.firstCoin at hrun
  unfold Verifier.firstCoin
  rw [h₁, h₂]
  obtain ⟨r₁, e₁, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₂, e₂, hrun⟩ := go_bind_ok hrun
  exact (mirror_absorbSlice _ e₁).bind ((mirror_absorbSlice _ e₂).bind (mirror_sample ch hrun))

variable {A : Type} [Inhabited A]

/-- **The zerocheck, paired.** The prover's zerocheck from `s` returns its proof part and point, made of its coins:
the outer coins, `z`, and the residual rounds' (`res`), at whose coins it folds its tables and sends each round's
message; and the verifier's zerocheck on any proof carrying them, for any held number whose two ties pass, reads the
recorded rounds from `s` to `t`. -/
theorem zerocheck_mirror (h : Verifier.Held A) (send : Prover.Sends) (st : Verifier.Reducing) (pads : Option ByteArray)
    (cap : ByteArray) (tr : Prover.Table) {s : Prover.Talk C} {out : ZerocheckProof × ZcOut} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.zerocheck ch send st pads cap tr) s = .ok ((out, t), c)) :
    ∃ (outer : Array F128) (z : F128) (res : Prover.Rounds (Array F128 × Array F128)),
      outer.size = st.m - 13 ∧ res.2.1.size = st.m - 6 ∧ res.2.2.size = st.m - 6 ∧
      res.1 = track (Prover.zerocheckRounds st.m).fold (fun i => res.2.1[i]!) (Prover.zerocheckTables st tr z)
        (st.m - 6) ∧
      (∀ i < st.m - 6, res.2.2[i]! = sentAt send (Prover.zerocheckRounds st.m) i
        ((Prover.zerocheckRounds st.m).message i (pinned ++ outer)
          (track (Prover.zerocheckRounds st.m).fold (fun i => res.2.1[i]!) (Prover.zerocheckTables st tr z) i))) ∧
      out = (⟨send.row .ab (Prover.firstRows st tr (pinned ++ outer)).1,
          send.row .c (Prover.firstRows st tr (pinned ++ outer)).2, res.2.2, send.one .finalA res.1.1[0]!,
          send.one .finalB res.1.2[0]!,
          send.one .finalC (dot (lagrange nodesL den6Inv z) (Prover.firstRows st tr (pinned ++ outer)).2)⟩,
        { z, rho := res.2.1, rRest := pinned ++ outer, vA := res.1.1[0]!, vB := res.1.2[0]!,
          vC := dot (lagrange nodesL den6Inv z) (Prover.firstRows st tr (pinned ++ outer)).2 }) ∧
      ∀ P : _root_.Flock.Proof, P.cap.foldl (· ++ ·) ByteArray.empty = cap → P.zerocheck = out.1 →
        ∀ first second, h.tie .cEval (Verifier.valueC h P z) (Verifier.finalC h P) = .ok first →
          h.tie .zerocheckFinal (claimAt (Verifier.zerocheckRounds h) (pinned ++ outer) P (fun i => res.2.1[i]!)
            (Verifier.zerocheckClaim h P z) (st.m - 6)) (h.product P.zerocheck.finalA P.zerocheck.finalB) =
            .ok second →
          Mirrors (zerocheckPart h st pads P) s.1 (pinned ++ outer, z, res.2.1, first ++ second) t := by
  unfold Prover.zerocheck at hrun
  obtain ⟨r₁, h₁, hrun⟩ := go_bind_ok hrun
  obtain ⟨⟨⟨v₂, t₂⟩, c₂⟩, h₂, hrun⟩ := go_bind_ok hrun
  obtain ⟨outer, hsize, rfl, m₂⟩ := mirror_outerPoint ch st h₂
  dsimp only at hrun
  obtain ⟨r₃, h₃, hrun⟩ := go_bind_ok hrun
  obtain ⟨r₄, h₄, hrun⟩ := go_bind_ok hrun
  obtain ⟨hc, hm, htb, hmsg, -⟩ := rounds_mirror ch (Prover.zerocheckRounds st.m) send
    (Verifier.zerocheckRounds h) (pinned ++ outer) (pinned ++ outer) default _ default _ _ _ _ _ h₄
  obtain ⟨r₅, h₅, hrun⟩ := go_bind_ok hrun
  obtain ⟨rfl, rfl, -⟩ := go_pure_ok hrun
  unfold Prover.finals at h₅
  obtain ⟨r₆, h₆, h₅⟩ := go_bind_ok h₅
  refine ⟨outer, r₃.1.1, r₄.1.1, hsize, hc, hm, htb, hmsg, rfl, fun P hcap hP first second hfirst hsecond => ?_⟩
  unfold zerocheckPart
  refine (mirror_bindStatement st pads cap hcap h₁).bind (m₂.bind ?_)
  refine (mirror_firstCoin ch _ (by rw [hP]) (by rw [hP]) h₃).bind (Mirrors.lift hfirst ?_)
  obtain ⟨-, -, -, -, hmir⟩ := rounds_mirror ch (Prover.zerocheckRounds st.m) send
    (Verifier.zerocheckRounds h) (pinned ++ outer) (pinned ++ outer) P _ (Verifier.zerocheckClaim h P r₃.1.1) _ _ _ _ _ h₄
  have hmsgs : ∀ i < st.m - 6, (Verifier.zerocheckRounds h).message P i = r₄.1.1.2.2[i]! :=
    fun i _ => congrArg (fun q : ZerocheckProof => q.rounds[i]!) hP
  refine (hmir hmsgs).bind (Mirrors.lift hsecond ?_)
  rw [hP]
  exact (mirror_absorbF _ h₆).bind ((mirror_absorbF _ h₅).bind (Mirrors.pure _ _))

end Mirror

/-! ## The ties pass -/

section Complete

open FlockComplete.Replay

variable {C : Type} (ch : Prover.Channel C)

/-- The prover's table as the deployed model's trace. -/
def traceOf (tr : Prover.Table) : FlockComplete.Trace := ⟨tr.z, tr.az, tr.bz⟩

/-- The prover's coins as `Replay.Zc`'s: the outer coins, `z`, and the residual rounds'. -/
def challengesOf (outer : Array F128) (z : F128) (ρ : Array F128) : Zc.Challenges :=
  ⟨fun _ => 0, fun k => outer[k]!, fun _ => z, fun i _ => ρ[i]!⟩

theorem map_range_get {α : Type} [Inhabited α] (a : Array α) {n : Nat} (hn : a.size = n) :
    (Array.range n).map (fun k => a[k]!) = a :=
  array_ext! (by simp [hn]) fun i hi => by
    simp only [Array.size_map, Array.size_range] at hi
    rw [FlockSoundness.Discharge.Composed.Zerocheck.get_map_range _ hi]

theorem append_get_right {α : Type} [Inhabited α] (a b : Array α) {k : Nat} (hk : k < b.size) :
    (a ++ b)[a.size + k]! = b[k]! := by
  rw [getElem!_pos (a ++ b) (a.size + k) (by simp; omega), getElem!_pos b k hk, Array.getElem_append_right (by omega)]
  simp

theorem zerocheck_track (st : Verifier.Reducing) (tr : Prover.Table) (z : F128) (ρ : Nat → F128) :
    ∀ i, track (Prover.zerocheckRounds st.m).fold ρ (Prover.zerocheckTables st tr z) i =
      (Zc.tab (st.m - 6) z ρ tr.az i, Zc.tab (st.m - 6) z ρ tr.bz i)
  | 0 => rfl
  | i + 1 => by rw [track, zerocheck_track st tr z ρ i]; rfl

theorem foldRounds_claimAt (s : Verifier.Sumcheck F128) (coordinates : Array F128) (p : _root_.Flock.Proof)
    (c : Nat → F128) (x : F128) : ∀ n, (foldRounds s coordinates p c n x).1 = claimAt s coordinates p c x n
  | 0 => rfl
  | n + 1 => by
    rw [foldRounds, List.range'_concat, List.foldl_append, ← foldRounds, List.foldl_cons, List.foldl_nil,
      Nat.zero_add, Nat.one_mul, claimAt, ← foldRounds_claimAt s coordinates p c x n]

/-- **The prover's zerocheck is `Replay.Zc`'s proof** at its coins, each value sent as `send` sends it. -/
theorem zerocheck_proof (send : Prover.Sends) (st : Verifier.Reducing) (tr : Prover.Table) (outer : Array F128) (z : F128)
    (res : Prover.Rounds (Array F128 × Array F128)) (hsize : outer.size = st.m - 13)
    (htb : res.1 = track (Prover.zerocheckRounds st.m).fold (fun i => res.2.1[i]!) (Prover.zerocheckTables st tr z)
      (st.m - 6))
    (hmsg : ∀ i < st.m - 6, res.2.2[i]! = sentAt send (Prover.zerocheckRounds st.m) i
      ((Prover.zerocheckRounds st.m).message i (pinned ++ outer)
        (track (Prover.zerocheckRounds st.m).fold (fun i => res.2.1[i]!) (Prover.zerocheckTables st tr z) i)))
    (hm : res.2.2.size = st.m - 6) :
    (⟨send.row .ab (Prover.firstRows st tr (pinned ++ outer)).1, send.row .c (Prover.firstRows st tr (pinned ++ outer)).2,
      res.2.2, send.one .finalA res.1.1[0]!, send.one .finalB res.1.2[0]!,
      send.one .finalC (dot (lagrange nodesL den6Inv z) (Prover.firstRows st tr (pinned ++ outer)).2)⟩ :
      ZerocheckProof) = sentZerocheck send (st.m - 6) (Zc.proof st.m (challengesOf outer z res.2.1) (traceOf tr)) := by
  have hr : (challengesOf outer z res.2.1).r st.m = pinned ++ outer := by
    simp only [Zc.Challenges.r, challengesOf, map_range_get outer hsize]
  unfold sentZerocheck Zc.proof
  rw [hr, htb, zerocheck_track]
  refine congrArg (fun x => (⟨_, _, x, _, _, _⟩ : ZerocheckProof))
    (array_ext! (by simp [hm, sentRounds]) fun i hi => ?_)
  rw [sentRounds_get _ _ _ (by omega), pushes_get _ _ i (by omega), hmsg i (by omega), zerocheck_track]
  rfl

/-- **The verifier's zerocheck accepts the honest prover's**, for every way of sending that holding undoes: on a table
satisfying `a·b = c` bitwise, where no coordinate of the zerocheck's point is `1`, run on any proof carrying the
prover's part, it reads the rounds the prover recorded, at its coins, and what its two ties leave holds. -/
theorem zerocheck_complete {A : Type} [Inhabited A] {h : Verifier.Held A} {send : Prover.Sends} {k : ℕ}
    {R : A → F128 → Prop} {Q : Array (String × A) → Prop} (st : Verifier.Reducing) (U : Undoes h send (st.m - 6) k R Q)
    (pads : Option ByteArray) (cap : ByteArray) (tr : Prover.Table) (hm : 14 ≤ st.m)
    (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!) {s : Prover.Talk C}
    {out : ZerocheckProof × ZcOut} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.zerocheck ch send st pads cap tr) s = .ok ((out, t), c))
    (hr : ∀ k < out.2.rRest.size, out.2.rRest[k]! ≠ 1) (P : _root_.Flock.Proof)
    (hcap : P.cap.foldl (· ++ ·) ByteArray.empty = cap) (hP : P.zerocheck = out.1) :
    ∃ cons, Q cons ∧ Mirrors (zerocheckPart h st pads P) s.1 (out.2.rRest, out.2.z, out.2.rho, cons) t := by
  obtain ⟨outer, z, res, hsize, hc, hlen, htb, hmsg, rfl, hmir⟩ := zerocheck_mirror ch h send st pads cap tr hrun
  have hpf := zerocheck_proof send st tr outer z res hsize htb hmsg hlen
  set cs := challengesOf outer z res.2.1
  have hcr : cs.r st.m = pinned ++ outer := by
    simp only [cs, Zc.Challenges.r, challengesOf, map_range_get outer hsize]
  have hc1 : ∀ k < st.m - 13, cs.c1 k ≠ 1 := fun k hk => by
    have := hr (pinned.size + k) (by simp only [Array.size_append]; omega)
    rwa [append_get_right _ _ (by omega)] at this
  have hfin := Zc.fold_final hm cs (traceOf tr) hab hc1
  -- the proof as it would be in the clear
  let P₀ : _root_.Flock.Proof := { P with zerocheck := Zc.proof st.m cs (traceOf tr) }
  have hs : P.zerocheck = sentZerocheck send (st.m - 6) P₀.zerocheck := hP.trans hpf
  have hclaim : claimAt (Verifier.zerocheckRounds Verifier.clear) (pinned ++ outer) P₀ (fun i => res.2.1[i]!)
      (Verifier.zerocheckClaim Verifier.clear P₀ z) (st.m - 6) = P₀.zerocheck.finalA * P₀.zerocheck.finalB := by
    rw [← foldRounds_claimAt, fold_claim (pinned ++ outer) res.2.1 P₀ (fun i => res.2.1[i]!) z (st.m - 6)
      (fun _ _ => rfl) _ le_rfl, ← hcr,
      ← Zc.zcFold_fst (cs.r st.m) (Zc.proof st.m cs (traceOf tr)) (fun i => #[cs.ρ i]) res.2.1 (st.m - 6)
        (fun _ _ => rfl) z (st.m - 6) le_rfl]
    exact hfin
  obtain ⟨first, e₁, q₁⟩ := U.tie .cEval (U.valueC hs z) (U.finalC hs)
  obtain ⟨second, e₂, q₂⟩ := U.tie .zerocheckFinal
    (hclaim ▸ U.zerocheckClaimAt hs (pinned ++ outer) (fun i => res.2.1[i]!) z) (U.finalAB hs)
  exact ⟨_, U.append q₁ q₂, hmir P hcap hP first second e₁ e₂⟩

/-- **The clear zerocheck accepts the honest prover's**: `zerocheck_complete` where numbers are sent as they are, and
the ties leave no constraint. -/
theorem zerocheck_accepts (st : Verifier.Reducing) (cap : ByteArray) (tr : Prover.Table) (hm : 14 ≤ st.m)
    (hab : ∀ i < 2 ^ st.m, (tr.az[i]! && tr.bz[i]!) = tr.z[i]!) {s : Prover.Talk C}
    {out : ZerocheckProof × ZcOut} {t : Transcript} {c : C}
    (hrun : Prover.go (Prover.zerocheck ch Prover.clear st none cap tr) s = .ok ((out, t), c))
    (hr : ∀ k < out.2.rRest.size, out.2.rRest[k]! ≠ 1) (P : _root_.Flock.Proof)
    (hcap : P.cap.foldl (· ++ ·) ByteArray.empty = cap) (hP : P.zerocheck = out.1) :
    Mirrors (zerocheckPart Verifier.clear st none P) s.1 (out.2.rRest, out.2.z, out.2.rho, #[]) t := by
  obtain ⟨_, rfl, m⟩ := zerocheck_complete ch st (clear_undoes _ 0) none cap tr hm hab hrun hr P hcap hP
  exact m

end Complete

end FlockArgument.Direct
