import Proofs.Flock.Argument.Prover.Masked

/-!
# An honest host exists

`HostIs`, the hypothesis of `runAt_honestReplyFw`, can be met: `hostOf` lists the plain prover's zerocheck and lincheck
messages by pad index, and `hostIs_hostOf` has that it is an honest host.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock FlockComplete FlockComplete.Replay

/-- **The honest host's values** for a rep whose first round is round `L`, by pad index. -/
def hostVals (coin : ℕ → ℕ → F128) (st : Setup) (lay : Zk.PadLayout) (tr : Trace) (L : ℕ) : Array F128 :=
  let zcs := FlockComplete.zcCoins coin L
  let zo := Zc.out st.m zcs tr
  let lcs := FlockComplete.lcCoins coin (L + 3 + (st.m - 6)) (st.fold.kLog - 6)
  let full := match st.fold.fold (coin (L + 3 + (st.m - 6)) 0) (skipWeights zo.z)
      (zo.rho.extract 0 (st.fold.kLog - 6)) with
    | .ok v => v
    | .error _ => #[]
  (Array.range (lay.zp 64)).map fun i =>
    if i < 64 then (Zc.r1ab tr (st.m - 6) (zcs.r st.m))[i]!
    else if i < 128 then (Zc.r1c tr (st.m - 6) (zcs.r st.m))[i - 64]!
    else if i < lay.fa then
      let g := Zc.msg tr (st.m - 6) (zcs.r st.m) zcs.z zcs.ρ ((i - 128) / 2)
      if (i - 128) % 2 = 0 then g.1 else g.2
    else if i = lay.fa then (Zc.tab (st.m - 6) zcs.z zcs.ρ tr.az (st.m - 6))[0]!
    else if i = lay.fb then (Zc.tab (st.m - 6) zcs.z zcs.ρ tr.bz (st.m - 6))[0]!
    else if i = lay.fc then dot (lagrange nodesL den6Inv zcs.z) (Zc.r1c tr (st.m - 6) (zcs.r st.m))
    else if i < lay.zp 0 then
      let g := Lc.msg st.fold st.m tr zo full lcs ((i - lay.fc - 1) / 2)
      if (i - lay.fc - 1) % 2 = 0 then g.1 else g.2
    else (Lc.zrT st.fold st.m tr zo lcs (st.fold.kLog - 6))[i - lay.zp 0]!

theorem hostHonest_hostVals (coin : ℕ → ℕ → F128) (st : Setup) (k0 : ℕ) (hkL : st.fold.kLog = st.kLog) (tr : Trace)
    (L : ℕ) : HostHonest coin st (Zk.PadLayout.new st.m st.kLog k0) tr L
      (hostVals coin st (Zk.PadLayout.new st.m st.kLog k0) tr L) := by
  set lay := Zk.PadLayout.new st.m st.kLog k0 with hlay
  have h1 : lay.nMlv = st.m - 6 := rfl
  have h2 : lay.nLc = st.fold.kLog - 6 := by rw [hkL]; rfl
  have hz : lay.zp 64 = lay.fc + 1 + 2 * lay.nLc + 0 + 64 := rfl
  have hz0 : lay.zp 0 = lay.fc + 1 + 2 * lay.nLc + 0 + 0 := rfl
  have hfa : lay.fa = 128 + 2 * lay.nMlv := rfl
  have hfb : lay.fb = lay.fa + 1 := rfl
  have hfc : lay.fc = lay.fa + 2 := rfl
  have get : ∀ {f : ℕ → F128} {i : ℕ}, i < lay.zp 64 → ((Array.range (lay.zp 64)).map f)[i]! = f i := fun h =>
    ZkServer.Finish.Fast.getElem!_range_map _ h
  constructor
  · intro i hi
    have e : lay.r1ab i = i := rfl
    unfold hostVals
    rw [get (i := lay.r1ab i) (by omega), e, ite_eq_left hi]
  · intro i hi
    have e : lay.r1c i = 64 + i := rfl
    unfold hostVals
    rw [get (i := lay.r1c i) (by omega), e, ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left]
  · intro i hi
    have e0 : lay.ml i 0 = 128 + 2 * i + 0 := rfl
    have e1 : lay.ml i 1 = 128 + 2 * i + 1 := rfl
    refine Prod.ext ?_ ?_ <;> dsimp only <;> unfold hostVals
    · rw [get (i := lay.ml i 0) (by omega), e0]
      iterate 2 rw [ite_eq_right (by omega)]
      rw [ite_eq_left (by omega), show (128 + 2 * i + 0 - 128) / 2 = i by omega]
      dsimp only
      rw [ite_eq_left (by omega)]
    · rw [get (i := lay.ml i 1) (by omega), e1]
      iterate 2 rw [ite_eq_right (by omega)]
      rw [ite_eq_left (by omega), show (128 + 2 * i + 1 - 128) / 2 = i by omega]
      dsimp only
      rw [ite_eq_right (by omega)]
  · unfold hostVals
    rw [get (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl]
  · unfold hostVals
    rw [get (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl]
  · unfold hostVals
    rw [get (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left rfl]
  · intro full hf j hj
    have e0 : lay.lc j 0 = lay.fc + 1 + 2 * j + 0 := rfl
    have e1 : lay.lc j 1 = lay.fc + 1 + 2 * j + 1 := rfl
    refine Prod.ext ?_ ?_ <;> dsimp only <;> unfold hostVals
    · rw [get (i := lay.lc j 0) (by omega), e0]
      iterate 6 rw [ite_eq_right (by omega)]
      rw [ite_eq_left (by omega), show (lay.fc + 1 + 2 * j + 0 - lay.fc - 1) / 2 = j by omega]
      dsimp only
      rw [ite_eq_left (by omega), hf]
    · rw [get (i := lay.lc j 1) (by omega), e1]
      iterate 6 rw [ite_eq_right (by omega)]
      rw [ite_eq_left (by omega), show (lay.fc + 1 + 2 * j + 1 - lay.fc - 1) / 2 = j by omega]
      dsimp only
      rw [ite_eq_right (by omega), hf]
  · intro i hi
    have e : lay.zp i = lay.fc + 1 + 2 * lay.nLc + 0 + i := rfl
    unfold hostVals
    rw [get (by omega)]
    iterate 7 rw [ite_eq_right (by omega)]
    rw [show lay.zp i - lay.zp 0 = i by omega]

/-- The honest host: the plain prover's values on the witness with its mask slot set from the tape. -/
def hostOf (t : Flock.Stmt) (w : Claims.Flock.Wit) (ω : TapeZk) (A : ℕ → Hash.Msg) (_i _r L : ℕ) : Array F128 :=
  match Zk.schedule t.wideLeaf t.m with
  | .ok v => hostVals (fun k => coinOf (A k)) (Setup.ofCircuit t)
      (Zk.PadLayout.new (Setup.ofCircuit t).m (Setup.ofCircuit t).kLog v.1.k0) (traceW t w ω) L
  | .error _ => #[]

/-- **An honest host exists**, for every statement, witness and tape. -/
theorem hostIs_hostOf (t : Flock.Stmt) (w : Claims.Flock.Wit) (ω : TapeZk) : HostIs t w ω (hostOf t w ω) := by
  intro v hv A r L
  unfold hostOf
  rw [hv]
  exact hostHonest_hostVals _ _ _ rfl _ _

end FlockArgument.Prover
