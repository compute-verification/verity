import Proofs.Flock.Claims.ZK.FinishBridge
import Proofs.Flock.Claims.ZK.SimPiopGo
import Proofs.Flock.Claims.ZK.InnerBatched
import Proofs.Flock.Claims.ZK.FinishSwBit

/-!
# The deployed masked rep is the analysis's

`Flock.ZkServer.Finish.repFw`, with the frame's rank stop at the opening's label (`repFwAt`), against
`FlockComplete.repPZk`, the rep of the honest masked session, on one tape and at one list of coins.

* `repFwAt stop`: the deployed rep from its own parts (`repPiop`, `repOpening`, `Zk.replay`, `failingOn`, `innerP`),
  stopping at the opening's label where `stop` holds at the rounds so far. `repFwAt_false`: with no stop it is `repFw`.
* `HostHonest`: the values the host passes are the plain prover's at the rep's coins. The Lean server computes none of the
  zerocheck's and lincheck's values; it adds the pads to the ones it is passed.
* `Same`: two runs that sent the same bodies and return the same, or both stop. The texts of the stops may differ.
* `repFwAt_same`: at an honest host, outer coins that are not `1`, and a `stop` that is the session's rank check, the two
  reps are `Same`.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript With FlockComplete FlockComplete.Replay

/-! ## Runs that send the same and end alike -/

/-- **Two runs that send the same bodies and end alike**: both return the same value, or both stop. -/
def Same {α : Type} (x y : Except String α × Array Hash.Msg) : Prop :=
  x.2 = y.2 ∧ ((∃ a, x.1 = .ok a ∧ y.1 = .ok a) ∨ ∃ e e', x.1 = .error e ∧ y.1 = .error e')

theorem Same.refl {α : Type} (x : Except String α × Array Hash.Msg) : Same x x := by
  rcases x with ⟨_ | a, l⟩
  · exact ⟨rfl, .inr ⟨_, _, rfl, rfl⟩⟩
  · exact ⟨rfl, .inl ⟨a, rfl, rfl⟩⟩

theorem Same.of_eq {α : Type} {x y : Except String α × Array Hash.Msg} (h : x = y) : Same x y := h ▸ .refl x

theorem Same.bind {α β : Type} {x y : PS α} {f g : α → PS β} {l : Array Hash.Msg} (hxy : Same (x.go l) (y.go l))
    (hfg : ∀ a l', x.go l = (.ok a, l') → y.go l = (.ok a, l') → Same ((f a).go l') ((g a).go l')) :
    Same ((x >>= f).go l) ((y >>= g).go l) := by
  rw [go_bind, go_bind]
  rcases hx : x.go l with ⟨rx, lx⟩
  rcases hy : y.go l with ⟨ry, ly⟩
  rw [hx, hy] at hxy
  obtain ⟨h1, h2⟩ := hxy
  dsimp only at h1 h2
  subst h1
  rcases h2 with ⟨a, rfl, rfl⟩ | ⟨e, e', rfl, rfl⟩
  · exact hfg a lx hx hy
  · exact ⟨rfl, .inr ⟨e, e', rfl, rfl⟩⟩

theorem Same.bindT {α β : Type} {x y : TMW PS α} {f g : α → TMW PS β} {t : Transcript} {l : Array Hash.Msg}
    (hxy : Same ((x.run t).go l) ((y.run t).go l))
    (hfg : ∀ a t' l', (x.run t).go l = (.ok (a, t'), l') → (y.run t).go l = (.ok (a, t'), l') →
      Same (((f a).run t').go l') (((g a).run t').go l')) :
    Same (((x >>= f).run t).go l) (((y >>= g).run t).go l) := by
  rw [StateT.run_bind, StateT.run_bind]
  exact Same.bind hxy fun p l' h1 h2 => hfg p.1 p.2 l' h1 h2

/-! ## The stopped sends and the pure ones -/

/-- **A run that fits within `n` bodies** is the run cut at `n`: `x` is `y` wherever `y` ends with at most `n`. -/
def fitS (n : ℕ) : Sim PS PS where
  R x y := ∀ l, l.size ≤ (y.go l).2.size ∧ ((y.go l).2.size ≤ n → x.go l = y.go l)
  pure _ _ := ⟨le_rfl, fun _ => rfl⟩
  bind {α β x y f g} hxy hfg l := by
    obtain ⟨h1, h2⟩ := hxy l
    rw [go_bind, go_bind]
    rcases hy : y.go l with ⟨_ | a, l'⟩
    · rw [hy] at h1 h2
      exact ⟨h1, fun h => by rw [h2 h]⟩
    · rw [hy] at h1 h2
      obtain ⟨h3, h4⟩ := hfg a l'
      exact ⟨h1.trans h3, fun h => by rw [h2 (h3.trans h)]; exact h4 h⟩
  throw _ _ := ⟨le_rfl, fun _ => rfl⟩
  lift v _ := by cases v <;> exact ⟨le_rfl, fun _ => rfl⟩

theorem fitS_asks {coin : ℕ → ℕ → F128} {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (n : ℕ) :
    ZkServer.Finish.AsksRel (fitS n) (asksCut coin n) (asksS resp) where
  link a b l := by
    have e : ((asksS resp).link a b).go l =
      (.ok (coinOf (resp l.size)), l.push (FlockDeploy.linkBody a.toList b.toList)) := rfl
    have e' : ((asksCut coin n).link a b).go l =
      ((if n ≤ l.size then throw "past the openings" else pure (coin l.size) : PS _)).go
        (l.push (FlockDeploy.linkBody a.toList b.toList)) := rfl
    rw [e]
    refine ⟨by simp, fun h => ?_⟩
    rw [e', ite_eq_right (by simp at h; omega), hr]
    rfl
  round c l := by
    have e : ((asksS resp).round c).go l = (.ok (coinOf (resp l.size)), l.push (Claims.toMsg c)) := rfl
    rw [e]
    refine ⟨by simp, fun h => ?_⟩
    rw [ZkServer.Finish.asksCut_round_fw, ite_eq_right (by simp at h; omega), hr]

section Rel

variable {M N : Type → Type} [Monad M] [Monad N] [MonadExceptOf String M] [MonadExceptOf String N] [MonadLiftT V M]
  [MonadLiftT V N] (S : Sim M N) {io : Asks M} {io' : Asks N}

open ZkServer.Finish (AsksRel squeezeP_rel sampleP_rel)

theorem zerocheckPZk_rel (hio : AsksRel S io io') (m : ℕ) (digest cap root : ByteArray) (lay : Zk.PadLayout)
    (h : Array F128) (tr : Trace) :
    (S.st Transcript).R (zerocheckPZk io m digest cap root lay h tr) (zerocheckPZk io' m digest cap root lay h tr) := by
  unfold zerocheckPZk sampleVecP
  sim_walk [squeezeP_rel S hio, sampleP_rel S hio]

theorem lincheckPZk_rel (hio : AsksRel S io io') (c : CircuitFold) (m : ℕ) (lay : Zk.PadLayout) (h : Array F128)
    (tr : Trace) (zc : ZcOut) :
    (S.st Transcript).R (lincheckPZk io c m lay h tr zc) (lincheckPZk io' c m lay h tr zc) := by
  unfold lincheckPZk
  sim_walk [sampleP_rel S hio]

theorem ringSwitchP_rel (hio : AsksRel S io io') (tr : Trace) (claims : Array Claim) :
    (S.st Transcript).R (ringSwitchP io tr claims) (ringSwitchP io' tr claims) := by
  unfold ringSwitchP sampleVecP
  sim_walk [squeezeP_rel S hio]

theorem piopPZk_rel (hio : AsksRel S io io') (st : Setup) (lay : Zk.PadLayout) (h : Array F128) (tr : Trace)
    (cap root : ByteArray) (extras : Array Claim) (prior : Array (List F128)) (words : List ℕ) :
    (S.st Transcript).R (piopPZk io st lay h tr cap root extras prior words)
      (piopPZk io' st lay h tr cap root extras prior words) := by
  unfold piopPZk rankCheckP
  sim_walk [zerocheckPZk_rel S hio, lincheckPZk_rel S hio, ringSwitchP_rel S hio]

end Rel

/-! ## The deployed rep with its rank stop -/

section Def

variable {M : Type → Type} [Monad M] [MonadExceptOf String M] [MonadLiftT V M]

/-- The stop at the opening's label, where `stop` holds at the rounds so far. -/
def rankStop (stop : Array Round → Bool) : TMW M Unit := do
  let t ← get
  if stop t.rounds then
    throw s!"{ZkServer.Frame.STOP}degenerate coins: the mask slot's weights are rank-deficient"

/-- **The deployed rep with the frame's rank stop**: `ZkServer.Finish.repFw`, its parts in its order, stopping between
the PIOP and the opening where `stop` holds. -/
def repFwAt (stop : Array Round → Bool) (io : ZkServer.Finish.Asks M) (hs : Hashes M)
    (commit : Level → Array F128 → (ℕ → ByteArray) → M ZkServer.Finish.Commit) (st : Setup) (sch : Flock.Schedule)
    (tPad rep : ℕ) (dom : ByteArray) (g : Array F128) (cm0 : ZkServer.Finish.Commit) (extras : Array Claim)
    (pads : ZkServer.Finish.PadsZk) (ic : ZkServer.Finish.InnerCommit) (vals : Array F128)
    (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) : TMW M Zk.ZkProof := do
  let lay := Zk.PadLayout.new st.m st.kLog sch.k0
  let (zp, lp, claims) ← ZkServer.Finish.repPiop io st lay (ZkServer.Finish.flat cm0.cap) ic.root extras
    fun i => vals[i]! + pads.h[i]!
  rankStop stop
  let (ss, lg, zl, rec) ← ZkServer.Finish.repOpening io commit st sch lay tPad rep g cm0 claims pads.h extra lanePad salt
  let p : Proof := { cap := cm0.cap, params := pcsParams st.merkle sch, zerocheck := zp, lincheck := lp,
                     ringSwitches := ss, ligerito := lg }
  let tr' ← get
  let (rp, _) ← StateT.lift (monadLift ((Zk.replay st lay p ic.root).run (Transcript.init tr'.rounds dom)) :
    M (Zk.Replayed × Transcript))
  let ccAb := Zk.claimCheck rp.claims[0]! ss[0]!
  let ccC := Zk.claimCheck rp.claims[1]! ss[1]!
  let lgc ← StateT.lift (monadLift (Zk.ligeritoConstraints lay rec lg zl) : M (Array (String × Zk.Lin)))
  let cons := rp.cons ++ #[("ring switch ab", rp.abValue.addConst ccAb), ("ring switch c", rp.cValue.addConst ccC)] ++ lgc
  let fails := ZkServer.Finish.failingOn cons pads.h
  if !fails.isEmpty then
    throw s!"{ZkServer.Frame.STOP}the constraints {", ".intercalate fails.toList} fail on the rep's pads"
  let inner ← ZkServer.Finish.innerP io hs lay pads ic zp.finalC cons
  return { proof := p, level0 := zl, inner }

/-- The PIOP with its rank stop, in the analysis's terms: the masked values `mk`, the switched vectors `g`'s. -/
def piopAt (stop : Array Round → Bool) (io : Asks M) (st : Setup) (lay : Zk.PadLayout) (g : Array F128)
    (mk : ℕ → F128) (cap root : ByteArray) (extras : Array Claim) :
    TMW M (ZerocheckProof × LincheckProof × Array (Array F128) × F128 × Array Switched) := do
  let (zp, zc) ← zerocheckCut io st.m st.digest cap root lay mk
  let (lp, lc) ← lincheckCut io st.fold st.m lay mk zc
  rankStop stop
  let claims := abcClaims st.m st.kLog zc lc ++ extras
  let (ss, T, sws) ← ringSwitchCut io (fun k => ZkServer.Finish.switchVec g claims[k]!) claims
  return (zp, lp, ss, T, sws)

/-- **`repFwAt` in the analysis's terms** (`repFwAt_eq`): `ZkServer.Finish.repFwC` with the rank stop. -/
def repAtC (stop : Array Round → Bool) (io : Asks M) (hs : Hashes M) (st : Setup) (sch : Flock.Schedule)
    (tPad rep : ℕ) (dom : ByteArray) (g : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk)
    (ic : InnerCommit) (vals : Array F128) (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) :
    TMW M Zk.ZkProof := do
  let lay := Zk.PadLayout.new st.m st.kLog sch.k0
  let (zp, lp, ss, T, sws) ← piopAt stop io st lay g (fun i => vals[i]! + pads.h[i]!) (flat cm0.cap) ic.root extras
  let (lg, zl, rec) ← ligeritoPZk io (Hashes.ofSha512 Sha512.hash) MerkleScheme.hm96Sha512 sch T cm0 g
    (basisVals sws (st.m - 7)) lay pads.h rep tPad extra lanePad salt (fun _ _ => 0)
  let p : Proof := { cap := cm0.cap, params := pcsParams st.merkle sch, zerocheck := zp, lincheck := lp,
                     ringSwitches := ss, ligerito := lg }
  let tr' ← get
  let (rp, _) ← StateT.lift (monadLift ((Zk.replay st lay p ic.root).run (Transcript.init tr'.rounds dom)) :
    M (Zk.Replayed × Transcript))
  let ccAb := Zk.claimCheck rp.claims[0]! ss[0]!
  let ccC := Zk.claimCheck rp.claims[1]! ss[1]!
  let lgc ← StateT.lift (monadLift (Zk.ligeritoConstraints lay rec lg zl) : M (Array (String × Zk.Lin)))
  let cons := rp.cons ++ #[("ring switch ab", rp.abValue.addConst ccAb), ("ring switch c", rp.cValue.addConst ccC)] ++ lgc
  let fails := ZkServer.Finish.failingOn cons pads.h
  if !fails.isEmpty then
    throw s!"{ZkServer.Frame.STOP}the constraints {", ".intercalate fails.toList} fail on the rep's pads"
  let inner ← innerP io hs lay pads ic zp.finalC cons
  return { proof := p, level0 := zl, inner }

end Def

section Eq

variable {M : Type → Type} [Monad M] [LawfulMonad M] [MonadExceptOf String M] [MonadLiftT V M]

omit [MonadLiftT V M] in
theorem rankStop_false : (rankStop (fun _ => false) : TMW M Unit) = pure () := by
  apply StateT.ext
  intro s
  simp [rankStop]

/-- **With no stop, `repFwAt` is the deployed rep `repFw`.** -/
theorem repFwAt_false (io : ZkServer.Finish.Asks M) (hs : Hashes M)
    (commit : Level → Array F128 → (ℕ → ByteArray) → M ZkServer.Finish.Commit) (st : Setup) (sch : Flock.Schedule)
    (tPad rep : ℕ) (dom : ByteArray) (g : Array F128) (cm0 : ZkServer.Finish.Commit) (extras : Array Claim)
    (pads : ZkServer.Finish.PadsZk) (ic : ZkServer.Finish.InnerCommit) (vals : Array F128)
    (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) :
    repFwAt (fun _ => false) io hs commit st sch tPad rep dom g cm0 extras pads ic vals extra lanePad salt =
      ZkServer.Finish.repFw io hs commit st sch tPad rep dom g cm0 extras pads ic vals extra lanePad salt := by
  unfold repFwAt ZkServer.Finish.repFw ZkServer.Finish.repCons
  simp only [rankStop_false, bind_assoc, pure_bind]

/-- **`repFwAt` is `repAtC`** (`ZkServer.Finish.repFw_eq` with the rank stop): at the server's own commitment and
`hm96-sha512/v1`, at pads with `h_ab = h_a·h_b` and `w = x·y`, in a monad where a throw ends the run. -/
theorem repFwAt_eq (stop : Array Round → Bool) (io : ZkServer.Finish.Asks M) (hs : Hashes M) (st : Setup)
    (hm : st.merkle = MerkleScheme.hm96Sha512) (sch : Flock.Schedule) (tPad rep : ℕ) (dom : ByteArray)
    (g : Array F128) (cm0 : ZkServer.Finish.Commit) (extras : Array Claim) (pads : ZkServer.Finish.PadsZk)
    (ic : ZkServer.Finish.InnerCommit) (vals : Array F128) (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray)
    (hps : pads.h.size = (Zk.PadLayout.new st.m st.kLog sch.k0).len)
    (hab : pads.h[(Zk.PadLayout.new st.m st.kLog sch.k0).hab]! =
      pads.h[(Zk.PadLayout.new st.m st.kLog sch.k0).fa]! * pads.h[(Zk.PadLayout.new st.m st.kLog sch.k0).fb]!)
    (htw : pads.h[(Zk.PadLayout.new st.m st.kLog sch.k0).tw]! =
      pads.h[(Zk.PadLayout.new st.m st.kLog sch.k0).tx]! * pads.h[(Zk.PadLayout.new st.m st.kLog sch.k0).ty]!)
    (hthrow : ∀ {α β : Type} (e : String) (f : α → M β), (throw e : M α) >>= f = throw e) :
    repFwAt stop io hs (fun lv g s => pure (ZkServer.Finish.commitFw lv g s)) st sch tPad rep dom g cm0 extras pads ic
        vals extra lanePad salt =
      repAtC stop io.toC hs st sch tPad rep dom g cm0.toC extras pads.toC ic.toC vals extra lanePad salt := by
  unfold repFwAt ZkServer.Finish.repPiop ZkServer.Finish.repOpening repAtC piopAt
  simp only [hm, ZkServer.Finish.zerocheckFw_eq, ZkServer.Finish.lincheckFw_eq (m := st.m),
    ZkServer.Finish.ringSwitchP_eq, ZkServer.Finish.ligeritoPZk_fw, ZkServer.Finish.basisVals_eq,
    ZkServer.Finish.PadsZk.toC_h, ZkServer.Finish.InnerCommit.toC_root, ZkServer.Finish.Commit.toC_cap,
    ZkServer.Finish.flat_eq, bind_assoc]
  refine bind_congr fun ⟨zp, zc⟩ => ?_
  try simp only [bind_assoc]
  refine bind_congr fun ⟨lp, lc⟩ => ?_
  try simp only [pure_bind, bind_assoc]
  refine bind_congr fun _ => ?_
  try simp only [bind_assoc]
  refine bind_congr fun ⟨ss, T, sws⟩ => ?_
  try simp only [pure_bind, bind_assoc]
  refine bind_congr fun ⟨lg, zl, rec⟩ => ?_
  try simp only [pure_bind, bind_assoc]
  refine bind_congr fun tr' => ?_
  refine bind_congr fun ⟨rp, _⟩ => ?_
  try simp only [bind_assoc]
  refine bind_congr fun lgc => ?_
  try simp only [pure_bind]
  try dsimp only
  split
  · rw [ZkServer.Finish.tmw_throw_bind hthrow, ZkServer.Finish.tmw_throw_bind hthrow]
  · rename_i hf
    rw [ZkServer.Finish.innerP_eq io hs _ pads ic _ _
      (ZkServer.Finish.batched_of_noFail _ hps hab htw (by simpa using hf))]

end Eq

/-! ## The host's values -/

/-- **The host passes the honest values**: by pad index, the plain prover's zerocheck and lincheck messages on the
trace `tr` at the rep's coins, the rep's first round being round `L`. The Lean server takes them from the host and
checks none of them before the rep's constraints; that the host's program computes them is tested, not proved. -/
structure HostHonest (coin : ℕ → ℕ → F128) (st : Setup) (lay : Zk.PadLayout) (tr : Trace) (L : ℕ)
    (vals : Array F128) : Prop where
  r1ab : ∀ i < 64, vals[lay.r1ab i]! = (Zc.r1ab tr (st.m - 6) ((zcCoins coin L).r st.m))[i]!
  r1c : ∀ i < 64, vals[lay.r1c i]! = (Zc.r1c tr (st.m - 6) ((zcCoins coin L).r st.m))[i]!
  ml : ∀ i < st.m - 6, (vals[lay.ml i 0]!, vals[lay.ml i 1]!) =
    Zc.msg tr (st.m - 6) ((zcCoins coin L).r st.m) (zcCoins coin L).z (zcCoins coin L).ρ i
  fa : vals[lay.fa]! = (Zc.tab (st.m - 6) (zcCoins coin L).z (zcCoins coin L).ρ tr.az (st.m - 6))[0]!
  fb : vals[lay.fb]! = (Zc.tab (st.m - 6) (zcCoins coin L).z (zcCoins coin L).ρ tr.bz (st.m - 6))[0]!
  fc : vals[lay.fc]! =
    dot (lagrange nodesL den6Inv (zcCoins coin L).z) (Zc.r1c tr (st.m - 6) ((zcCoins coin L).r st.m))
  lc : ∀ full, st.fold.fold (coin (L + 3 + (st.m - 6)) 0) (skipWeights (Zc.out st.m (zcCoins coin L) tr).z)
      ((Zc.out st.m (zcCoins coin L) tr).rho.extract 0 (st.fold.kLog - 6)) = .ok full →
    ∀ j < st.fold.kLog - 6, (vals[lay.lc j 0]!, vals[lay.lc j 1]!) =
      Lc.msg st.fold st.m tr (Zc.out st.m (zcCoins coin L) tr) full
        (lcCoins coin (L + 3 + (st.m - 6)) (st.fold.kLog - 6)) j
  zp : ∀ i < 64, vals[lay.zp i]! = (Lc.zrT st.fold st.m tr (Zc.out st.m (zcCoins coin L) tr)
      (lcCoins coin (L + 3 + (st.m - 6)) (st.fold.kLog - 6)) (st.fold.kLog - 6))[i]!

/-! ## The PIOP -/

/-- `GoAlike` runs with equal results are `Same`. -/
theorem same_of_alike {α : Type} {x y : Except String (α × Transcript) × Array Hash.Msg}
    (h : GoAlike (fun a b _ => a = b) x y) : Same x y := .of_eq h.eq

/-- `GoAlike` runs that go on, each its own way, to `Same` runs. -/
theorem same_of_alike_bind {α γ β : Type} {R : α → γ → Array Hash.Msg → Prop} {x : TMW PS α} {y : TMW PS γ}
    {f : α → TMW PS β} {g : γ → TMW PS β} {t : Transcript} {l : Array Hash.Msg}
    (hxy : GoAlike R ((x.run t).go l) ((y.run t).go l))
    (hfg : ∀ a b t' l', (x.run t).go l = (.ok (a, t'), l') → (y.run t).go l = (.ok (b, t'), l') → R a b l' →
      Same (((f a).run t').go l') (((g b).run t').go l')) :
    Same (((x >>= f).run t).go l) (((y >>= g).run t).go l) := by
  rcases hxy with ⟨e, L, hx, hy⟩ | ⟨a, b, t', L, hx, hy, hR⟩
  · rw [StateT.run_bind, StateT.run_bind, go_bind, go_bind, hx, hy]
    exact ⟨rfl, .inr ⟨e, e, rfl, rfl⟩⟩
  · rw [bind_go hx, bind_go hy]
    exact hfg a b t' L hx hy hR

/-- **The frame's rank stop and the session's rank check** stop alike where `stop` is the check's negation. -/
theorem rankStop_same {stop : Array Round → Bool} {m kLog : ℕ} {prior : Array (List F128)} {words : List ℕ}
    (t : Transcript) (l : Array Hash.Msg)
    (hs : stop t.rounds = !MaskRank.maskRankOk (prior ++ MaskRank.roundPoints m kLog t.rounds) words) :
    Same (((rankStop stop : TMW PS Unit).run t).go l) (((rankCheckP m kLog prior words : TMW PS Unit).run t).go l) := by
  have e1 : ((rankStop stop : TMW PS Unit).run t).go l = ((if stop t.rounds then
      throw s!"{ZkServer.Frame.STOP}degenerate coins: the mask slot's weights are rank-deficient" else pure () :
        TMW PS Unit).run t).go l := rfl
  have e2 : ((rankCheckP m kLog prior words : TMW PS Unit).run t).go l =
      ((if MaskRank.maskRankOk (prior ++ MaskRank.roundPoints m kLog t.rounds) words then
          pure () else throw "degenerate coins: the mask slot's weights are rank-deficient" : TMW PS Unit).run t).go l :=
    rfl
  rw [e1, e2, hs]
  cases MaskRank.maskRankOk (prior ++ MaskRank.roundPoints m kLog t.rounds) words
  · exact ⟨rfl, .inr ⟨_, _, rfl, rfl⟩⟩
  · exact .refl _

/-- **The deployed PIOP is the session's**, cut at `n`: at an honest host's values, the packed table of the trace, and a
`stop` that is the session's rank check at every list of rounds the PIOP leaves. -/
theorem piopAt_same_cut (stop : Array Round → Bool) (coin : ℕ → ℕ → F128) (n : ℕ) (st : Setup) (lay : Zk.PadLayout)
    (h : Array F128) (tr : Trace) (vals : Array F128) (cap root : ByteArray) (extras : Array Claim)
    (prior : Array (List F128)) (words : List ℕ) (hm : 14 ≤ st.m) (hk : st.kLog ≤ st.m) (hk6 : 6 ≤ st.kLog)
    (hkL : st.fold.kLog = st.kLog) (hx : ∀ c ∈ extras, c.x.size = st.m - 6)
    (hs : ∀ R, stop R = !MaskRank.maskRankOk (prior ++ MaskRank.roundPoints st.m st.kLog R) words)
    (t : Transcript) (l : Array Hash.Msg) (hv : HostHonest coin st lay tr l.size vals) :
    Same (((piopAt stop (asksCut coin n) st lay (packed tr st.m) (fun i => vals[i]! + h[i]!) cap root extras).run
        t).go l)
      (((piopPZk (asksCut coin n) st lay h tr cap root extras prior words).run t).go l) := by
  unfold piopAt piopPZk
  refine same_of_alike_bind (zerocheckCut_alike coin n hm st.digest cap root lay h tr _ t l
    (fun i hi => by simp only [hv.r1ab i hi]) (fun i hi => by simp only [hv.r1c i hi])
    (fun i hi => by simp only [← hv.ml i hi]) (fun i hi => by simp only [← hv.ml i hi])
    (by simp only [hv.fa]) (by simp only [hv.fb]) (by simp only [hv.fc])) ?_
  rintro ⟨zp, zc⟩ ⟨zp', zc'⟩ t₁ l₁ - - ⟨hp, ⟨hz, hρ, hr⟩, ⟨hz', hρ', hr'⟩, hl₁⟩
  obtain rfl : zp = zp' := hp
  try dsimp only
  refine same_of_alike_bind (lincheckCut_alike coin n st.fold st.m lay h tr _
    (Zc.out st.m (zcCoins coin l.size) tr) hz hρ hz' hρ' t₁ l₁
    (by
      rw [hl₁]
      intro full hf j hj
      have := hv.lc full hf j hj
      simp only [LcZ.msg, ← this, and_self])
    (by
      rw [hl₁]
      intro i hi
      simp only [hv.zp i hi])) ?_
  rintro ⟨lp, lc⟩ ⟨lp', lc'⟩ t₂ l₂ - - ⟨hp, ⟨-, hi⟩, ⟨-, hi'⟩, hl₂, hn₂⟩
  obtain rfl : lp = lp' := hp
  rw [hl₁] at hi hi'
  try dsimp only
  refine Same.bindT (rankStop_same t₂ l₂ (hs _)) fun _ t₃ l₃ _ e₃ => ?_
  have hs₃ : l₃.size = l₂.size := by rw [(rankCheckP_go e₃).2]
  have hxk : ∀ k : ℕ, (abcClaims st.m st.kLog zc lc ++ extras)[k]!.x =
      (abcClaims st.m st.kLog zc' lc' ++ extras)[k]!.x := by
    obtain ⟨hx₀, hx₁⟩ := abc_x (m := st.m) (kLog := st.kLog) (hρ.trans hρ'.symm) (hr.trans hr'.symm)
      (hi.trans hi'.symm)
    exact claims_x (A := abcClaims st.m st.kLog zc lc) (B := abcClaims st.m st.kLog zc' lc') rfl rfl hx₀ hx₁
  have hsz : ∀ c ∈ abcClaims st.m st.kLog zc lc ++ extras, c.x.size = st.m - 6 := by
    intro c hc
    rcases Array.mem_append.1 hc with hc | hc
    · have hρs : zc.rho.size = st.m - 6 := by rw [hρ]; exact pushes_size _ _
      have hrs : zc.rRest.size = st.m - 6 := by rw [hr]; simp [Zc.Challenges.r, pinned]; omega
      have his : lc.rIn.size = st.kLog - 6 := by rw [hi, hkL, Array.size_reverse, pushes_size]
      simp only [abcClaims, List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl
      · simp [his, hρs]; omega
      · exact hrs
    · exact hx c hc
  refine Same.bindT (same_of_alike (ringSwitchCut_alike coin n tr _ (by simp only [Array.size_append, abcClaims_size])
    hxk t₃ l₃ (by omega) fun k hk _ => ?_)) fun a t₄ l₄ _ _ => .refl _
  have hk' : k < (abcClaims st.m st.kLog zc lc ++ extras).size := by
    simpa only [Array.size_append, abcClaims_size] using hk
  rw [← switchVec_x (hxk k)]
  exact switchVec_packed (by omega) tr _
    (hsz _ (by rw [getElem!_pos _ k hk']; exact Array.getElem_mem hk'))

section RelAt

variable {M N : Type → Type} [Monad M] [Monad N] [MonadExceptOf String M] [MonadExceptOf String N] [MonadLiftT V M]
  [MonadLiftT V N] (S : Sim M N) {io : Asks M} {io' : Asks N}

theorem piopAt_rel (hio : ZkServer.Finish.AsksRel S io io') (stop : Array Round → Bool) (st : Setup)
    (lay : Zk.PadLayout) (g : Array F128) (mk : ℕ → F128) (cap root : ByteArray) (extras : Array Claim) :
    (S.st Transcript).R (piopAt stop io st lay g mk cap root extras) (piopAt stop io' st lay g mk cap root extras) := by
  unfold piopAt rankStop
  sim_walk [ZkServer.Finish.zerocheckCut_rel S hio, ZkServer.Finish.lincheckCut_rel S hio,
    ZkServer.Finish.ringSwitchCut_rel S hio]

end RelAt

/-- **The deployed PIOP is the session's**, answered by the pure session's sends (`piopAt_same_cut` at a cut past both
runs' last bodies). -/
theorem piopAt_same (stop : Array Round → Bool) (resp : ℕ → Hash.Msg) (st : Setup) (lay : Zk.PadLayout)
    (h : Array F128) (tr : Trace) (vals : Array F128) (cap root : ByteArray) (extras : Array Claim)
    (prior : Array (List F128)) (words : List ℕ) (hm : 14 ≤ st.m) (hk : st.kLog ≤ st.m) (hk6 : 6 ≤ st.kLog)
    (hkL : st.fold.kLog = st.kLog) (hx : ∀ c ∈ extras, c.x.size = st.m - 6)
    (hs : ∀ R, stop R = !MaskRank.maskRankOk (prior ++ MaskRank.roundPoints st.m st.kLog R) words)
    (t : Transcript) (l : Array Hash.Msg) (hv : HostHonest (fun k => coinOf (resp k)) st lay tr l.size vals) :
    Same (((piopAt stop (asksS resp) st lay (packed tr st.m) (fun i => vals[i]! + h[i]!) cap root extras).run t).go l)
      (((piopPZk (asksS resp) st lay h tr cap root extras prior words).run t).go l) := by
  have hr : ∀ k, coinOf (resp k) = (fun k => coinOf (resp k)) k := fun _ => rfl
  have h1 := fun n => (piopAt_rel (fitS n) (fitS_asks hr n) stop st lay (packed tr st.m)
    (fun i => vals[i]! + h[i]!) cap root extras t l).2
  have h2 := fun n => (piopPZk_rel (fitS n) (fitS_asks hr n) st lay h tr cap root extras prior words t l).2
  obtain ⟨n, hn, hn'⟩ : ∃ n,
      ((piopAt stop (asksS resp) st lay (packed tr st.m) (fun i => vals[i]! + h[i]!) cap root extras t).go l).2.size ≤ n ∧
        ((piopPZk (asksS resp) st lay h tr cap root extras prior words t).go l).2.size ≤ n :=
    ⟨max _ _, le_max_left _ _, le_max_right _ _⟩
  have := piopAt_same_cut stop (fun k => coinOf (resp k)) n st lay h tr vals cap root extras prior words
    hm hk hk6 hkL hx hs t l hv
  rw [StateT.run, StateT.run, h1 n hn, h2 n hn'] at this
  exact this

/-! ## The rep -/

/-- The pure session's sends, as the deployed rep takes them. -/
def asksFw (resp : ℕ → Hash.Msg) : ZkServer.Finish.Asks PS := ⟨(asksS resp).link, (asksS resp).round⟩

/-- The masked rep, its PIOP first. -/
theorem repPZk_piop {M : Type → Type} [Monad M] [LawfulMonad M] [MonadExceptOf String M] [MonadLiftT V M]
    (io : Asks M) (hs : Hashes M) (st : Setup) (sch : Flock.Schedule) (tPad rep : ℕ) (dom : ByteArray) (tr : Trace)
    (tb : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk) (ic : InnerCommit)
    (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64)
    (prior : Array (List F128)) (words : List ℕ) :
    repPZk io hs st sch tPad rep dom tr tb cm0 extras pads ic extra lanePad salt nonce prior words = (do
      let lay := Zk.PadLayout.new st.m st.kLog sch.k0
      let (zp, lp, ss, T, sws) ← piopPZk io st lay pads.h tr (flat cm0.cap) ic.root extras prior words
      let (lg, zl, rec) ← ligeritoPZk io hs st.merkle sch T cm0 tb (basisVals sws (st.m - 7)) lay pads.h rep tPad
        extra lanePad salt nonce
      let p : Proof := { cap := cm0.cap, params := pcsParams st.merkle sch, zerocheck := zp, lincheck := lp,
                         ringSwitches := ss, ligerito := lg }
      let tr' ← get
      let (rp, _) ← StateT.lift (monadLift ((Zk.replay st lay p ic.root).run (Transcript.init tr'.rounds dom)) :
        M (Zk.Replayed × Transcript))
      let ccAb := Zk.claimCheck rp.claims[0]! ss[0]!
      let ccC := Zk.claimCheck rp.claims[1]! ss[1]!
      let lgc ← StateT.lift (monadLift (Zk.ligeritoConstraints lay rec lg zl) : M (Array (String × Zk.Lin)))
      let inner ← innerP io hs lay pads ic zp.finalC
        (rp.cons ++ #[("ring switch ab", rp.abValue.addConst ccAb), ("ring switch c", rp.cValue.addConst ccC)] ++ lgc)
      return { proof := p, level0 := zl, inner }) := by
  unfold repPZk piopPZk
  simp only [bind_assoc, pure_bind]

/-- **No grinding nonce is read**: the masked opening is the same at every nonce. -/
theorem ligeritoPZk_nonce {M : Type → Type} [Monad M] [MonadExceptOf String M] [MonadLiftT V M]
    (io : Asks M) (hs : Hashes M) (ms : MerkleScheme) (sch : Flock.Schedule) (T : F128) (cm0 : Commit)
    (t b : Array F128) (lay : Zk.PadLayout) (h : Array F128) (rep tPad : ℕ) (extra lanePad : ℕ → ℕ → F128)
    (salt : ℕ → ℕ → ByteArray) (nonce nonce' : ℕ → ℕ → UInt64) :
    ligeritoPZk io hs ms sch T cm0 t b lay h rep tPad extra lanePad salt nonce =
      ligeritoPZk io hs ms sch T cm0 t b lay h rep tPad extra lanePad salt nonce' := rfl

/-- Constraints that hold on the pads don't fail there. -/
theorem failingOn_of_consHold {cons : Array (String × Zk.Lin)} {h : Array F128} (hC : ConsHold cons h) :
    ZkServer.Finish.failingOn cons h = #[] := by
  unfold ZkServer.Finish.failingOn
  rw [Array.map_eq_empty_iff, Array.filter_eq_empty_iff]
  intro q hq
  rw [ZkServer.Finish.linAt_eq, (hC q hq).2]
  decide

/-- **The deployed masked rep is the analysis's**, on one tape and at one list of coins (`resp`), from the rep's first
round. At a table and a trace that satisfies it (`TableM`), its `--zk` schedule, the rep's pads and level 0's hiding from
the tape, outer coins that are not `1`, an honest host's values, and a `stop` that is the session's rank check: the
deployed rep and `repPZk` send the same bodies, and return the same proof and transcript or both stop. -/
theorem repFwAt_same (resp : ℕ → Hash.Msg) {st : Flock.Stmt} {tr : Trace} (hT : ZkTables.TableM st tr)
    {v : Flock.Schedule × ℕ} (hv : Zk.schedule st.wideLeaf st.m = .ok v) (stop : Array Round → Bool) (rep : ℕ)
    (dom : ByteArray) (cm0 : ZkServer.Finish.Commit) (pts : Array (Array F128)) (hpts : ∀ a ∈ pts, a.size = st.mPts)
    (e : Array Claim) (he : st.extraClaims pts = .ok e) (tape : TapeZk) (i : ℕ) (pads : ZkServer.Finish.PadsZk)
    (hpads : pads.toC = padsOf tape i rep (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
    (ic : ZkServer.Finish.InnerCommit) (prior : Array (List F128)) (words : List ℕ) (vals : Array F128)
    (l : Array Hash.Msg) (hc1 : ∀ k < st.m - 13, coinOf (resp (l.size + 1)) k ≠ 1)
    (hs : ∀ R, stop R = !MaskRank.maskRankOk (prior ++ MaskRank.roundPoints st.m st.c.kLog R) words)
    (hh : HostHonest (fun k => coinOf (resp k)) (Setup.ofCircuit st)
      (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0) tr l.size vals) :
    Same
      (((repFwAt stop (asksFw resp) (Hashes.ofSha512 Sha512.hash)
        (fun lv g s => pure (ZkServer.Finish.commitFw lv g s)) (Setup.ofCircuit st) v.1 v.2 rep dom
        (packed tr (Setup.ofCircuit st).m) cm0 e pads ic vals (tape.extra i) (tape.lanePad i) (tape.salt i rep)).run
          (Transcript.init #[] dom)).go l)
      (((repPZk (asksS resp) (Hashes.ofSha512 Sha512.hash) (Setup.ofCircuit st) v.1 v.2 rep dom tr
        (packed tr (Setup.ofCircuit st).m) cm0.toC e
        (padsOf tape i rep (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0)) ic.toC
        (tape.extra i) (tape.lanePad i) (tape.salt i rep) (tape.nonce i rep) prior words).run
          (Transcript.init #[] dom)).go l) := by
  have h25 := hT.1
  have hmerk : (Setup.ofCircuit st).merkle = MerkleScheme.hm96Sha512 := hT.2.2.1
  obtain ⟨w, hwf, -, -, -, -, -, -⟩ := hT.model
  have hkm := hwf.hk
  have hk6 := hwf.hk6
  set lay := Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0 with hlay
  have hph : pads.h = (padsOf tape i rep lay).h := congrArg PadsZk.h hpads
  rw [repFwAt_eq stop (asksFw resp) _ _ hmerk v.1 v.2 rep dom _ cm0 e pads ic vals _ _ _
    (by rw [hph]; exact padsOf_size ..) (by rw [hph]; exact padsOf_hab ..) (by rw [hph]; exact padsOf_tw ..)
    (fun e f => rfl), hpads, repPZk_piop]
  unfold repAtC
  have hx : ∀ c ∈ e, c.x.size = (Setup.ofCircuit st).m - 6 := fun c hc =>
    claims_xsize' st hkm (by omega) tr (Zc.coinsAt resp l.size)
      (ZkTables.lcCoinsR resp (Setup.ofCircuit st) l.size) pts e he c (Array.mem_append.2 (.inr hc))
  refine Same.bindT (piopAt_same stop resp (Setup.ofCircuit st) lay (padsOf tape i rep lay).h tr vals _ _ e prior
    words (show 14 ≤ st.m by omega) hkm hk6 rfl hx hs _ l hh) ?_
  rintro ⟨zp, lp, ss, T, sws⟩ t₁ l₁ - e₁
  dsimp only
  rw [ligeritoPZk_nonce _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (fun _ _ => 0) (tape.nonce i rep)]
  refine Same.bindT (.of_eq (by rw [hmerk]; rfl)) ?_
  rintro ⟨lg, zl, rec⟩ t₂ l₂ - e₂
  dsimp only
  refine Same.bindT (.refl _) ?_
  rintro _ t₃ l₃ - e₃
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ : (_ ∧ _) ∧ _ := by
    simpa only [ZkTables.get_go, Prod.mk.injEq, Except.ok.injEq] using e₃
  refine Same.bindT (.refl _) ?_
  rintro ⟨rp, x⟩ t₄ l₄ - e₄
  dsimp only
  refine Same.bindT (.refl _) ?_
  rintro lgc t₅ l₅ - e₅
  have hrun : ((SimInner.innerPre (asksS resp) (Hashes.ofSha512 Sha512.hash) (Setup.ofCircuit st) v.1 v.2 rep dom tr
      (packed tr (Setup.ofCircuit st).m) cm0.toC e (padsOf tape i rep lay) ic.toC (tape.extra i) (tape.lanePad i)
      (tape.salt i rep) (tape.nonce i rep) prior words).run (Transcript.init #[] dom)).go l =
      (.ok ((zp.finalC,
        ({ cap := cm0.toC.cap, params := pcsParams (Setup.ofCircuit st).merkle v.1, zerocheck := zp,
           lincheck := lp, ringSwitches := ss, ligerito := eraseL lg } : Proof), zl,
        rp.cons ++ #[("ring switch ab", rp.abValue.addConst (Zk.claimCheck rp.claims[0]! ss[0]!)),
          ("ring switch c", rp.cValue.addConst (Zk.claimCheck rp.claims[1]! ss[1]!))] ++ lgc), t₅), l₅) := by
    unfold SimInner.innerPre
    rw [bind_go e₁]
    dsimp only
    rw [bind_go e₂, pure_bind]
    dsimp only
    rw [bind_go (ZkTables.get_go _ _)]
    rw [ZkServer.Finish.replay_eraseL', bind_go e₄]
    dsimp only
    rw [ZkServer.Finish.ligeritoConstraints_eraseL', bind_go e₅]
    rfl
  have hC := ZkTables.innerPre_holds resp Sha512.hash hT hv rep dom cm0.toC pts hpts e he tape i ic.toC prior words l
    hc1 hrun
  dsimp only at hC ⊢
  rw [failingOn_of_consHold hC]
  exact .refl _

end FlockArgument.Prover
