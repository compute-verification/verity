import Proofs.Flock.Claims.ZK.RepRet
import Proofs.Flock.Claims.Complete.ZkTables.Pass

/-!
# The cut session's phases throw at their checks

Statements about the deployed cut programs (`FlockComplete.piopCut`, `ligeritoCut`, `innerCut`) answered by
`asksCut`, with no counterpart in the deployed tree (whose `CutFree.*_ret` are the returning ones): where the coins a
phase samples fail its check, it throws right after the send whose reply it refused.

* `CutThrow.piopCut_rank_throw`: where the claim points of the zerocheck's and lincheck's coins are of less than full
  rank, the PIOP throws after its `3 + (m − 6) + 3 + (k_log − 6)` sends.
* `CutThrow.ligeritoCut_rho_throw`: at a dependent pair `ρ₀, ρ₁`, the replies to sends `|l| + 2 + k_0` and
  `|l| + 3 + k_0`, the Ligerito opening throws within `k_0 + 4` sends.
* `CutThrow.innerCut_beta_throw`: at `β = 0`, the reply to send `|l| + 2`, the inner proof throws after `3` sends.
* `CutThrow.repCut_throw`: the rep returns where all three pass, and otherwise throws at its first failing check's
  sends (`CutFree.repCut_ret` and the three above).
* `CutThrow.sessionCut_reach`, `sessionCut_stops` and `sessionCut_rank_stop`, `_rho_stop`, `_beta_stop`: the cut
  session's twins of the deployed `ZkTables.sessionPZk_reach`, `_stops` and `_rank_stop`, `_rho_stop`, `_beta_stop`,
  with the same bounds: a rep that returns passed its checks (`PassAt`), so the session throws within the failing
  rep's sends.
-/

set_option autoImplicit false

/-! ## The deployed programs' throws (no lane types) -/

namespace FlockComplete.CutThrow

open Flock Transcript Replay Replay.Lg

variable (coin : ℕ → ℕ → F128) (n : ℕ)

/-- **The cut's inner proof throws at `β = 0`**: answered by `asksCut` with room for its first `3` sends, where the
reply to its send `|l| + 2` is `0`, from any source and constraints, after `3` sends. -/
theorem innerCut_beta_throw (lay : Zk.PadLayout) (ic : InnerCommit) (finalC : F128) (src : RepSrc)
    (cons : Array (String × Zk.Lin)) (t : Transcript) (l : Array Hash.Msg) (hl : l.size + 3 ≤ n)
    (hb : (coin (l.size + 2) 0).isZero = true) :
    ∃ e L, ((innerCut (asksCut coin n) lay ic finalC src cons).run t).go l = (.error e, L) ∧
      L.size = l.size + 3 := by
  unfold innerCut
  try dsimp only
  rw [bind_go (liftTM_ok (_root_.Flock.RecAlgebra.label_eq _ _) _)]
  rw [bind_go (liftTM_ok (_root_.Flock.RecAlgebra.absorbF_eq _ _) _)]
  rw [bind_go (sampleP_cut_ok coin _ ?h1)]
  case h1 => omega
  try dsimp only
  rw [bind_go (liftTM_ok (_root_.Flock.RecAlgebra.absorbSlice_eq _ _) _)]
  rw [bind_go (Claims.ZKServer.sampleVecP_cut_ok coin ?h2 _ ?h3)]
  case h2 => simp [Zk.triple]
  case h3 => simp only [Array.size_push]; omega
  try dsimp only
  rw [bind_go (liftTM_ok (_root_.Flock.RecAlgebra.absorbBytes_eq _ _) _)]
  rw [bind_go (sampleP_cut_ok coin _ ?h4)]
  case h4 => simp only [Array.size_push]; omega
  try dsimp only
  simp only [Array.size_push, Nat.add_assoc, Nat.reduceAdd, hb, ↓reduceIte]
  exact ⟨_, _, rfl, by simp only [Array.size_push]⟩

/-- **The cut's PIOP throws at claim points of less than full rank**: answered by `asksCut` with room for its
zerocheck's and lincheck's sends, from a transcript with no rounds, with the circuit's fold defined at every point of
the lincheck's shape, where `prior` and the claim points of the coins from its first send `|l|` are of less than full
rank, from any source, after `3 + (m − 6) + 3 + (k_log − 6)` sends. -/
theorem piopCut_rank_throw {st : Setup} (hm : 14 ≤ st.m) (hk : 6 ≤ st.kLog) (hkk : st.fold.kLog = st.kLog)
    (hkm : st.fold.kLog ≤ st.m)
    (hf : ∀ (a : F128) (lw ρ : Array F128), lw.size = 64 → ρ.size = st.fold.kLog - 6 →
      ∃ v, st.fold.fold a lw ρ = .ok v)
    (lay : Zk.PadLayout) (src : RepSrc) (cap root : ByteArray) (extras : Array Claim) (prior : Array (List F128))
    (words : List ℕ) (t₀ : Transcript) (ht₀ : t₀.rounds = #[]) (l : Array Hash.Msg)
    (hN : l.size + 3 + (st.m - 6) + (3 + (st.fold.kLog - 6)) ≤ n)
    (hbad : MaskRank.maskRankOk (prior ++ MaskRank.claimPoints st.m st.kLog fun j e => coin (l.size + j) e) words =
      false) :
    ∃ e L, ((piopCut (asksCut coin n) st lay src cap root extras prior words).run t₀).go l = (.error e, L) ∧
      L.size = l.size + 3 + (st.m - 6) + (3 + (st.fold.kLog - 6)) := by
  obtain ⟨zc, t₁, l₁, h₁⟩ := Claims.ZKServer.zerocheckCut_proof coin n hm st.digest cap root lay src.masked t₀ l
    (by omega)
  obtain ⟨hz, hl₁⟩ := zerocheckCut_at coin n hm _ _ _ _ _ h₁
  have hρ : (zc.rho.extract 0 (st.fold.kLog - 6)).size = st.fold.kLog - 6 := by
    rw [Array.size_extract, hz.2.1, Replay.pushes_size]
    omega
  obtain ⟨lc, t₂, l₂, h₂⟩ := Claims.ZKServer.lincheckCut_proof coin n st.fold st.m lay src.masked zc t₁ l₁ (by omega)
    (hf _ _ _ (FlockSoundness.Refine.skipWeights_size _) hρ)
  obtain ⟨-, hl₂⟩ := lincheckCut_at coin n st.fold st.m lay src.masked zc h₂
  have hpts := RankAt.roundPoints_cut coin n hm hk st.digest cap root lay src.masked st.fold hkk ht₀ h₁ h₂
  have hr : ((rankCheckP st.m st.kLog prior words : TMW PS Unit).run t₂).go l₂ =
      (.error "degenerate coins: the mask slot's weights are rank-deficient", l₂) := by
    have e : ((rankCheckP st.m st.kLog prior words : TMW PS Unit).run t₂).go l₂ =
        ((if MaskRank.maskRankOk (prior ++ MaskRank.roundPoints st.m st.kLog t₂.rounds) words then pure () else
          throw "degenerate coins: the mask slot's weights are rank-deficient" : TMW PS Unit).run t₂).go l₂ := rfl
    rw [e, hpts, hbad]
    rfl
  unfold piopCut
  rw [bind_go h₁]
  try dsimp only
  rw [bind_go h₂]
  try dsimp only
  rw [CutEq.bind_go_err hr]
  exact ⟨_, _, rfl, by omega⟩

/-- **A sampled `F256` coin that the rest returns from** was before round `n`, and is the coins at `l.size`. -/
theorem lsampleKP_cut_bind {β : Type} {f : F256 → LP PS β} {st : LigState} {t : Transcript} {l l'' : Array Hash.Msg}
    {r : (β × LigState) × Transcript}
    (h : (((liftT (sampleKP (asksCut coin n)) >>= f).run st).run t).go l = (.ok r, l'')) :
    l.size < n ∧ ∃ t₁ l₁, l₁.size = l.size + 1 ∧
      (((f ⟨coin l.size 0, coin l.size 1⟩).run st).run t₁).go l₁ = (.ok r, l'') := by
  obtain ⟨a, st₁, t₁, l₁, h₁, h₂⟩ := lp_bind_ok h
  rcases e : ((sampleKP (asksCut coin n)).run t).go l with ⟨r₀, l₀⟩
  rcases r₀ with err | ⟨a₀, t₀⟩
  · have : (((liftT (sampleKP (asksCut coin n)) : LP PS F256).run st).run t).go l = (.error err, l₀) := by
      show (((sampleKP (asksCut coin n)) >>= fun a => Pure.pure (a, st)).run t).go l = _
      exact CutEq.bind_go_err e
    rw [this] at h₁
    cases (Prod.mk.inj h₁).1
  · obtain ⟨hn, rfl, hsz⟩ := LigLock.sampleKP_cut_inv coin e
    rw [liftT_go e st] at h₁
    simp only [Prod.mk.injEq, Except.ok.injEq] at h₁
    obtain ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩ := h₁
    exact ⟨hn, t₀, l₀, hsz, h₂⟩

/-- **An `F256` coin sampled before round `n`** is the coins at `l.size`, after one send. -/
theorem lsampleKP_cut_ok {β : Type} (f : F256 → LP PS β) (st : LigState) (t : Transcript) {l : Array Hash.Msg}
    (hl : l.size < n) :
    ∃ t₁ l₁, l₁.size = l.size + 1 ∧ ∀ R L, (((liftT (sampleKP (asksCut coin n)) >>= f).run st).run t).go l = (R, L) →
      (((f ⟨coin l.size 0, coin l.size 1⟩).run st).run t₁).go l₁ = (R, L) := by
  rcases e : ((sampleKP (asksCut coin n)).run t).go l with ⟨r₀, l₀⟩
  rcases r₀ with err | ⟨a, t₁⟩
  · unfold sampleKP at e
    rw [bind_go (CutEq.squeezeP_cut_ok coin n 2 two_ne_zero t hl)] at e
    cases e
  obtain ⟨-, rfl, hsz⟩ := LigLock.sampleKP_cut_inv coin e
  refine ⟨t₁, l₀, hsz, fun R L h => ?_⟩
  rw [lbind_go (liftT_go e st)] at h
  exact h

/-- **The cut's Ligerito opening throws at a dependent pair**: answered by `asksCut` with room for its first `k_0 + 4`
sends, where the replies to its sends `|l| + 2 + k_0` and `|l| + 3 + k_0` are dependent, from any source and basis,
within `k_0 + 4` sends. -/
theorem ligeritoCut_rho_throw (hs : Hashes PS) (ms : MerkleScheme) (sch : Schedule) (T : F128) (cm0 : Commit)
    (b : Array F128) (lay : Zk.PadLayout) (src : RepSrc) (hn : sch.n ≠ 0) (hk0 : 1 ≤ sch.k0) (t : Transcript)
    (l : Array Hash.Msg) (hN : l.size + sch.k0 + 4 ≤ n)
    (hbad : Zk.rhoIndependent ((⟨coin (l.size + 2 + sch.k0) 0, coin (l.size + 2 + sch.k0) 1⟩ : F256),
      (⟨coin (l.size + 3 + sch.k0) 0, coin (l.size + 3 + sch.k0) 1⟩ : F256)) = false) :
    ∃ e L, ((ligeritoCut (asksCut coin n) hs ms sch T cm0 b lay src).run t).go l = (.error e, L) ∧
      L.size ≤ l.size + sch.k0 + 4 := by
  rcases hrun : ((ligeritoCut (asksCut coin n) hs ms sch T cm0 b lay src).run t).go l with ⟨R, L⟩
  unfold ligeritoCut at hrun
  rw [bind_go (liftTM_ok (_root_.Flock.RecAlgebra.label_eq _ _) l),
    bind_go (liftTM_ok (_root_.Flock.RecAlgebra.absorbF_eq _ _) l),
    bind_go (liftTM_ok (_root_.Flock.RecAlgebra.absorbBytes_eq _ _) l),
    bind_go (liftTM_ok (_root_.Flock.RecAlgebra.label_eq _ _) l)] at hrun
  dsimp only at hrun
  rcases tm_bind_cases hrun with ⟨e', h1, rfl⟩ | ⟨a, t₁, l₁, h1, -⟩
  all_goals
    rw [lbind_go (liftT_go (Claims.ZKServer.sampleVecP_cut_ok coin hn _ (l := l) (by omega)) _), lbind_go (x := modify _) rfl, lbind_go (x := liftT (liftTM (absorbF _))) rfl,
      lbind_go (x := powP _ 2) rfl,
      lbind_go (liftT_go (sampleP_cut_ok coin _ (by simp only [Array.size_push]; omega)) _),
      lbind_go (x := modify _) rfl, lbind_go (x := sendMsg _) rfl] at h1
    rcases lp_bind_cases h1 with ⟨e₀, hloop, hR⟩ | ⟨s', st', t', l', hloop, -⟩ <;>
    rcases lforIn_stop _ (fun j (_ : Array F256 × (F256 × F256) × Zk.Level0Msgs) (l' : Array Hash.Msg) =>
        l'.size = l.size + 2 + j + (if j = sch.k0 then 2 else 0) ∧
        (j = sch.k0 → Zk.rhoIndependent ((⟨coin (l.size + 2 + sch.k0) 0, coin (l.size + 2 + sch.k0) 1⟩ : F256),
          (⟨coin (l.size + 3 + sch.k0) 0, coin (l.size + 3 + sch.k0) 1⟩ : F256)) = true)) sch.k0
        (by
          rintro j hj s st t l₀ r st' t' l₂ ⟨hl₀, -⟩ hb
          rw [ite_eq_right (by omega), Nat.add_zero] at hl₀
          obtain ⟨-, t₃, l₃, hl₃, hb⟩ := lsampleKP_cut_bind coin n hb
          obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_modify _) hb
          by_cases hj1 : j + 1 = sch.k0
          · rw [ite_eq_left (by simp [hj1])] at hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind lsilent_get hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_liftTM _) hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_liftTM _) hb
            obtain ⟨-, t₄, l₄, hl₄, hb⟩ := lsampleKP_cut_bind coin n hb
            obtain ⟨-, t₅, l₅, hl₅, hb⟩ := lsampleKP_cut_bind coin n hb
            split at hb
            · obtain ⟨_, _, _, _, h0, _⟩ := lp_bind_ok hb
              cases h0
            rename_i hind
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_liftTM _) hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_liftTM _) hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_liftTM _) hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_modify _) hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind lsilent_get hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_sendMsg _) hb
            obtain ⟨rfl, rfl⟩ := lpure_go_ok hb
            refine ⟨_, rfl, by rw [ite_eq_left hj1]; omega, fun _ => ?_⟩
            rw [show l₃.size = l.size + 2 + sch.k0 by omega, show l₄.size = l.size + 3 + sch.k0 by omega] at hind
            simpa using hind
          · rw [ite_eq_right (by simp [hj1])] at hb
            obtain ⟨_, _, _, hb⟩ := lsilent_bind (lsilent_sendMsg _) hb
            obtain ⟨rfl, rfl⟩ := lpure_go_ok hb
            exact ⟨_, rfl, by rw [ite_eq_right hj1]; omega, fun h => absurd h hj1⟩)
        ⟨by rw [ite_eq_right (by omega)]; simp, fun h => absurd h (by omega)⟩ hloop with
      ⟨_, _, _, hR', -, hI⟩ | ⟨j, hj, s₁, st₁, t₁, l₁, e₁, ⟨hl₁, -⟩, hb, hR'⟩
  all_goals first
    | (rw [hI rfl] at hbad; cases hbad)
    | (cases hR'; done)
    | (cases hR; done)
    | skip
  refine ⟨_, _, rfl, ?_⟩
  rw [ite_eq_right (by omega), Nat.add_zero] at hl₁
  obtain ⟨t₆, l₆, hl₆, hb'⟩ := lsampleKP_cut_ok coin n _ st₁ t₁ (l := l₁) (by omega)
  have hb := hb' _ _ hb
  rw [lbind_go (x := modify _) rfl] at hb
  by_cases hj1 : j + 1 = sch.k0
  · rw [ite_eq_left (by simp [hj1])] at hb
    rw [lbind_go (x := MonadState.get) rfl, lbind_go (x := liftT (liftTM (absorbK _))) rfl,
      lbind_go (x := liftT (liftTM (absorbK _))) rfl] at hb
    obtain ⟨t₇, l₇, hl₇, hb'⟩ := lsampleKP_cut_ok coin n _ _ _ (l := l₆) (by omega)
    have hb := hb' _ _ hb
    obtain ⟨t₈, l₈, hl₈, hb'⟩ := lsampleKP_cut_ok coin n _ _ _ (l := l₇) (by omega)
    have hb := hb' _ _ hb
    split at hb
    · rcases lp_bind_cases hb with ⟨e₂, h₃, -⟩ | ⟨_, _, _, _, h₃, -⟩
      · rw [lthrow_go] at h₃
        obtain ⟨-, rfl⟩ := Prod.mk.inj h₃
        omega
      · rw [lthrow_go] at h₃
        cases (Prod.mk.inj h₃).1
    · rename_i hind
      exfalso
      apply hind
      rw [show l₆.size = l.size + 2 + sch.k0 by omega, show l₇.size = l.size + 3 + sch.k0 by omega, hbad]
      rfl
  · rw [ite_eq_right (by simp [hj1])] at hb
    rw [lbind_go (x := sendMsg _) rfl] at hb
    cases (Prod.mk.inj hb).1

set_option maxHeartbeats 4000000 in
/-- **The cut's rep stops at its first failing check**: answered by `asksCut` with room for its `repSends` sends, at a
`--zk` schedule of `m ∈ [25, 35]` and a fold defined at every point of the lincheck's shape, from any source, the rep
returns at `repSends` sends where its rank check passes, its pair's coins are independent and its `β` is nonzero;
otherwise it throws, after the rank check's `3 + (m − 6) + 3 + (k_log − 6)` sends, within the pair's `k₀ + 4` sends of
its Ligerito opening, or after the `3` sends of its inner proof that reach `β`. -/
theorem repCut_throw {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k)
    {st : Setup} (h25 : 25 ≤ st.m) (h35 : st.m ≤ 35) (hk : 6 ≤ st.kLog) (hkm : st.fold.kLog ≤ st.m)
    (hkk : st.kLog = st.fold.kLog)
    (hfold : ∀ (a b : F128) (lw ρ ts : Array F128), lw.size = 64 → ρ.size = st.fold.kLog - 6 →
      ts.size = st.fold.kLog - 6 → ∃ w, st.fold.folded a b lw ρ ts = .ok w ∧ w.size = 64)
    (hf : ∀ (a : F128) (lw ρ : Array F128), lw.size = 64 → ρ.size = st.fold.kLog - 6 →
      ∃ v, st.fold.fold a lw ρ = .ok v)
    {sch : Schedule} {tPad : ℕ} (hz : Zk.schedule st.wideLeaf st.m = .ok (sch, tPad)) (rep : ℕ) (dom : ByteArray)
    (cm0 : Commit) (extras : Array Claim) (ic : InnerCommit) (src : RepSrc) (prior : Array (List F128))
    (words : List ℕ) (l : Array Hash.Msg) (hN : l.size + CutEq.repSends st sch extras ≤ n)
    {R : Except String (Zk.ZkProof × Transcript)} {L : Array Hash.Msg}
    (hrun : ((repCut (asksCut coin n) (Hashes.ofSha512 Sha512.hash) st sch rep dom cm0 extras ic src prior
      words).run (Transcript.init #[] dom)).go l = (R, L)) :
    (MaskRank.maskRankOk (prior ++ MaskRank.claimPoints st.m st.kLog fun j e => coin (l.size + j) e) words = true ∧
      Zk.rhoIndependent
        ((⟨coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 0, coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 1⟩ :
            F256),
          (⟨coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 0, coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 1⟩ :
            F256)) = true ∧
      (coin (CutEq.innerAt l.size st sch extras + 2) 0).isZero = false ∧
      (∃ p, R = .ok p) ∧ L.size = l.size + CutEq.repSends st sch extras) ∨
    (∃ e, R = .error e) ∧
      (MaskRank.maskRankOk (prior ++ MaskRank.claimPoints st.m st.kLog fun j e => coin (l.size + j) e) words =
          false ∧ L.size = l.size + 3 + (st.m - 6) + (3 + (st.fold.kLog - 6)) ∨
        MaskRank.maskRankOk (prior ++ MaskRank.claimPoints st.m st.kLog fun j e => coin (l.size + j) e) words =
            true ∧
          Zk.rhoIndependent
            ((⟨coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 0, coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 1⟩ :
                F256),
              (⟨coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 0,
                coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 1⟩ : F256)) = false ∧
          L.size ≤ CutEq.ligAt l.size st extras + sch.k0 + 4 ∨
        MaskRank.maskRankOk (prior ++ MaskRank.claimPoints st.m st.kLog fun j e => coin (l.size + j) e) words =
            true ∧
          Zk.rhoIndependent
            ((⟨coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 0, coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 1⟩ :
                F256),
              (⟨coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 0,
                coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 1⟩ : F256)) = true ∧
          (coin (CutEq.innerAt l.size st sch extras + 2) 0).isZero = true ∧
          L.size = CutEq.innerAt l.size st sch extras + 3) := by
  have hm : 14 ≤ st.m := by omega
  have hN' := hN
  simp only [CutEq.repSends, CutEq.innerAt, CutEq.ligAt] at hN'
  obtain ⟨hk0, hR⟩ : 1 ≤ sch.k0 ∧ 2 ≤ sch.levels.size := zkSchedule_shape hz
  have hn := L0.zkSchedule_n hz
  have hrk : ∀ zp zc t₁ l₁ lp lc t₂ l₂,
      ((zerocheckCut (asksCut coin n) st.m st.digest (flat cm0.cap) ic.root (Zk.PadLayout.new st.m st.kLog sch.k0)
          src.masked).run (Transcript.init #[] dom)).go l = (.ok ((zp, zc), t₁), l₁) →
        ((lincheckCut (asksCut coin n) st.fold st.m (Zk.PadLayout.new st.m st.kLog sch.k0) src.masked zc).run t₁).go
          l₁ = (.ok ((lp, lc), t₂), l₂) →
        MaskRank.maskRankOk (prior ++ MaskRank.roundPoints st.m st.kLog t₂.rounds) words =
          MaskRank.maskRankOk (prior ++ MaskRank.claimPoints st.m st.kLog fun j e => coin (l.size + j) e) words :=
    fun _ _ _ _ _ _ _ _ h₁ h₂ => by
      rw [RankAt.roundPoints_cut coin n hm hk st.digest _ _ _ src.masked st.fold hkk.symm rfl h₁ h₂]
  cases hb₁ : MaskRank.maskRankOk (prior ++ MaskRank.claimPoints st.m st.kLog fun j e => coin (l.size + j) e) words
  · obtain ⟨e, L', h, hL'⟩ := piopCut_rank_throw coin n hm hk hkk.symm hkm hf
      (Zk.PadLayout.new st.m st.kLog sch.k0) src (flat cm0.cap) ic.root extras prior words (Transcript.init #[] dom)
      rfl l (by omega) hb₁
    unfold repCut at hrun
    try dsimp only at hrun
    rw [CutEq.bind_go_err h] at hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hrun
    exact .inr ⟨⟨e, rfl⟩, .inl ⟨rfl, hL'⟩⟩
  obtain ⟨⟨zp, lp, ss, T, sws⟩, t₃, l₃, hP, hsz₃⟩ := CutFree.piopCut_ret coin n hm hkm hf
    (Zk.PadLayout.new st.m st.kLog sch.k0) src (flat cm0.cap) ic.root extras prior words (Transcript.init #[] dom) l
    (by omega) (fun _ _ _ _ _ _ _ _ h₁ h₂ => (hrk _ _ _ _ _ _ _ _ h₁ h₂).trans hb₁)
  have hl₃ : l₃.size = CutEq.ligAt l.size st extras := by rw [hsz₃]
  cases hb₂ : Zk.rhoIndependent
      ((⟨coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 0, coin (CutEq.ligAt l.size st extras + 2 + sch.k0) 1⟩ :
          F256),
        (⟨coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 0, coin (CutEq.ligAt l.size st extras + 3 + sch.k0) 1⟩ :
          F256))
  · obtain ⟨e, L', h, hL'⟩ := ligeritoCut_rho_throw coin n (Hashes.ofSha512 Sha512.hash) st.merkle sch T cm0
      (basisVals sws (st.m - 7)) (Zk.PadLayout.new st.m st.kLog sch.k0) src hn hk0 t₃ l₃ (by rw [hl₃]; omega)
      (by rw [hl₃]; exact hb₂)
    unfold repCut at hrun
    try dsimp only at hrun
    rw [bind_go hP] at hrun
    try dsimp only at hrun
    rw [CutEq.bind_go_err h] at hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hrun
    exact .inr ⟨⟨e, rfl⟩, .inr (.inl ⟨rfl, rfl, by rw [hl₃] at hL'; exact hL'⟩)⟩
  cases hb₃ : (coin (CutEq.innerAt l.size st sch extras + 2) 0).isZero
  · obtain ⟨p, tr, l', h, hl'⟩ := CutFree.repCut_ret coin n hr h25 h35 hkm hkk hfold hf hz rep dom cm0 extras ic src
      prior words l hN (fun _ _ _ _ _ _ _ _ h₁ h₂ => (hrk _ _ _ _ _ _ _ _ h₁ h₂).trans hb₁) hb₂ hb₃
    rw [h] at hrun
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hrun
    exact .inl ⟨rfl, rfl, rfl, ⟨_, rfl⟩, hl'⟩
  obtain ⟨zc, t₁, l₁, lc, t₂, l₂, h₁, h₂, -, h₃⟩ := piopCut_split_rank hP
  obtain ⟨lg, zl, rec, t₄, l₄, h₄, hsz₄, hood, hch, hmsg⟩ := CutFree.ligeritoCut_ret coin n hr h25 h35 hz st.merkle T
    cm0 (basisVals sws (st.m - 7)) (Zk.PadLayout.new st.m st.kLog sch.k0) src t₃ l₃ (by omega) (by rw [hl₃]; exact hb₂)
  have hR' : Replay.Prefix t₂.rounds t₄.rounds :=
    (RankAt.prefix_of_grows coin 0 (RankAt.ringSwitchCut_grows coin n 0 _ _) h₃).trans
      (RankAt.prefix_of_grows coin 0 (RankAt.ligeritoCut_grows coin n 0 _ _ _ _ _ _ _ _) h₄)
  obtain ⟨⟨rp, tt⟩, hq⟩ := CutFree.replay_cut_ok coin n hr hm hkk (lay := Zk.PadLayout.new st.m st.kLog sch.k0)
    (Nat.le_refl _) (by show st.fold.kLog - 6 ≤ st.kLog - 6; rw [hkk]) src.masked
    { cap := cm0.cap, params := pcsParams st.merkle sch, zerocheck := zp, lincheck := lp, ringSwitches := ss,
      ligerito := lg } ic.root dom h₁ h₂ hR'
    (by
      refine hfold _ _ _ _ _ (FlockSoundness.Refine.skipWeights_size _) ?_ (Replay.pushes_size _ _)
      rw [Array.size_extract, Replay.pushes_size]
      omega)
  obtain ⟨lgc, hlgc⟩ := ligeritoConstraints_ok (lay := Zk.PadLayout.new st.m st.kLog sch.k0) (msgs := zl) hood hch hmsg
  obtain ⟨e, L', h₅, hL'⟩ := innerCut_beta_throw coin n (Zk.PadLayout.new st.m st.kLog sch.k0) ic zp.finalC src
    (rp.cons ++ #[("ring switch ab", rp.abValue.addConst (Zk.claimCheck rp.claims[0]! ss[0]!)),
      ("ring switch c", rp.cValue.addConst (Zk.claimCheck rp.claims[1]! ss[1]!))] ++ lgc) t₄ l₄
    (by rw [hsz₄, hl₃]; omega) (by rw [hsz₄, hl₃]; exact hb₃)
  unfold repCut at hrun
  try dsimp only at hrun
  rw [bind_go hP] at hrun
  try dsimp only at hrun
  rw [bind_go h₄] at hrun
  try dsimp only at hrun
  rw [bind_go (_root_.Flock.ZkServer.Finish.get_run_go _ _)] at hrun
  try dsimp only at hrun
  rw [bind_go (_root_.Flock.ZkServer.Finish.liftV_run_go hq _ _)] at hrun
  try dsimp only at hrun
  rw [bind_go (_root_.Flock.ZkServer.Finish.liftV_run_go hlgc _ _)] at hrun
  try dsimp only at hrun
  rw [CutEq.bind_go_err h₅] at hrun
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj hrun
  exact .inr ⟨⟨e, rfl⟩, .inr (.inr ⟨rfl, rfl, rfl, by rw [hL', hsz₄, hl₃]⟩)⟩

/-! ## The cut session stops at a rep's first failing check -/

open FlockDeploy ZkTables JsonRT

/-- **Rep `q`'s cut run from its first send**: at its table's `--zk` schedule `v` and `points · |regions|` extra
claims, from send `repStartZk q`, after rep `q − 1`'s claim points at rep `1` (`ptsAt`), over its table's `words`, from
any level-0 commitment, pads commitment and source, ending at `(R, L)`. -/
def RepCutAt (resp : ℕ → Hash.Msg) (spec : SessionSpec) (sts : Array Stmt) (words : Array (List ℕ)) (q : ℕ)
    (R : Except String (Zk.ZkProof × Transcript)) (L : Array Hash.Msg) : Prop :=
  ∃ (v : Schedule × ℕ) (extras : Array Claim) (dom : ByteArray) (cm0 : Commit) (ic : InnerCommit) (src : RepSrc)
    (l : Array Hash.Msg),
    Zk.schedule sts[q / 2]!.wideLeaf sts[q / 2]!.m = .ok v ∧ extras.size = spec.points * sts[q / 2]!.regions.size ∧
      l.size = repStartZk spec sts q ∧
      ((repCut (asksCut coin n) (Hashes.ofSha512 Sha512.hash) (Setup.ofCircuit sts[q / 2]!) v.1 (q % 2) dom cm0 extras
        ic src (if q % 2 = 1 then ptsAt resp spec sts (q / 2) (q - 1) else #[]) words[q / 2]!).run
        (Transcript.init #[] dom)).go l = (R, L)

/-- **Table `q / 2`'s claim points at the replies from rep `q`'s first send** are the claim points of the coins
there. -/
theorem ptsAt_coin {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) {q : ℕ} {l : Array Hash.Msg} (hl : l.size = repStartZk spec sts q) :
    ptsAt resp spec sts (q / 2) q = MaskRank.claimPoints (Setup.ofCircuit sts[q / 2]!).m
      (Setup.ofCircuit sts[q / 2]!).kLog fun j e => coin (l.size + j) e := by
  unfold ptsAt
  simp only [hr, hl]
  rfl

set_option maxHeartbeats 4000000 in
/-- **A cut rep run from its first send stops at its first failing check**, at tables of well-formed statements whose
slots fold, with room for every rep's sends: it returns at rep `q + 1`'s first send where its checks pass
(`PassAt`'s), and otherwise throws within the sends `sessionPZk_rank_stop`, `_rho_stop` and `_beta_stop` bound the
honest session's by (`repCut_throw`). -/
theorem repCutAt_throw {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) (words : Array (List ℕ))
    (hsts : ∀ j (hj : j < sts.size), FlockSoundness.Refine.StmtWF sts[j] ∧ ∀ r ∈ sts[j].c.ranges.toList,
      SlotOk sts[j].c r)
    (hroom : repStartZk spec sts (2 * sts.size) ≤ n) {q : ℕ} (hq : q < 2 * sts.size)
    {R : Except String (Zk.ZkProof × Transcript)} {L : Array Hash.Msg}
    (h : RepCutAt coin n resp spec sts words q R L) :
    ∃ v : Schedule × ℕ, Zk.schedule sts[q / 2]!.wideLeaf sts[q / 2]!.m = .ok v ∧
      ((MaskRank.maskRankOk ((if q % 2 = 1 then ptsAt resp spec sts (q / 2) (q - 1) else #[]) ++
          ptsAt resp spec sts (q / 2) q) words[q / 2]! = true ∧
        Zk.rhoIndependent (coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2))),
          coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2) + 1))) = true ∧
        (coinOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! +
          (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 2)) 0).isZero = false ∧
        (∃ p, R = .ok p) ∧ L.size = repStartZk spec sts (q + 1)) ∨
      (∃ e, R = .error e) ∧
        (MaskRank.maskRankOk ((if q % 2 = 1 then ptsAt resp spec sts (q / 2) (q - 1) else #[]) ++
            ptsAt resp spec sts (q / 2) q) words[q / 2]! = false ∧
          L.size ≤ repStartZk spec sts q + (sts[q / 2]!.m + sts[q / 2]!.c.kLog - 6) ∨
        MaskRank.maskRankOk ((if q % 2 = 1 then ptsAt resp spec sts (q / 2) (q - 1) else #[]) ++
            ptsAt resp spec sts (q / 2) q) words[q / 2]! = true ∧
          Zk.rhoIndependent (coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2))),
            coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2) + 1))) = false ∧
          L.size ≤ repStartZk spec sts q + (piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 4)) ∨
        MaskRank.maskRankOk ((if q % 2 = 1 then ptsAt resp spec sts (q / 2) (q - 1) else #[]) ++
            ptsAt resp spec sts (q / 2) q) words[q / 2]! = true ∧
          Zk.rhoIndependent (coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2))),
            coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2) + 1))) = true ∧
          (coinOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! +
            (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 2)) 0).isZero = true ∧
          L.size ≤ repStartZk spec sts q +
            (piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 3))) := by
  obtain ⟨⟨sch, tPad⟩, extras, dom, cm0, ic, src, l, hz, hx, hl, hrun⟩ := h
  refine ⟨(sch, tPad), hz, ?_⟩
  dsimp only
  have hi : q / 2 < sts.size := by omega
  obtain ⟨hwf, hslot⟩ := hsts (q / 2) hi
  rw [← getElem!_pos sts (q / 2) hi] at hwf hslot
  have hk6 := hwf.hk6
  have hkm := hwf.hk
  obtain ⟨h25, h35, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ hz
  have e6 : (Setup.ofCircuit sts[q / 2]!).fold.kLog = sts[q / 2]!.c.kLog := rfl
  have e7 : (Setup.ofCircuit sts[q / 2]!).m = sts[q / 2]!.m := rfl
  have e8 : (Setup.ofCircuit sts[q / 2]!).kLog = sts[q / 2]!.c.kLog := rfl
  have hnext : repStartZk spec sts (q + 1) = l.size + CutEq.repSends (Setup.ofCircuit sts[q / 2]!) sch extras := by
    rw [repStart_succ, ← repRoundsT_eq hz hx, ← hl]
    simp only [repRoundsT, CutEq.repSends, CutEq.innerAt, CutEq.ligAt, e6, e7]
    omega
  have hN : l.size + CutEq.repSends (Setup.ofCircuit sts[q / 2]!) sch extras ≤ n := by
    rw [← hnext]
    exact le_trans (repStart_mono spec sts (by omega)) hroom
  have hpt := ptsAt_coin coin hr spec sts (q := q) hl
  have hlig : CutEq.ligAt l.size (Setup.ofCircuit sts[q / 2]!) extras =
      repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! := by
    simp only [CutEq.ligAt, piopRoundsZk, e6, e7, hx, hl]
    omega
  have i1 : repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (sch.k0 + 2) =
      CutEq.ligAt l.size (Setup.ofCircuit sts[q / 2]!) extras + 2 + sch.k0 := by omega
  have i2 : repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (sch.k0 + 2) + 1 =
      CutEq.ligAt l.size (Setup.ofCircuit sts[q / 2]!) extras + 3 + sch.k0 := by omega
  have i3 : repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (sch.k0 + 7 + 11 * (sch.levels.size - 1)) + 2 =
      CutEq.innerAt l.size (Setup.ofCircuit sts[q / 2]!) sch extras + 2 := by
    simp only [CutEq.innerAt]
    omega
  rw [i2, i1, i3, hpt]
  simp only [coinKOf, hr]
  rcases repCut_throw coin n hr (st := Setup.ofCircuit sts[q / 2]!) h25 h35 hk6 hkm rfl
    (fun a b lw ρ ts (hlw : lw.size = 64) (hρ : ρ.size = sts[q / 2]!.c.kLog - 6)
        (hts : ts.size = sts[q / 2]!.c.kLog - 6) => by
      obtain ⟨v, hv⟩ := JsonRT.fold_ok _ hk6 hslot a hlw hρ
      exact ⟨_, FlockLevel3.folded_ok _ a b lw ρ ts v hv,
        _root_.Flock.RecAlgebra.folded_size (st := sts[q / 2]!) (FlockLevel3.folded_ok _ a b lw ρ ts v hv)
          (by omega)⟩)
    (fun a lw ρ hlw hρ => JsonRT.fold_ok _ hk6 hslot a hlw hρ) hz (q % 2) dom cm0 extras ic src _ _ l hN hrun with
    ⟨h1, h2, h3, h4, h5⟩ | ⟨h0, ⟨h1, h2⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3, h4⟩⟩
  · exact .inl ⟨h1, h2, h3, h4, by rw [h5, hnext]⟩
  · refine .inr ⟨h0, .inl ⟨h1, ?_⟩⟩
    rw [h2, hl, e6, e7]
    omega
  · refine .inr ⟨h0, .inr (.inl ⟨h1, h2, ?_⟩)⟩
    rw [hlig] at h3
    omega
  · refine .inr ⟨h0, .inr (.inr ⟨h1, h2, h3, ?_⟩)⟩
    rw [h4]
    simp only [CutEq.innerAt]
    omega

/-- **A cut rep's throwing run sends at most its `repRounds`**, so it ends by the next rep's first send. -/
theorem repCutAt_sends {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) (words : Array (List ℕ))
    (hsts : ∀ j (hj : j < sts.size), FlockSoundness.Refine.StmtWF sts[j] ∧ ∀ r ∈ sts[j].c.ranges.toList,
      SlotOk sts[j].c r)
    (hroom : repStartZk spec sts (2 * sts.size) ≤ n) {q : ℕ} (hq : q < 2 * sts.size) {e : String}
    {L : Array Hash.Msg} (h : RepCutAt coin n resp spec sts words q (.error e) L) :
    L.size ≤ repStartZk spec sts (q + 1) := by
  obtain ⟨v, extras, -, -, -, -, -, hz, hx, -, -⟩ := id h
  obtain ⟨v', hz', hR⟩ := repCutAt_throw coin n hr spec sts words hsts hroom hq h
  rw [hz] at hz'
  cases hz'
  have hi : q / 2 < sts.size := by omega
  obtain ⟨hwf, -⟩ := hsts (q / 2) hi
  rw [← getElem!_pos sts (q / 2) hi] at hwf
  have hk6 := hwf.hk6
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ hz
  have hs : repStartZk spec sts (q + 1) = repStartZk spec sts q + (piopRoundsZk spec sts[q / 2]! +
      (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 4) := by
    rw [repStart_succ, ← repRoundsT_eq hz hx]
    simp only [repRoundsT, piopRoundsZk, hx]
    omega
  rw [hs]
  rcases hR with ⟨-, -, -, ⟨p, hp⟩, -⟩ | ⟨-, ⟨-, h⟩ | ⟨-, -, h⟩ | ⟨-, -, -, h⟩⟩
  · cases hp
  all_goals simp only [piopRoundsZk] at h ⊢; omega

set_option maxHeartbeats 4000000 in
/-- **Where the cut session ends**, answered by `asksCut` with room for every rep's sends, at tables of well-formed
statements whose slots fold, one spec table per statement: every rep passed its refusals at its slots (`PassAt`), or
the session stopped after reps `< k` passed theirs, either within rep `k`'s first `repStartZk k` sends or in rep `k`'s
run (`RepCutAt`). The cut twin of `sessionPZk_reach`: a rep that returns passed its checks (`repCutAt_throw`). -/
theorem sessionCut_reach {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) (words : Array (List ℕ)) (src : ℕ → TabSrc) (hspec : spec.tables.size = sts.size)
    (hsts : ∀ j (hj : j < sts.size), FlockSoundness.Refine.StmtWF sts[j] ∧ ∀ r ∈ sts[j].c.ranges.toList,
      SlotOk sts[j].c r)
    (hroom : repStartZk spec sts (2 * sts.size) ≤ n)
    {R : Except String (String × Array ByteArray)} {L : Array Hash.Msg}
    (hrun : (sessionCut (asksCut coin n) (Hashes.ofSha512 Sha512.hash) spec (tabsOf sts) words src).go #[] =
      (R, L)) :
    (∀ q < 2 * sts.size, PassAt resp spec sts words q) ∨
      (∃ e, R = .error e) ∧ ∃ k, (∀ q < k, PassAt resp spec sts words q) ∧
        (L.size ≤ repStartZk spec sts k ∨ k < 2 * sts.size ∧ ∃ e, RepCutAt coin n resp spec sts words k (.error e) L) := by
  have hn1 : 1 ≤ n := le_trans (by simp [repStartZk]) hroom
  have hpS : ∀ N r, Still (padsTreeCut (Hashes.ofSha512 Sha512.hash : Hashes PS) N r) := fun N r l =>
    congrArg Prod.snd (CutEq.padsTreeCut_quiet Sha512.hash N r l)
  unfold sessionCut at hrun
  rcases go_bind_cases hrun with ⟨e, hA, rfl⟩ | ⟨schs, l1, hA, hrun⟩
  · have := Still.go (Still.mapM_array (fun a l => by rw [monadLift_go]) _) hA
    subst this
    exact .inr ⟨⟨e, rfl⟩, 0, fun q hq => absurd hq (Nat.not_lt_zero _), .inl (by simp)⟩
  obtain ⟨hssz, hsf⟩ := Ret.go (Ret.mapM_array _ (fun st' v => Zk.schedule st'.wideLeaf st'.m = .ok v) _ fun a _ =>
    Ret.monadLift (Zk.schedule a.wideLeaf a.m)) hA
  have hl1 := Still.go (Still.mapM_array (fun a l => by rw [monadLift_go]) _) hA
  subst hl1
  have htabs : (tabsOf sts).size = sts.size := tabsOf_size sts
  have htab : ∀ i (hi : i < sts.size), (tabsOf sts)[i]! = Setup.ofCircuit sts[i]! := fun i hi => by
    rw [getElem!_pos (tabsOf sts) i (by omega), getElem!_pos sts i hi]
    simp [tabsOf]
  have hv : ∀ i (hi : i < sts.size), Zk.schedule sts[i]!.wideLeaf sts[i]!.m = .ok schs[i]! := fun i hi => by
    have := hsf i (by omega) (by omega)
    rw [← getElem!_pos (tabsOf sts) i (by omega), htab i hi, ← getElem!_pos schs i (by omega)] at this
    exact this
  dsimp only at hrun
  rcases go_bind_cases hrun with ⟨e, hB, rfl⟩ | ⟨cms, l2, hB, hrun⟩
  · have := Still.go (Still.mapM_array (fun i l =>
      congrArg Prod.snd (CutEq.commit0Cut_quiet Sha512.hash _ _ _ l)) _) hB
    subst this
    exact .inr ⟨⟨e, rfl⟩, 0, fun q hq => absurd hq (Nat.not_lt_zero _), .inl (by simp)⟩
  have hl2 := Still.go (Still.mapM_array (fun i l =>
    congrArg Prod.snd (CutEq.commit0Cut_quiet Sha512.hash _ _ _ l)) _) hB
  subst hl2
  rcases go_bind_cases hrun with ⟨e, hL, -⟩ | ⟨c₁, l₃, hL, hrun⟩
  · rw [CutEq.link_go coin _ _ hn1] at hL
    cases (Prod.mk.inj hL).1
  rw [CutEq.link_go coin _ _ hn1] at hL
  simp only [Prod.mk.injEq, Except.ok.injEq] at hL
  obtain ⟨rfl, rfl⟩ := hL
  have hF := forIn_array_bind_reach _ _ _ (fun k (b : Array (Array Round) × Array ByteArray) (l : Array Hash.Msg) =>
      l.size = repStartZk spec sts k ∧
        (k % 2 = 1 → MaskRank.roundPoints sts[k / 2]!.m sts[k / 2]!.c.kLog b.1.back! =
          ptsAt resp spec sts (k / 2) (k - 1)) ∧ ∀ q < k, PassAt resp spec sts words q)
    ?step (by exact ⟨by simp [repStartZk], fun h => absurd h (by decide), fun q hq => absurd hq (Nat.not_lt_zero _)⟩)
    hrun
  case step =>
    rintro k a ⟨ss, ps⟩ l res l' ha ⟨hl, hback, hpass⟩ e
    obtain ⟨hk, rfl⟩ := Array.getElem?_eq_some_iff.1 ha
    have hk' : k < 2 * sts.size := by rw [repStreams_size, hspec] at hk; exact hk
    have hi : k / 2 < sts.size := by omega
    rw [repStreams_getElem _ hk] at e
    obtain ⟨extras, l₁, e1, e⟩ := go_bind_ok e
    rw [monadLift_go] at e1
    simp only [Prod.mk.injEq] at e1
    obtain ⟨hex, rfl⟩ := e1
    obtain ⟨ic, l₀, e0, e3⟩ := go_bind_ok e
    rw [Still.go (hpS _ _) e0] at e3
    obtain ⟨⟨pf, tr'⟩, l₂, e2, e⟩ := go_bind_ok e3
    simp only [go_pure, Prod.mk.injEq, Except.ok.injEq] at e
    obtain ⟨rfl, rfl⟩ := e
    rw [htab _ hi] at e2 hex
    have hx : extras.size = spec.points * sts[k / 2]!.regions.size := by
      rw [JsonRT.extraClaims_size hex]
      simp [Nat.mul_comm]
    have hpr : priorOf (Setup.ofCircuit sts[k / 2]!) ss (k % 2) =
        if k % 2 = 1 then ptsAt resp spec sts (k / 2) (k - 1) else #[] := by
      unfold priorOf
      by_cases h1 : k % 2 = 1
      · simp only [h1, ↓reduceIte]
        exact hback h1
      · simp only [h1, ↓reduceIte]
    rw [hpr] at e2
    obtain ⟨hwf, -⟩ := hsts (k / 2) hi
    rw [← getElem!_pos sts (k / 2) hi] at hwf
    obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ (hv _ hi)
    have hpts := RankAt.repCut_roundPoints coin n (Setup.ofCircuit sts[k / 2]!) (by show 14 ≤ sts[k / 2]!.m; omega)
      hwf.hk6 rfl _ _ _ _ _ _ _ _ _ e2
    obtain ⟨v, hz, hR⟩ := repCutAt_throw coin n hr spec sts words hsts hroom hk'
      ⟨schs[k / 2]!, extras, _, _, ic, _, l, hv _ hi, hx, hl, e2⟩
    rw [hv _ hi] at hz
    cases hz
    rcases hR with ⟨hrk, hρ, hβ, -, hsz⟩ | ⟨⟨_, he⟩, -⟩
    swap
    · cases he
    refine ⟨_, rfl, hsz, ?_, fun q hq => ?_⟩
    · intro hk1
      dsimp only
      rw [show (k + 1) / 2 = k / 2 by omega, Array.back!_push, show k + 1 - 1 = k by omega, ptsAt_coin coin hr spec sts hl]
      exact hpts
    · rcases Nat.lt_succ_iff_lt_or_eq.1 hq with hq | rfl
      · exact hpass q hq
      refine ⟨fun v hv' => ?_, hrk⟩
      rw [hv _ hi] at hv'
      cases hv'
      exact ⟨hρ, hβ⟩
  rcases hF with ⟨⟨ss, ps⟩, l', hI, -⟩ | ⟨k, a, ⟨ss, ps⟩, l, e', ha, ⟨hl, hback, hpass⟩, e, rfl⟩
  · exact .inl fun q hq => hI.2.2 q (by rw [repStreams_size, hspec]; exact hq)
  refine .inr ⟨⟨e', rfl⟩, k, hpass, ?_⟩
  obtain ⟨hk, rfl⟩ := Array.getElem?_eq_some_iff.1 ha
  have hk' : k < 2 * sts.size := by rw [repStreams_size, hspec] at hk; exact hk
  have hi : k / 2 < sts.size := by omega
  rw [repStreams_getElem _ hk] at e
  rcases go_bind_cases e with ⟨_, e1, -⟩ | ⟨extras, l₁, e1, e⟩
  · rw [monadLift_go] at e1
    rw [← (Prod.mk.inj e1).2, hl]
    exact .inl le_rfl
  rw [monadLift_go] at e1
  simp only [Prod.mk.injEq] at e1
  obtain ⟨hex, rfl⟩ := e1
  rcases go_bind_cases e with ⟨_, e0, -⟩ | ⟨ic, l₀, e0, e3⟩
  · rw [Still.go (hpS _ _) e0, hl]
    exact .inl le_rfl
  rw [Still.go (hpS _ _) e0] at e3
  rcases go_bind_cases e3 with ⟨e'', e2, -⟩ | ⟨⟨pf, tr'⟩, l₂, e2, e⟩
  · rw [htab _ hi] at e2 hex
    have hx : extras.size = spec.points * sts[k / 2]!.regions.size := by
      rw [JsonRT.extraClaims_size hex]
      simp [Nat.mul_comm]
    have hpr : priorOf (Setup.ofCircuit sts[k / 2]!) ss (k % 2) =
        if k % 2 = 1 then ptsAt resp spec sts (k / 2) (k - 1) else #[] := by
      unfold priorOf
      by_cases h1 : k % 2 = 1
      · simp only [h1, ↓reduceIte]
        exact hback h1
      · simp only [h1, ↓reduceIte]
    rw [hpr] at e2
    exact .inr ⟨hk', e'', _, _, _, _, _, _, _, hv _ hi, hx, hl, e2⟩
  · simp only [go_pure, Prod.mk.injEq, reduceCtorEq, false_and] at e

/-- **The cut session stops at a rep that refuses**: where rep `q` does not pass its refusals (`¬ PassAt q`) and its
run, wherever it throws, throws within `n'` sends of its first, the session throws within those sends. The cut twin of
`sessionPZk_stops`. -/
theorem sessionCut_stops {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) (words : Array (List ℕ)) (src : ℕ → TabSrc) (hspec : spec.tables.size = sts.size)
    (hsts : ∀ j (hj : j < sts.size), FlockSoundness.Refine.StmtWF sts[j] ∧ ∀ r ∈ sts[j].c.ranges.toList,
      SlotOk sts[j].c r)
    (hroom : repStartZk spec sts (2 * sts.size) ≤ n) {q n' : ℕ} (hq : q < 2 * sts.size)
    (hp : ¬ PassAt resp spec sts words q)
    (hstop : ∀ e L, RepCutAt coin n resp spec sts words q (.error e) L → L.size ≤ repStartZk spec sts q + n')
    {R : Except String (String × Array ByteArray)} {L : Array Hash.Msg}
    (hrun : (sessionCut (asksCut coin n) (Hashes.ofSha512 Sha512.hash) spec (tabsOf sts) words src).go #[] =
      (R, L)) :
    (∃ e, R = .error e) ∧ L.size ≤ repStartZk spec sts q + n' := by
  rcases sessionCut_reach coin n hr spec sts words src hspec hsts hroom hrun with hall | ⟨hR, k, hpk, hL⟩
  · exact absurd (hall q hq) hp
  refine ⟨hR, ?_⟩
  have hkq : k ≤ q := Nat.le_of_not_lt fun hlt => hp (hpk q hlt)
  rcases hL with hL | ⟨hk, e, hran⟩
  · have := repStart_mono spec sts hkq
    omega
  rcases Nat.lt_or_eq_of_le hkq with hlt | rfl
  · have h1 := repCutAt_sends coin n hr spec sts words hsts hroom hk hran
    have h2 := repStart_mono spec sts (show k + 1 ≤ q by omega)
    omega
  · exact hstop e L hran

/-- **At claim points of less than full rank the cut session throws within rep `q`'s `m + k_log − 6` sends** (the
cut twin of `sessionPZk_rank_stop`). -/
theorem sessionCut_rank_stop {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) (words : Array (List ℕ)) (src : ℕ → TabSrc) (hspec : spec.tables.size = sts.size)
    (hsts : ∀ j (hj : j < sts.size), FlockSoundness.Refine.StmtWF sts[j] ∧ ∀ r ∈ sts[j].c.ranges.toList,
      SlotOk sts[j].c r)
    (hroom : repStartZk spec sts (2 * sts.size) ≤ n) {q : ℕ} (hq : q < 2 * sts.size)
    (hbad : MaskRank.maskRankOk ((if q % 2 = 1 then ptsAt resp spec sts (q / 2) (q - 1) else #[]) ++
      ptsAt resp spec sts (q / 2) q) words[q / 2]! = false)
    {R : Except String (String × Array ByteArray)} {L : Array Hash.Msg}
    (hrun : (sessionCut (asksCut coin n) (Hashes.ofSha512 Sha512.hash) spec (tabsOf sts) words src).go #[] =
      (R, L)) :
    (∃ e, R = .error e) ∧ L.size ≤ repStartZk spec sts q + (sts[q / 2]!.m + sts[q / 2]!.c.kLog - 6) := by
  refine sessionCut_stops coin n hr spec sts words src hspec hsts hroom hq (fun hp => ?_) (fun e L hran => ?_) hrun
  · have := hp.2
    rw [hbad] at this
    cases this
  obtain ⟨v, -, hR⟩ := repCutAt_throw coin n hr spec sts words hsts hroom hq hran
  rcases hR with ⟨-, -, -, ⟨p, hp⟩, -⟩ | ⟨-, ⟨-, h⟩ | ⟨h, -⟩ | ⟨h, -⟩⟩
  · cases hp
  · exact h
  all_goals rw [hbad] at h; cases h

/-- **At a dependent pair the cut session throws within rep `q`'s `piopRoundsZk + k_0 + 4` sends** (the cut twin of
`sessionPZk_rho_stop`). -/
theorem sessionCut_rho_stop {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) (words : Array (List ℕ)) (src : ℕ → TabSrc) (hspec : spec.tables.size = sts.size)
    (hsts : ∀ j (hj : j < sts.size), FlockSoundness.Refine.StmtWF sts[j] ∧ ∀ r ∈ sts[j].c.ranges.toList,
      SlotOk sts[j].c r)
    (hroom : repStartZk spec sts (2 * sts.size) ≤ n) {q : ℕ} (hq : q < 2 * sts.size) {v : Schedule × ℕ}
    (hz : Zk.schedule sts[q / 2]!.wideLeaf sts[q / 2]!.m = .ok v)
    (hbad : Zk.rhoIndependent (coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2))),
      coinKOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 2) + 1))) = false)
    {R : Except String (String × Array ByteArray)} {L : Array Hash.Msg}
    (hrun : (sessionCut (asksCut coin n) (Hashes.ofSha512 Sha512.hash) spec (tabsOf sts) words src).go #[] =
      (R, L)) :
    (∃ e, R = .error e) ∧ L.size ≤ repStartZk spec sts q + (piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 4)) := by
  refine sessionCut_stops coin n hr spec sts words src hspec hsts hroom hq (fun hp => ?_) (fun e L hran => ?_) hrun
  · have := (hp.1 v hz).1
    rw [hbad] at this
    cases this
  obtain ⟨v', hz', hR⟩ := repCutAt_throw coin n hr spec sts words hsts hroom hq hran
  rw [hz] at hz'
  cases hz'
  obtain ⟨-, -, -, hk0, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ v.1 v.2 hz
  rcases hR with ⟨-, -, -, ⟨p, hp⟩, -⟩ | ⟨-, ⟨-, h⟩ | ⟨-, -, h⟩ | ⟨-, h, -⟩⟩
  · cases hp
  · simp only [piopRoundsZk] at h ⊢
    omega
  · exact h
  · rw [hbad] at h
    cases h

/-- **At `β = 0` the cut session throws within rep `q`'s `piopRoundsZk + (k_0 + 7 + 11 R) + 3` sends** (the cut twin
of `sessionPZk_beta_stop`). -/
theorem sessionCut_beta_stop {resp : ℕ → Hash.Msg} (hr : ∀ k, coinOf (resp k) = coin k) (spec : SessionSpec)
    (sts : Array Stmt) (words : Array (List ℕ)) (src : ℕ → TabSrc) (hspec : spec.tables.size = sts.size)
    (hsts : ∀ j (hj : j < sts.size), FlockSoundness.Refine.StmtWF sts[j] ∧ ∀ r ∈ sts[j].c.ranges.toList,
      SlotOk sts[j].c r)
    (hroom : repStartZk spec sts (2 * sts.size) ≤ n) {q : ℕ} (hq : q < 2 * sts.size) {v : Schedule × ℕ}
    (hz : Zk.schedule sts[q / 2]!.wideLeaf sts[q / 2]!.m = .ok v)
    (hbad : (coinOf (resp (repStartZk spec sts q + piopRoundsZk spec sts[q / 2]! +
      (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 2)) 0).isZero = true)
    {R : Except String (String × Array ByteArray)} {L : Array Hash.Msg}
    (hrun : (sessionCut (asksCut coin n) (Hashes.ofSha512 Sha512.hash) spec (tabsOf sts) words src).go #[] =
      (R, L)) :
    (∃ e, R = .error e) ∧ L.size ≤ repStartZk spec sts q +
      (piopRoundsZk spec sts[q / 2]! + (v.1.k0 + 7 + 11 * (v.1.levels.size - 1)) + 3) := by
  refine sessionCut_stops coin n hr spec sts words src hspec hsts hroom hq (fun hp => ?_) (fun e L hran => ?_) hrun
  · have := (hp.1 v hz).2
    rw [hbad] at this
    cases this
  obtain ⟨v', hz', hR⟩ := repCutAt_throw coin n hr spec sts words hsts hroom hq hran
  rw [hz] at hz'
  cases hz'
  rcases hR with ⟨-, -, -, ⟨p, hp⟩, -⟩ | ⟨-, ⟨-, h⟩ | ⟨-, -, h⟩ | ⟨-, -, -, h⟩⟩
  · cases hp
  · simp only [piopRoundsZk] at h ⊢
    omega
  · omega
  · exact h

end FlockComplete.CutThrow
