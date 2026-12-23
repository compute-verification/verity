import Proofs.Flock.Claims.ZK.RepRet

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

end FlockComplete.CutThrow
