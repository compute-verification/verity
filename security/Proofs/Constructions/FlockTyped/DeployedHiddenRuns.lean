module

public import Proofs.Constructions.FlockTyped.DeployedHidden
public import Proofs.Constructions.FlockTyped.DeployedOpeningConverseLoop

/-! The steps of the deployed masked opening that run on given coins: its final check with its record
(`finalProgZ_of`), level 0's queries on rows of `2^lanes + 4` (`queryLevel0_runs`) and its lane rounds with the pair
(`lanesZ_runs`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open _root_.Flock.RecAlgebra (RunsT RunsL)
open FlockSoundness.Refine

open FlockSoundness.Discharge.ZkExec (finalProgZ) in
/-- **The deployed masked final check passes** where `finalProg`'s conditions hold, returning the lane phase's
record. -/
theorem finalProgZ_of {p : LigeritoProof} {basisAt : Array F256 → ℕ → Array F256} {n : ℕ} {T : F128}
    {initCh : Array F256} {rho : F256 × F256} {levels : Array (Array F256)} {ext : ℕ} {st : LState} {tr : Transcript}
    (h1 : (origE initCh levels).size + ext = n) (h2 : (basisAt (origE initCh levels) ext).size = 2 ^ ext)
    (hood : ∀ o ∈ st.oods.toList, o.z.size = (oodFixed levels (origE initCh levels) o).1.size + ext)
    (hcons : ∀ cs ∈ st.conss.toList, (consFixed levels cs.start).size + ext = cs.cols)
    (hlhs : lhsE p.finalProof.yr ext (resE basisAt n initCh levels ext st) = st.s)
    (hleft : st.ood = p.oodValues.size ∧ st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧
      st.cbn = p.claimNonces.size) :
    finalProgZ p basisAt n T initCh rho levels ext st tr =
      .ok (({ target := T, ood := #[((st.oods[0]!).beta, p.oodValues[0]!)], challenges := initCh, rho }, st), tr) := by
  unfold finalProgZ
  rw [_root_.Flock.RecAlgebra.lget_bind_eq]
  dsimp only
  change ((if ((origE initCh levels).size + ext != n) = true then _ else _ : _root_.Flock.LM _) st tr) = _
  rw [ite_eq_right (by simp [h1])]
  change ((if ((basisAt (origE initCh levels) ext).size != 2 ^ ext) = true then _ else _ : _root_.Flock.LM _) st tr) = _
  rw [ite_eq_right (by simp [h2]), ← Array.forIn_toList]
  rw [_root_.Flock.RecAlgebra.lbind_forIn (fun res o => oodStep ext (oodFixed levels (origE initCh levels) o) o res)
    (fun o => o.z.size = (oodFixed levels (origE initCh levels) o).1.size + ext) ?hb1 hood]
  case hb1 =>
    intro o s st tr hz
    change ((if (o.z.size != (oodFixed levels (origE initCh levels) o).1.size + ext) = true then _ else _ :
      _root_.Flock.LM (ForInStep (Array F256))) st tr) = _
    rw [ite_eq_right (by simp [hz])]
    rfl
  rw [← Array.forIn_toList]
  rw [_root_.Flock.RecAlgebra.lbind_forIn (consStep (_root_.Flock.svTable (n + 1)) ext levels)
    (fun cs => (consFixed levels cs.start).size + ext = cs.cols) ?hb2 hcons]
  case hb2 =>
    intro cs s st tr hz
    change ((if ((consFixed levels cs.start).size + ext != cs.cols) = true then _ else _ :
      _root_.Flock.LM (ForInStep (Array F256))) st tr) = _
    rw [ite_eq_right (by simp [hz]), lforIn_range_eq, List.forIn_pure_yield_eq_foldl]
    rfl
  change ((if (lhsE p.finalProof.yr ext (resE basisAt n initCh levels ext st) != st.s) = true then _ else _ :
    _root_.Flock.LM _) st tr) = _
  obtain ⟨e1, e2, e3, e4⟩ := hleft
  rw [ite_eq_right (by simp [hlhs]), ite_eq_right (by simp [e1, e2, e3, e4])]
  rfl

variable {C : Array (Array F128)}

/-- **Level 0's deployed queries run** on rows of `2^lanes + 4`: the positions, the consistency coins and the sum
of each row's first `2^lanes` entries (`consE0`). -/
theorem queryLevel0_runs {ms : MerkleScheme} {p : LigeritoProof} {lv : _root_.Flock.Level} {cap : Array ByteArray}
    {fold : Array F256} {vs : LState} {k : ℕ}
    (hq : lv.q ≠ 0) (hcq : (C[k]!).size = lv.q) (hca : (C[k + 1]!).size = Nat.log2 (lv.q - 1) + 1)
    (hqn : vs.qn < p.queryNonces.size) (hcn : vs.cn < p.consistencyNonces.size)
    (hmc : _root_.Flock.merkleCheck ms cap lv.cap lv.d (_root_.Flock.positions lv C[k]!) p.initialProof.rows
      p.initialProof.siblings p.initialProof.salts (2 ^ lv.lanes + _root_.Flock.Zk.EXTRA_LANES) = .ok ()) :
    RunsL C (_root_.Flock.Zk.queryLevel0 ms p lv cap fold) vs k (k + 1 + 1)
      (_root_.Flock.positions lv C[k]!, C[k + 1]!,
        FlockSoundness.Discharge.ZkExec.consE0 p.initialProof.rows lv.q (2 ^ lv.lanes) C[k + 1]! fold)
      { vs with qn := vs.qn + 1, cn := vs.cn + 1 } := by
  unfold _root_.Flock.Zk.queryLevel0
  refine _root_.Flock.RecAlgebra.RunsL.get_bind ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.nonceFrom_runs hqn) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.nonceFrom_runs hcn) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind _root_.Flock.RecAlgebra.RunsL.set' ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (_root_.Flock.RecAlgebra.RunsT.pow _)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (RunsT.sampleVec hq hcq)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (_root_.Flock.RecAlgebra.RunsT.pow _)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (RunsT.sampleVec (by omega) hca)) ?_
  simp only [hmc, List.forIn_pure_yield_eq_foldl, Std.Legacy.Range.forIn_eq_forIn_range', pure_bind, range_size,
    ← List.range_eq_range']
  exact _root_.Flock.RecAlgebra.RunsL.pure _

theorem RunsT_absorbSlice {k : ℕ} (vs : Array F128) : RunsT C (Transcript.absorbSlice vs) k k () :=
  ⟨le_rfl, fun P => ⟨vs.foldl F128.pushBytes (P ++ Transcript.header 3 2 vs.size), fun _ => ByteArray.empty,
    fun _ _ => rfl⟩⟩

open FlockSoundness.Discharge.ZkExec (kOf) in
/-- A lane round below the last runs: its K coin pushed, its message read. -/
theorem laneBodyZ_mid_runs (p : LigeritoProof) (sch : _root_.Flock.Schedule) (zl : _root_.Flock.Zk.Level0) (a : ℕ)
    (s : Array F256 × F256 × F256) (st : LState) (k : ℕ) (m : F256 × F256) (hj : ¬ a + 1 = sch.k0)
    (hc : (C[k]!).size = 2) (hm : p.messages[st.msg]? = some m) :
    RunsL C (laneBodyZ p sch zl a s) st k (k + 1) (.yield (s.1.push (kOf C[k]!), s.2))
      { st with s := st.q.eval (kOf C[k]!), q := Poly.ofMsg m (st.q.eval (kOf C[k]!)), msg := st.msg + 1 } := by
  unfold laneBodyZ
  dsimp only
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (RunsT.sampleK hc)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.RunsL.modify' _) ?_
  rw [ite_eq_right (by simpa using hj)]
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.nextMsg_runs hm) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.RunsL.modify' _) ?_
  exact _root_.Flock.RecAlgebra.RunsL.pure _

open FlockSoundness.Discharge.ZkExec (kOf) in
/-- The last lane round runs: its K coin pushed, the pair's sums absorbed, the pair's two coins, independent, the
claim set to the blinded word's, and its message read. -/
theorem laneBodyZ_last_runs (p : LigeritoProof) (sch : _root_.Flock.Schedule) (zl : _root_.Flock.Zk.Level0) (a : ℕ)
    (s : Array F256 × F256 × F256) (st : LState) (k : ℕ) (m : F256 × F256) (hj : a + 1 = sch.k0)
    (hc0 : (C[k]!).size = 2) (hc1 : (C[k + 1]!).size = 2) (hc2 : (C[k + 1 + 1]!).size = 2)
    (hind : _root_.Flock.Zk.rhoIndependent (kOf C[k + 1]!, kOf C[k + 1 + 1]!) = true)
    (hm : p.messages[st.msg]? = some m) :
    RunsL C (laneBodyZ p sch zl a s) st k (k + 1 + 1 + 1)
      (.yield (s.1.push (kOf C[k]!), (kOf C[k + 1]!, kOf C[k + 1 + 1]!)))
      { st with s := zl.msgs.tPrime, q := Poly.ofMsg m zl.msgs.tPrime, msg := st.msg + 1 } := by
  unfold laneBodyZ
  dsimp only
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (RunsT.sampleK hc0)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.RunsL.modify' _) ?_
  rw [ite_eq_left (by simpa using hj)]
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (_root_.Flock.RecAlgebra.RunsT.absorbK _)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (_root_.Flock.RecAlgebra.RunsT.absorbK _)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (RunsT.sampleK hc1)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (RunsT.sampleK hc2)) ?_
  rw [ite_eq_right (by simpa [kOf] using hind)]
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (_root_.Flock.RecAlgebra.RunsT.label _)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (_root_.Flock.RecAlgebra.RunsT.absorbK _)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (RunsL.lift (RunsT_absorbSlice _)) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.RunsL.modify' _) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.nextMsg_runs hm) ?_
  refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.RunsL.modify' _) ?_
  exact _root_.Flock.RecAlgebra.RunsL.pure _

open FlockSoundness.Discharge.ZkExec (kOf) in
/-- **The deployed lane rounds run** on coins of K, from round k: n rounds, the last with the pair's two coins after
it, independent; the claim ends as the blinded word's, its polynomial on the last lane message. -/
theorem lanesZ_runs (p : LigeritoProof) (sch : _root_.Flock.Schedule) (zl : _root_.Flock.Zk.Level0) :
    ∀ (n a : ℕ) (s : Array F256 × F256 × F256) (st : LState) (k : ℕ), a + n = sch.k0 → 0 < n →
      (∀ i < n + 2, (C[k + i]!).size = 2) → st.msg + n ≤ p.messages.size →
      _root_.Flock.Zk.rhoIndependent (kOf C[k + n]!, kOf C[k + n + 1]!) = true →
      RunsL C (forIn (List.range' a n) s (laneBodyZ p sch zl)) st k (k + n + 2)
        (s.1 ++ ((widesFrom (roundsOf C) k n).map wide).toArray, (kOf C[k + n]!, kOf C[k + n + 1]!))
        { st with msg := st.msg + n, s := zl.msgs.tPrime, q := Poly.ofMsg (p.messages[st.msg + n - 1]!) zl.msgs.tPrime }
  | 0, _, _, _, _, _, h0, _, _, _ => absurd h0 (lt_irrefl 0)
  | 1, a, s, st, k, hK, _, hc, hm, hind => by
    have hlt : st.msg < p.messages.size := by omega
    rw [List.range'_succ, List.forIn_cons]
    refine _root_.Flock.RecAlgebra.RunsL.bind (laneBodyZ_last_runs p sch zl a s st k _ (by omega) (hc 0 (by omega))
      (hc 1 (by omega)) (hc 2 (by omega)) hind (Array.getElem?_eq_getElem hlt)) ?_
    simp only [List.range'_zero, List.forIn_nil]
    refine _root_.Flock.RecAlgebra.RunsL.cast (_root_.Flock.RecAlgebra.RunsL.pure _) (by omega) ?_ ?_
    · simp [widesFrom, wide_wideAt, kOf]
    · rw [Nat.add_sub_cancel, getElem!_pos p.messages st.msg hlt]
  | n + 2, a, s, st, k, hK, _, hc, hm, hind => by
    have hlt : st.msg < p.messages.size := by omega
    rw [List.range'_succ, List.forIn_cons]
    refine _root_.Flock.RecAlgebra.RunsL.bind (laneBodyZ_mid_runs p sch zl a s st k _ (by omega) (hc 0 (by omega))
      (Array.getElem?_eq_getElem hlt)) ?_
    refine _root_.Flock.RecAlgebra.RunsL.cast (lanesZ_runs p sch zl (n + 1) (a + 1) _ _ (k + 1) (by omega)
      (by omega) (fun i hi => by rw [show k + 1 + i = k + (i + 1) by omega]; exact hc _ (by omega))
      (by simp only; omega) (by rw [show k + 1 + (n + 1) = k + (n + 2) by omega]; exact hind)) (by omega) ?_ ?_
    · rw [show widesFrom (roundsOf C) k (n + 2) = wideAt (roundsOf C) k :: widesFrom (roundsOf C) (k + 1) (n + 1)
        from widesFrom_succ _ _ _]
      simp [kOf, wide_wideAt, show k + 1 + (n + 1) = k + (n + 2) by omega]
    · simp only [show st.msg + 1 + (n + 1) = st.msg + (n + 2) by omega]

end Constructions.FlockTyped.Deployed.Converse
