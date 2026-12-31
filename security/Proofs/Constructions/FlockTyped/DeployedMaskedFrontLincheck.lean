module

public import Proofs.Constructions.FlockTyped.DeployedMaskedFrontSeam
public import Proofs.Constructions.FlockTyped.DeployedSteps
public import Proofs.Constructions.FlockTyped.DeployedLincheck

/-! The deployed lincheck behind the pads (`lincheckSpan`) against the typed check on the same numbers read as forms: a
run from the seam leaves the typed row, claims and forms (`lincheckSpan_run`), and it runs on every record that answers
its rounds (`lincheckSpan_runs`), for behind the pads the lincheck owes a row and checks nothing. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock.Transcript
open _root_.Flock (F128 Round Setup)
open _root_.Flock.Zk (Lin Replayed)
open _root_.Flock.RecAlgebra (AnswersL bind_of_ok label_eq absorbF_eq absorbSlice_eq)

/-- The proof's lincheck numbers behind their pads. -/
def lincheckForms (S : Constraints) (p : _root_.Flock.LincheckProof) :
    LincheckResponse (Affine F128 (padCount S)) S where
  rounds j := (.received p.rounds[j.val]!.1 (Slot.lincheckRound j 0 : Slot S).index,
    .received p.rounds[j.val]!.2 (Slot.lincheckRound j 1 : Slot S).index)
  row i := .received p.zPartial[i.val]! (Slot.row i : Slot S).index

/-- One round of the deployed lincheck on forms: the claim's form and the challenges. -/
def formStep (S : Constraints) (p : _root_.Flock.LincheckProof) (j : ℕ) (s : Lin × Array F128) (c : Array F128) :
    Lin × Array F128 :=
  let r := c.getD 0 0
  let e1 := Lin.masked p.rounds[j]!.1 ((layoutOf S).lc j 0) (layoutOf S).len
  let einf := Lin.masked p.rounds[j]!.2 ((layoutOf S).lc j 1) (layoutOf S).len
  let e0 := s.1.add e1
  let c1 := (e0.add e1).add einf
  (((einf.scale (r * r)).add (c1.scale r)).add e0, s.2.push r)

/-- The deployed rounds on the record's coins, from the seam. -/
def formEnd (S : Constraints) (p : _root_.Flock.LincheckProof) (x : FrontSeam) (rs : Array Round) (k : ℕ) :
    Lin × Array F128 :=
  (List.range' 0 (S.kLog - 6)).foldl (fun s j => formStep S p j s (rs[k + 2 + j]!).coins)
    (((x.a.scale ((rs[k]!).coins.getD 0 0)).add x.b).addConst ((rs[k + 1]!).coins.getD 0 0), #[])

/-- The deployed row's forms. -/
def formRow (S : Constraints) (p : _root_.Flock.LincheckProof) : Array Lin :=
  (Array.range 64).map fun i => Lin.masked p.zPartial[i]! ((layoutOf S).zp i) (layoutOf S).len

/-- What the deployed span returns, from its folded circuit w. -/
def formOut (S : Constraints) (p : _root_.Flock.LincheckProof) (x : FrontSeam) (rs : Array Round) (k : ℕ)
    (w : Array F128) :
    Replayed :=
  let last := (rs[k + 2 + (S.kLog - 6)]!).coins.getD 0 0
  { claims := _root_.Flock.abcClaims S.m S.kLog { z := x.z, rho := x.rho, rRest := x.r, vA := 0, vB := 0, vC := 0 }
      { w := 0, rPrime := last, rIn := (formEnd S p x rs k).2.reverse },
    abValue := Lin.combo (_root_.Flock.skipWeights last) (formRow S p) (layoutOf S).len, cValue := x.fc,
    cons := x.cons.push ("lincheck final",
      (formEnd S p x rs k).1.add (Lin.combo w (formRow S p) (layoutOf S).len)) }

/-- **The deployed span returns exactly where the record answers its rounds and the circuit folds to 64 entries.** -/
theorem lincheckSpan_iff (S : Constraints) (st : Setup) (m : st.m = S.m) (kLog : st.kLog = S.kLog) (p : _root_.Flock.Proof)
    (x : FrontSeam) (t : _root_.Flock.Transcript) (out : Replayed × _root_.Flock.Transcript) :
    lincheckSpan st (layoutOf S) p x t = .ok out ↔ LcAnswered t S.kLog p.lincheck ∧
      ∃ w, st.fold.folded ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
          (_root_.Flock.skipWeights x.z) (x.rho.extract 0 (S.kLog - 6)) (formEnd S p.lincheck x t.rounds t.k).2 = .ok w ∧
        w.size = 64 ∧ out = (formOut S p.lincheck x t.rounds t.k w, ⟨t.rounds, t.k + 3 + (S.kLog - 6), ByteArray.empty⟩) := by
  have loop := coinLoop_iff (fun j (s : Lin × Array F128) => do
      absorbF (p.lincheck.rounds[j]!).1
      absorbF (p.lincheck.rounds[j]!).2
      let rr ← _root_.Flock.Transcript.sample
      pure (ForInStep.yield (formStep S p.lincheck j s #[rr])))
    (formStep S p.lincheck)
    (fun j r => OneCoin r (encs [.one (p.lincheck.rounds[j]!).1, .one (p.lincheck.rounds[j]!).2, .sq 1 1]))
    (fun j s u b hu => by
      rw [bind_of_ok (absorbF_eq _ _), bind_of_ok (absorbF_eq _ _), sample_iff]
      simp only [absorbF_enc, hu]
      refine and_congr (by simp [encs]) ?_
      exact ⟨fun h => (Except.ok.inj h).symm, fun h => h ▸ rfl⟩)
  unfold lincheckSpan
  rw [m, kLog]
  dsimp only
  rw [bind_of_ok (label_eq _ _), sample_iff, sample_iff]
  dsimp only
  refine Iff.trans (and_congr_right fun _ => and_congr_right fun _ => bind_iff (loop _ _ _ _)) ?_
  dsimp only
  have fold : (List.foldl (fun s j => formStep S p.lincheck j s (t.rounds[t.k + 1 + 1 + j]!).coins)
      (((x.a.scale ((t.rounds[t.k]!).coins.getD 0 0)).add x.b).addConst ((t.rounds[t.k + 1]!).coins.getD 0 0), #[])
      (List.range' 0 (S.kLog - 6))) = formEnd S p.lincheck x t.rounds t.k := rfl
  rw [fold]
  have first : OneCoin t.rounds[t.k]! ((t.pending ++ header 2 0 "flock-lincheck-v0".toUTF8.size ++
      _root_.Flock.Transcript.padded "flock-lincheck-v0".toUTF8).data.toList ++ (Frame.sq 1 1).enc) ↔ OneCoin t.rounds[t.k]!
      (t.pending.data.toList ++ encs [.label "flock-lincheck-v0".toUTF8, .sq 1 1]) := by
    rw [label_enc]; simp [encs]
  have second : OneCoin t.rounds[t.k + 1]! (ByteArray.empty.data.toList ++ (Frame.sq 1 1).enc) ↔
      OneCoin t.rounds[t.k + 1]! (encs [.sq 1 1]) := by simp [encs]
  rw [first, second]
  rcases hw : st.fold.folded ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
      (_root_.Flock.skipWeights x.z) (x.rho.extract 0 (S.kLog - 6)) (formEnd S p.lincheck x t.rounds t.k).2 with err | w
  · refine iff_of_false ?_ (by rintro ⟨-, w, h, -⟩; cases h)
    rintro ⟨-, -, -, h⟩
    obtain ⟨_, _, h₀, -⟩ := bind_ok h
    cases h₀
  · dsimp only
    rw [pure_bind, check_iff, bind_of_ok (absorbSlice_eq _ _), sample_iff]
    dsimp only
    rw [absorbSlice_enc, beq_iff_eq]
    constructor
    · rintro ⟨h₀, h₁, hr, size, h₂, e⟩
      exact ⟨⟨h₀, h₁, hr, by simpa [encs] using h₂⟩, w, rfl, size, (Except.ok.inj e).symm.trans
        (Prod.ext rfl (by simp only [_root_.Flock.Transcript.mk.injEq, and_true, true_and]; omega))⟩
    · rintro ⟨⟨h₀, h₁, hr, h₂⟩, w', e, size, rfl⟩
      cases e
      refine ⟨h₀, h₁, hr, size, by simpa [encs] using h₂, ?_⟩
      exact congrArg Except.ok (Prod.ext rfl (by
        simp only [_root_.Flock.Transcript.mk.injEq, and_true, true_and]; omega))

/-! ## The same numbers, as forms -/

theorem FormIs.comm {k : ℕ} {x : Lin} {a b : Affine F128 k} (h : FormIs x (a + b)) : FormIs x (b + a) :=
  ⟨h.const.trans (add_comm (G := F128) _ _), h.size, fun i => (h.coeff i).trans (add_comm (G := F128) _ _)⟩

/-- A deployed round on forms is the typed update. -/
theorem formStep_is (S : Constraints) (p : _root_.Flock.LincheckProof) (j : Fin (S.kLog - 6)) {s : Lin × Array F128}
    {claim : Affine F128 (padCount S)} (h : FormIs s.1 claim) (c : Array F128) :
    FormIs (formStep S p j.val s c).1 (update claim ((lincheckForms S p).rounds j) (c.getD 0 0)) := by
  have e₁ := FormIs.masked p.rounds[j.val]!.1 (Slot.lincheckRound j 0 : Slot S).index
  have e₂ := FormIs.masked p.rounds[j.val]!.2 (Slot.lincheckRound j 1 : Slot S).index
  rw [← layout_lincheckRound] at e₁ e₂
  unfold formStep
  rw [layoutOf_len]
  exact ((e₂.scale _).add ((((h.add e₁).add e₁).add e₂).scale _)).add (h.add e₁)

/-- **The deployed rounds on forms are the typed ones.** -/
theorem formEnd_is (S : Constraints) (p : _root_.Flock.LincheckProof) (x : FrontSeam)
    (ev : Evaluations F128 (Affine F128 (padCount S)) S) (a : FormIs x.a ev.a) (b : FormIs x.b ev.b) (rs : Array Round)
    (k : ℕ) : let c := lincheckCoins S rs k
    FormIs (formEnd S p x rs k).1 (lincheckRounds c.rounds (ev.a * c.α + ev.b + c.β) (lincheckForms S p).rounds) := by
  intro c
  have start := ((a.scale c.α).add b).addConst c.β
  have key : ∀ n (hn : n ≤ S.kLog - 6), FormIs ((List.range' 0 n).foldl
      (fun s j => formStep S p j s (rs[k + 2 + j]!).coins) (((x.a.scale c.α).add x.b).addConst c.β, #[])).1
      (Fin.foldl n (fun claim i => update claim ((lincheckForms S p).rounds ⟨i.val, by omega⟩)
        (c.rounds ⟨i.val, by omega⟩)) (ev.a * c.α + ev.b + c.β)) := by
    intro n
    induction n with
    | zero => intro _; simpa using start
    | succ n ih =>
      intro hn
      rw [List.range'_concat, List.foldl_append, Fin.foldl_succ_last]
      simp only [List.foldl_cons, List.foldl_nil, Nat.zero_add, Nat.one_mul]
      exact formStep_is S p ⟨n, by omega⟩ (ih (by omega)) _
  exact key _ le_rfl

/-- The challenges of the deployed rounds are those of the lincheck in the clear. -/
theorem formEnd_coins (S : Constraints) (p : _root_.Flock.LincheckProof) (x : FrontSeam) (zc : _root_.Flock.ZcOut)
    (t : _root_.Flock.Transcript) : (formEnd S p x t.rounds t.k).2 = (lincheckEnd S zc p t).2 := by
  unfold formEnd lincheckEnd
  have key : ∀ (l : List ℕ) (s : Lin × Array F128) (s' : F128 × Array F128), s.2 = s'.2 →
      (l.foldl (fun s j => formStep S p j s (t.rounds[t.k + 2 + j]!).coins) s).2 =
        (l.foldl (fun s j => lStep p.rounds j s (t.rounds[t.k + 2 + j]!).coins) s').2 := by
    intro l
    induction l with
    | nil => intro s s' h; exact h
    | cons j l ih => intro s s' h; exact ih _ _ (show Array.push s.2 _ = Array.push s'.2 _ by rw [h])
  exact key _ _ _ rfl

theorem formRow_is (S : Constraints) (p : _root_.Flock.LincheckProof) (i : Fin 64) :
    FormIs (formRow S p)[i.val]! ((lincheckForms S p).row i) := by
  have e := FormIs.masked p.zPartial[i.val]! (Slot.row i : Slot S).index
  rw [← layout_row] at e
  unfold formRow
  rw [layoutOf_len, getElem!_pos _ _ (by simp), Array.getElem_map, Array.getElem_range]
  exact e

/-- The typed evaluations with their values in the clear at zero: what the points and the coins read. -/
def bare {S : Constraints} {A : Type} (ev : Evaluations F128 A S) : Evaluations F128 F128 S :=
  ⟨ev.z, ev.ρ, ev.outer, 0, 0, 0⟩

/-- The deployed evaluations' output at a seam, its values zero as the deployed replay writes them. -/
def FrontSeam.out (x : FrontSeam) : _root_.Flock.ZcOut :=
  { z := x.z, rho := x.rho, rRest := x.r, vA := 0, vB := 0, vC := 0 }

theorem SeamIs.outputs {S : Constraints} {x : FrontSeam} {ev : Evaluations F128 (Affine F128 (padCount S)) S}
    {c' : Affine F128 (padCount S)} (h : SeamIs S x ev c') : Outputs S x.out (bare ev) :=
  ⟨h.z, rfl, rfl, rfl, h.ρ_size, h.ρ, h.outer_size, h.outer⟩

/-- What the lincheck span hands on is what the typed check leaves. -/
structure LincheckIs (S : Constraints) (x : FrontSeam) (ev : Evaluations F128 (Affine F128 (padCount S)) S)
    (c' : Affine F128 (padCount S))
    (r : Claim F128 (Affine F128 (padCount S)) S × List (Equation (Affine F128 (padCount S)))) (rp : Replayed) : Prop where
  row : ∃ l, rp.cons = x.cons.push ("lincheck final", l) ∧ RowsAre #[("lincheck final", l)] r.2
  two : rp.claims.size = 2
  ab : ClaimAt S rp.claims[0]! r.1
  c : ClaimAt S rp.claims[1]! (ev.cClaim lagrange)
  abValue : FormIs rp.abValue r.1.value
  cValue : FormIs rp.cValue c'

/-- The first claim's evaluation point is independent of both values.
Forget them before substituting the concrete dot product and its masked form. -/
theorem IsClaim.firstPoint {S : Constraints} {zc : _root_.Flock.ZcOut} {lc : _root_.Flock.LcOut}
    {c : Claim F128 F128 S} (h : IsClaim S (_root_.Flock.abcClaims S.m S.kLog zc lc)[0]! c)
    {A : Type} (a : A) (w : F128) :
    ClaimAt S (_root_.Flock.abcClaims S.m S.kLog zc {lc with w})[0]! (⟨a,c.skip,c.point⟩ : Claim F128 A S) :=
  ⟨h.skip_size, h.skip, h.size, h.point⟩

/-- **What the deployed span returns is what the typed check leaves**, from the seam. -/
theorem formOut_is (S : Constraints) (st : Setup) (realizes : FoldRealizes st.fold S.model) (p : _root_.Flock.LincheckProof)
    (x : FrontSeam) (ev : Evaluations F128 (Affine F128 (padCount S)) S) (c' : Affine F128 (padCount S))
    (seam : SeamIs S x ev c') (t : _root_.Flock.Transcript) (w : Array F128)
    (hw : st.fold.folded ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
      (_root_.Flock.skipWeights x.z) (x.rho.extract 0 (S.kLog - 6)) (formEnd S p x t.rounds t.k).2 = .ok w) :
    LincheckIs S x ev c' (checkLincheck lagrange S ev (lincheckForms S p) (lincheckCoins S t.rounds t.k))
      (formOut S p x t.rounds t.k w) := by
  have same := seam.outputs
  obtain ⟨size, coins⟩ := lincheckEnd_coins S x.out p t
  have ends := formEnd_coins S p x x.out t
  obtain ⟨ab, c⟩ := claims_eq S x.out (bare ev) p t same
  rw [ends] at hw
  have entries := folded_eq S st.fold realizes _ _ _ _ _ w ev.ρ (lincheckCoins S t.rounds t.k).rounds seam.ρ_size seam.ρ
    size coins hw
  have wsize := folded_size S st.fold realizes size hw
  have rowSize : (formRow S p).size = 64 := by simp [formRow]
  have row := (formEnd_is S p x ev seam.a seam.b t.rounds t.k).add (FormIs.dot (k := padCount S) wsize rowSize
    (v := lincheckFold (S.kLog - 6) (lincheckCoins S t.rounds t.k).rounds (lincheckCircuit lagrange S ev.z ev.ρ
      (lincheckCoins S t.rounds t.k).α (lincheckCoins S t.rounds t.k).β))
    (fun i => by rw [entries i.val i.isLt, seam.z]; rfl) (formRow_is S p))
  have value := FormIs.dot (k := padCount S) (skipWeights_size ((t.rounds[t.k + 2 + (S.kLog - 6)]!).coins.getD 0 0)) rowSize
    (v := skipWeights lagrange (lincheckCoins S t.rounds t.k).last)
    (fun i => by simp [skipWeights, lagrange, lincheckCoins]) (formRow_is S p)
  rw [checkLincheck_eq]
  unfold formOut
  dsimp only
  rw [ends, layoutOf_len]
  refine ⟨⟨_, rfl, .cons ?_ .nil⟩, rfl, ?_, ?_, value, seam.c⟩
  · exact row.comm
  · rw [checkLincheck_eq] at ab
    exact ab.firstPoint (Constructions.FlockTyped.dot (lincheckForms S p).row
      (skipWeights lagrange (lincheckCoins S t.rounds t.k).last)) 0
  · have c := c { w := 0, rPrime := (lincheckCoins S t.rounds t.k).last, rIn := (lincheckEnd S x.out p t).2.reverse }
    exact ⟨c.skip_size, c.skip, c.size, c.point⟩

/-! ## Both directions -/

/-- **A returning lincheck span, read by the typed check**, from the seam: the record answers its rounds, it has read
    kLog − 3 of them with nothing pending, and what it hands on is what the typed check of the forms leaves. -/
theorem lincheckSpan_run (S : Constraints) (st : Setup) (m : st.m = S.m) (kLog : st.kLog = S.kLog)
    (realizes : FoldRealizes st.fold S.model) (p : _root_.Flock.Proof) (x : FrontSeam)
    (ev : Evaluations F128 (Affine F128 (padCount S)) S) (c' : Affine F128 (padCount S)) (seam : SeamIs S x ev c')
    (t t' : _root_.Flock.Transcript) (rp : Replayed) (h : lincheckSpan st (layoutOf S) p x t = .ok (rp, t')) :
    t' = ⟨t.rounds, t.k + 3 + (S.kLog - 6), ByteArray.empty⟩ ∧ LcAnswered t S.kLog p.lincheck ∧
      LincheckIs S x ev c' (checkLincheck lagrange S ev (lincheckForms S p.lincheck) (lincheckCoins S t.rounds t.k)) rp := by
  obtain ⟨answered, w, hw, -, e⟩ := (lincheckSpan_iff S st m kLog p x t _).mp h
  cases e
  exact ⟨rfl, answered, formOut_is S st realizes p.lincheck x ev c' seam t w hw⟩

/-- **The deployed lincheck span runs on every record that answers its rounds**: what it owes is a row, not a check. -/
theorem lincheckSpan_runs (S : Constraints) (st : Setup) (m : st.m = S.m) (kLog : st.kLog = S.kLog)
    (realizes : FoldRealizes st.fold S.model)
    (returns : ∀ (α β : F128) (lw ρ ts : Array F128), lw.size = 64 → ρ.size = S.kLog - 6 →
      ∃ w, st.fold.folded α β lw ρ ts = .ok w)
    (p : _root_.Flock.Proof) (x : FrontSeam) (ρ_size : x.rho.size = S.m - 6) (t : _root_.Flock.Transcript)
    (answered : LcAnswered t S.kLog p.lincheck) :
    ∃ rp, lincheckSpan st (layoutOf S) p x t = .ok (rp, ⟨t.rounds, t.k + 3 + (S.kLog - 6), ByteArray.empty⟩) := by
  obtain ⟨w, hw⟩ := returns ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
    (_root_.Flock.skipWeights x.z) (x.rho.extract 0 (S.kLog - 6)) (formEnd S p.lincheck x t.rounds t.k).2
    (skipWeights_size _) (by rw [Array.size_extract, ρ_size]; unfold Constraints.m; omega)
  have size := folded_size S st.fold realizes (by
    rw [formEnd_coins S p.lincheck x x.out t]; exact (lincheckEnd_coins S x.out p.lincheck t).1) hw
  exact ⟨_, (lincheckSpan_iff S st m kLog p x t _).mpr ⟨answered, w, hw, size, rfl⟩⟩

end Constructions.FlockTyped.Deployed
