import Proofs.Constructions.FlockTyped.DeployedMaskedFrontSeam
import Proofs.Constructions.FlockTyped.DeployedSteps
import Proofs.Constructions.FlockTyped.DeployedZerocheck

/-! The deployed zerocheck behind the pads (`zcSpan`) against the typed check on the same numbers read as forms: it
returns exactly on a record that answers its rounds (`zcSpan_iff`), for behind the pads the zerocheck owes rows and
checks nothing, and what it returns is the typed evaluations and its two rows, the repeated c's and the product's
(`zcSpan_run`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock.Transcript
open _root_.Flock (F128 Round Setup)
open _root_.Flock.Zk (Lin)
open _root_.Flock.RecAlgebra (AnswersL bind_of_ok label_eq absorbF_eq absorbSlice_eq absorbBytes_eq)

/-- The proof's zerocheck numbers behind their pads. -/
def zerocheckForms (S : Constraints) (p : _root_.Flock.ZerocheckProof) :
    ZerocheckResponse (Affine F128 (padCount S)) S where
  rowAB i := .received p.round1ab[i.val]! (Slot.rowAB i : Slot S).index
  rowC i := .received p.round1c[i.val]! (Slot.rowC i : Slot S).index
  rounds j := (.received p.rounds[j.val]!.1 (Slot.round j 0 : Slot S).index,
    .received p.rounds[j.val]!.2 (Slot.round j 1 : Slot S).index)
  a := .received p.finalA (Slot.a : Slot S).index
  b := .received p.finalB (Slot.b : Slot S).index

/-- They are the zerocheck part of the verifier's reading of the proof, whatever its other parts. -/
theorem zerocheckForms_read {Digest : Type} (S : Constraints) (p : _root_.Flock.ZerocheckProof)
    (l : LincheckResponse F128 S) (s : RingSwitchResponse F128 S) (o : HiddenResponse Digest F128 F128) :
    (Constructions.FlockTyped.read ⟨zerocheckResponse S p, l, s, o⟩).zerocheck = zerocheckForms S p := rfl

/-- **The record answers the masked zerocheck's messages**: from round `t.k`, each round it squeezes issued the coins
    asked for, after the bytes the verifier frames from the statement, the pads' root and the proof. -/
structure MaskedZerocheckAnswered (m : ℕ) (digest cap root : ByteArray) (p : _root_.Flock.ZerocheckProof)
    (t : _root_.Flock.Transcript) : Prop where
  first : (t.rounds[t.k]!).n = 6 ∧ AnswersL (t.rounds[t.k]!) (t.pending.data.toList ++
    encs [.label "flock-r1cs-v0".toUTF8, .bytes digest, .bytes cap, .label "flock-zerocheck-v0".toUTF8,
      .label _root_.Flock.Zk.LABEL_PADS.toUTF8, .bytes root, .sq 2 6])
  outer : (t.rounds[t.k + 1]!).n = m - 13 ∧ AnswersL (t.rounds[t.k + 1]!) (encs [.sq 2 (m - 13)])
  z : OneCoin (t.rounds[t.k + 2]!) (encs [.vec p.round1ab.toList, .vec p.round1c.toList, .sq 1 1])
  rounds : ∀ i < m - 6,
    OneCoin (t.rounds[t.k + 3 + i]!) (encs [.one (p.rounds[i]!).1, .one (p.rounds[i]!).2, .sq 1 1])

/-- One round of the deployed zerocheck on forms, at the outer point r: the claim's form and the challenges. -/
def zcStep (S : Constraints) (p : _root_.Flock.ZerocheckProof) (r : Array F128) (j : ℕ) (s : Lin × Array F128)
    (c : Array F128) : Lin × Array F128 :=
  let e := c.getD 0 0
  let g1 := Lin.masked p.rounds[j]!.1 ((layoutOf S).ml j 0) (layoutOf S).len
  let ginf := Lin.masked p.rounds[j]!.2 ((layoutOf S).ml j 1) (layoutOf S).len
  let g0 := (s.1.add (g1.scale r[j]!)).scale (1 + r[j]!).inv
  (((g0.scale (1 + e)).add (g1.scale e)).add (ginf.scale (e * (1 + e))), s.2.push e)

/-- A row's 64 numbers behind their pads, at the layout's places. -/
def rowForms (S : Constraints) (v : Array F128) (place : ℕ → ℕ) : Array Lin :=
  (Array.range 64).map fun i => Lin.masked v[i]! (place i) (layoutOf S).len

/-- The deployed c, a form. -/
def zcC (S : Constraints) (p : _root_.Flock.ZerocheckProof) (z : F128) : Lin :=
  Lin.combo (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv z)
    (rowForms S p.round1c (layoutOf S).r1c) (layoutOf S).len

/-- The deployed first claim, a form. -/
def zcFirst (S : Constraints) (p : _root_.Flock.ZerocheckProof) (z : F128) : Lin :=
  (Lin.combo (_root_.Flock.combWeights z) ((Array.range 64).map fun i =>
    (rowForms S p.round1ab (layoutOf S).r1ab)[i]!.add (rowForms S p.round1c (layoutOf S).r1c)[i]!) (layoutOf S).len).add
      (zcC S p z)

/-- The deployed rounds on the record's coins, from round k. -/
def zcEnd (S : Constraints) (p : _root_.Flock.ZerocheckProof) (rs : Array Round) (k : ℕ) : Lin × Array F128 :=
  (List.range' 0 (S.m - 6)).foldl
    (fun s j => zcStep S p (_root_.Flock.pinned ++ (rs[k + 1]!).coins) j s (rs[k + 3 + j]!).coins)
    (zcFirst S p ((rs[k + 2]!).coins.getD 0 0), #[])

/-- What the deployed zerocheck span returns. -/
def zcSeam (S : Constraints) (p : _root_.Flock.ZerocheckProof) (rs : Array Round) (k : ℕ) : FrontSeam where
  z := (rs[k + 2]!).coins.getD 0 0
  rho := (zcEnd S p rs k).2
  r := _root_.Flock.pinned ++ (rs[k + 1]!).coins
  a := Lin.masked p.finalA (layoutOf S).fa (layoutOf S).len
  b := Lin.masked p.finalB (layoutOf S).fb (layoutOf S).len
  fc := Lin.masked p.finalC (layoutOf S).fc (layoutOf S).len
  cons := #[("zerocheck c_eval", (zcC S p ((rs[k + 2]!).coins.getD 0 0)).add
      (Lin.masked p.finalC (layoutOf S).fc (layoutOf S).len)),
    ("zerocheck final a·b", (zcEnd S p rs k).1.add ⟨p.finalA * p.finalB,
      (((Array.replicate (layoutOf S).len 0).set! (layoutOf S).fb p.finalA).set! (layoutOf S).fa p.finalB).set!
        (layoutOf S).hab 1⟩)]

/-- **The deployed zerocheck span returns exactly on a record that answers its rounds**, its last two numbers framed and
    not yet answered. -/
theorem zcSpan_iff (S : Constraints) (hm : 14 ≤ S.m) (st : Setup) (m : st.m = S.m) (p : _root_.Flock.Proof)
    (root : ByteArray) (t : _root_.Flock.Transcript) (out : FrontSeam × _root_.Flock.Transcript) :
    zcSpan st (layoutOf S) p root t = .ok out ↔
      MaskedZerocheckAnswered S.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) root p.zerocheck t ∧
        out = (zcSeam S p.zerocheck t.rounds t.k, ⟨t.rounds, t.k + 3 + (S.m - 6),
          ⟨(encs [.one p.zerocheck.finalA, .one p.zerocheck.finalB]).toArray⟩⟩) := by
  have loop := fun r => coinLoop_iff (fun j (s : Lin × Array F128) => do
      absorbF (p.zerocheck.rounds[j]!).1
      absorbF (p.zerocheck.rounds[j]!).2
      let rr ← _root_.Flock.Transcript.sample
      pure (ForInStep.yield (zcStep S p.zerocheck r j s #[rr])))
    (zcStep S p.zerocheck r)
    (fun j R => OneCoin R (encs [.one (p.zerocheck.rounds[j]!).1, .one (p.zerocheck.rounds[j]!).2, .sq 1 1]))
    (fun j s u b hu => by
      rw [bind_of_ok (absorbF_eq _ _), bind_of_ok (absorbF_eq _ _), sample_iff]
      simp only [absorbF_enc, hu]
      refine and_congr (by simp [encs]) ?_
      exact ⟨fun h => (Except.ok.inj h).symm, fun h => h ▸ rfl⟩)
  have last : F128.pushBytes (F128.pushBytes (ByteArray.empty ++ header 3 1 1) p.zerocheck.finalA ++ header 3 1 1)
      p.zerocheck.finalB = ⟨(encs [.one p.zerocheck.finalA, .one p.zerocheck.finalB]).toArray⟩ :=
    ByteArray.ext (Array.ext' (by rw [absorbF_enc, absorbF_enc]; simp [encs]))
  unfold zcSpan
  rw [m]
  dsimp only
  rw [bind_of_ok (label_eq _ _), bind_of_ok (absorbBytes_eq _ _), bind_of_ok (absorbBytes_eq _ _),
    bind_of_ok (label_eq _ _), bind_of_ok (label_eq _ _), bind_of_ok (absorbBytes_eq _ _)]
  unfold sampleVec
  rw [squeeze_iff (by decide), squeeze_iff (by omega), bind_of_ok (absorbSlice_eq _ _), bind_of_ok (absorbSlice_eq _ _),
    sample_iff]
  dsimp only
  refine Iff.trans (and_congr_right fun _ => and_congr_right fun _ => and_congr_right fun _ =>
    bind_iff (loop _ _ _ _ _)) ?_
  dsimp only
  rw [bind_of_ok (absorbF_eq _ _), bind_of_ok (absorbF_eq _ _)]
  dsimp only
  rw [last]
  simp only [label_enc, absorbBytes_enc, absorbSlice_enc]
  constructor
  · rintro ⟨h₀, h₁, h₂, hr, e⟩
    exact ⟨⟨by simpa [encs] using h₀, by simpa [encs] using h₁, by simpa [encs] using h₂, hr⟩,
      (Except.ok.inj e).symm⟩
  · rintro ⟨⟨h₀, h₁, h₂, hr⟩, rfl⟩
    exact ⟨by simpa [encs] using h₀, by simpa [encs] using h₁, by simpa [encs] using h₂, hr, rfl⟩

/-! ## The same numbers, as forms -/

theorem rowForms_is (S : Constraints) (v : Array F128) (place : ℕ → ℕ) (slot : Fin 64 → Slot S)
    (same : ∀ i : Fin 64, place i.val = (slot i).index.val) (i : Fin 64) :
    FormIs (rowForms S v place)[i.val]! (.received v[i.val]! (slot i).index) := by
  have e := FormIs.masked v[i.val]! (slot i).index
  rw [← same] at e
  unfold rowForms
  rw [layoutOf_len, getElem!_pos _ _ (by simp), Array.getElem_map, Array.getElem_range]
  exact e

/-- A deployed combination of 64 forms is the typed row against 64 coins. -/
theorem FormIs.rowDot {k : ℕ} {ws : Array F128} {ls : Array Lin} (hw : ws.size = 64) (hl : ls.size = 64)
    {u : Fin 64 → F128} {v : Fin 64 → Affine F128 k} (weights : ∀ i : Fin 64, ws[i.val]! = u i)
    (forms : ∀ i : Fin 64, FormIs ls[i.val]! (v i)) :
    FormIs (Lin.combo ws ls k) (Constructions.FlockTyped.rowDot u v) :=
  FormIs.dot hw hl (fun i => by rw [weights, dite_eq_left i.isLt]) forms

theorem zcC_is (S : Constraints) (p : _root_.Flock.ZerocheckProof) (z : F128) :
    FormIs (zcC S p z) (rowDot (skip.other z) (zerocheckForms S p).rowC) := by
  unfold zcC
  rw [layoutOf_len]
  exact FormIs.rowDot (by rw [lagrange_size, nodesL_size]) (by simp [rowForms]) (fun _ => rfl)
    (rowForms_is S _ _ (Slot.rowC ·) (layout_rowC S))

theorem zcFirst_is (S : Constraints) (p : _root_.Flock.ZerocheckProof) (z : F128) :
    FormIs (zcFirst S p z) (skipRound rowDot (skip.vanishing z) (skip.other z) (zerocheckForms S p).rowAB
      (zerocheckForms S p).rowC) := by
  unfold zcFirst
  refine FormIs.add ?_ (zcC_is S p z)
  rw [layoutOf_len]
  refine FormIs.rowDot (combWeights_size z) (by simp) (fun _ => rfl) fun i => ?_
  rw [getElem!_pos _ _ (by simp), Array.getElem_map, Array.getElem_range]
  exact (rowForms_is S _ _ (Slot.rowAB ·) (layout_rowAB S) i).add (rowForms_is S _ _ (Slot.rowC ·) (layout_rowC S) i)

/-- A deployed round on forms is the typed round. -/
theorem zcStep_is (S : Constraints) (p : _root_.Flock.ZerocheckProof) (r : Array F128) (j : Fin (S.m - 6))
    {s : Lin × Array F128} {claim : Affine F128 (padCount S)} (h : FormIs s.1 claim) (c : Array F128) :
    FormIs (zcStep S p r j.val s c).1 (zerocheckRound r[j.val]! claim ((zerocheckForms S p).rounds j) (c.getD 0 0)) := by
  have e₁ := FormIs.masked p.rounds[j.val]!.1 (Slot.round j 0 : Slot S).index
  have e₂ := FormIs.masked p.rounds[j.val]!.2 (Slot.round j 1 : Slot S).index
  rw [← layout_round] at e₁ e₂
  unfold zcStep
  rw [layoutOf_len]
  exact ((((h.add (e₁.scale _)).scale _).scale _).add (e₁.scale _)).add (e₂.scale _)

/-- **The deployed rounds on forms are the typed ones**, and their challenges the record's coins. -/
theorem zcEnd_is (S : Constraints) (p : _root_.Flock.ZerocheckProof) (rs : Array Round) (k : ℕ) :
    FormIs (zcEnd S p rs k).1
        (checkZerocheck skip pinned S (zerocheckForms S p) (zerocheckCoins S rs k)).2.claim ∧
      (zcEnd S p rs k).2.size = S.m - 6 ∧
        ∀ j : Fin (S.m - 6), (zcEnd S p rs k).2[j.val]! = (zerocheckCoins S rs k).ρ j := by
  have key : ∀ n (hn : n ≤ S.m - 6), FormIs ((List.range' 0 n).foldl
      (fun s j => zcStep S p (_root_.Flock.pinned ++ (rs[k + 1]!).coins) j s (rs[k + 3 + j]!).coins)
        (zcFirst S p ((rs[k + 2]!).coins.getD 0 0), #[])).1
      (Fin.foldl n (fun claim i => zerocheckRound (outerPoint pinned (zerocheckCoins S rs k).outer ⟨i.val, by omega⟩) claim
        ((zerocheckForms S p).rounds ⟨i.val, by omega⟩) ((zerocheckCoins S rs k).ρ ⟨i.val, by omega⟩))
        (skipRound rowDot (skip.vanishing (zerocheckCoins S rs k).z) (skip.other (zerocheckCoins S rs k).z)
          (zerocheckForms S p).rowAB (zerocheckForms S p).rowC)) := by
    intro n
    induction n with
    | zero => intro _; rw [List.range'_zero, List.foldl_nil, Fin.foldl_zero]; exact zcFirst_is S p _
    | succ n ih =>
      intro hn
      rw [List.range'_concat, List.foldl_append, Fin.foldl_succ_last]
      simp only [List.foldl_cons, List.foldl_nil, Nat.zero_add, Nat.one_mul]
      have e := zcStep_is S p (_root_.Flock.pinned ++ (rs[k + 1]!).coins) ⟨n, by omega⟩ (ih (by omega)) (rs[k + 3 + n]!).coins
      rw [outer_eq S _ ⟨n, by omega⟩] at e
      exact e
  have coins : ∀ (l : List ℕ) (s : Lin × Array F128), (l.foldl
      (fun s j => zcStep S p (_root_.Flock.pinned ++ (rs[k + 1]!).coins) j s (rs[k + 3 + j]!).coins) s).2 =
        s.2 ++ (l.map fun j => (rs[k + 3 + j]!).coins.getD 0 0).toArray := by
    intro l
    induction l with
    | nil => intro s; simp
    | cons j l ih => intro s; rw [List.foldl_cons, ih]; simp [zcStep]
  refine ⟨key _ le_rfl, ?_, fun j => ?_⟩
  · unfold zcEnd; rw [coins]; simp
  · unfold zcEnd
    rw [coins, getElem!_pos _ _ (by simp), Array.getElem_append_right (by simp)]
    simp [zerocheckCoins]

/-- **What the deployed zerocheck span returns is what the typed check leaves**: the evaluations, held as forms, with the
    repeated c the form the inner argument sends; and its two rows, the c rows' value against the repeated c and the
    product's. -/
theorem zcSeam_is (S : Constraints) (hm : 14 ≤ S.m) (p : _root_.Flock.ZerocheckProof) (rs : Array Round) (k : ℕ)
    (size : (rs[k + 1]!).coins.size = S.m - 13) :
    let r := checkZerocheck skip pinned S (zerocheckForms S p) (zerocheckCoins S rs k)
    let c' : Affine F128 (padCount S) := .received p.finalC (Slot.c : Slot S).index
    SeamIs S (zcSeam S p rs k) r.1 c' ∧
      RowsAre (zcSeam S p rs k).cons [(r.1.c, c'), Product.row (Slot.product : Slot S).index r.2] := by
  intro r c'
  obtain ⟨claim, ρ_size, ρ⟩ := zcEnd_is S p rs k
  have a := FormIs.masked p.finalA (Slot.a : Slot S).index
  have b := FormIs.masked p.finalB (Slot.b : Slot S).index
  have c := FormIs.masked p.finalC (Slot.c : Slot S).index
  have ne : ∀ s s' : Slot S, s ≠ s' → s.index ≠ s'.index := fun s s' => Slot.index_injective.ne
  have product := FormIs.product r.2.claim p.finalA p.finalB (Slot.a : Slot S).index (Slot.b : Slot S).index
    (Slot.product : Slot S).index (ne _ _ (by simp)) (ne _ _ (by simp)) (ne _ _ (by simp))
  rw [← layout_a] at a product
  rw [← layout_b] at b product
  rw [← layout_product] at product
  rw [← layout_c] at c
  have seven : _root_.Flock.pinned.size = 7 := FlockLevel3.pinned_size
  have row₁ : FormIs ((zcC S p ((rs[k + 2]!).coins.getD 0 0)).add
      (Lin.masked p.finalC (layoutOf S).fc (padCount S))) (r.1.c + c') := by
    have value : r.1.c = rowDot (skip.other (zerocheckCoins S rs k).z) (zerocheckForms S p).rowC := rfl
    rw [value]
    exact (zcC_is S p (zerocheckCoins S rs k).z).add c
  have row₂ := claim.add product
  unfold zcSeam
  rw [layoutOf_len]
  refine ⟨⟨rfl, ρ_size, ρ, ?_, outer_eq S _, a, b, c⟩, .cons ?_ (.cons ?_ .nil)⟩
  · dsimp only
    rw [Array.size_append, seven, size]
    omega
  · exact row₁
  · dsimp only
    exact row₂

/-- **A returning zerocheck span, read by the typed check.** -/
theorem zcSpan_run (S : Constraints) (hm : 14 ≤ S.m) (st : Setup) (m : st.m = S.m) (p : _root_.Flock.Proof)
    (root : ByteArray) (t t' : _root_.Flock.Transcript) (wf : RoundsWF t.rounds) (x : FrontSeam)
    (h : zcSpan st (layoutOf S) p root t = .ok (x, t')) :
    let r := checkZerocheck skip pinned S (zerocheckForms S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let c' : Affine F128 (padCount S) := .received p.zerocheck.finalC (Slot.c : Slot S).index
    t' = ⟨t.rounds, t.k + 3 + (S.m - 6), ⟨(encs [.one p.zerocheck.finalA, .one p.zerocheck.finalB]).toArray⟩⟩ ∧
      MaskedZerocheckAnswered S.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) root p.zerocheck t ∧
        SeamIs S x r.1 c' ∧ RowsAre x.cons [(r.1.c, c'), Product.row (Slot.product : Slot S).index r.2] := by
  obtain ⟨answered, e⟩ := (zcSpan_iff S hm st m p root t _).mp h
  cases e
  exact ⟨rfl, answered, zcSeam_is S hm p.zerocheck t.rounds t.k ((RoundsWF.get wf _).trans answered.outer.1)⟩

/-- **The deployed zerocheck span runs on every record that answers its rounds.** -/
theorem zcSpan_runs (S : Constraints) (hm : 14 ≤ S.m) (st : Setup) (m : st.m = S.m) (p : _root_.Flock.Proof)
    (root : ByteArray) (t : _root_.Flock.Transcript)
    (answered : MaskedZerocheckAnswered S.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) root p.zerocheck t) :
    ∃ x, zcSpan st (layoutOf S) p root t = .ok (x, ⟨t.rounds, t.k + 3 + (S.m - 6),
      ⟨(encs [.one p.zerocheck.finalA, .one p.zerocheck.finalB]).toArray⟩⟩) :=
  ⟨_, (zcSpan_iff S hm st m p root t _).mpr ⟨answered, rfl⟩⟩

end Constructions.FlockTyped.Deployed
