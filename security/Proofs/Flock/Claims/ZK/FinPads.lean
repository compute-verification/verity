module

public import Proofs.Flock.Claims.ZK.FinExe
public import Proofs.Flock.Claims.ZK.HiSalts
public import Proofs.Flock.Claims.ZK.Round1Root
import Mathlib.Algebra.Order.Floor.Extended
import Mathlib.Algebra.Order.Interval.Basic
import Mathlib.Analysis.Complex.UpperHalfPlane.Basic
import Mathlib.Analysis.SpecialFunctions.Bernstein
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Combinatorics.Enumerative.DyckWord
import Mathlib.Combinatorics.SimpleGraph.Triangle.Removal
import Mathlib.Data.NNRat.Floor
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Geometry.Euclidean.Altitude
import Mathlib.NumberTheory.Chebyshev
import Mathlib.NumberTheory.Height.NumberField
import Mathlib.NumberTheory.Height.Projectivization
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.NumberTheory.SelbergSieve
import Mathlib.RingTheory.Radical.NatInt
import Mathlib.Tactic.Echelon.Zsqrtd
import Mathlib.Tactic.NormNum.Irrational
import Mathlib.Tactic.NormNum.IsCoprime
import Mathlib.Tactic.NormNum.IsSquare
import Mathlib.Tactic.NormNum.LegendreSymbol
import Mathlib.Tactic.NormNum.ModEq
import Mathlib.Tactic.NormNum.NatFib
import Mathlib.Tactic.NormNum.NatLog
import Mathlib.Tactic.NormNum.NatSqrt
import Mathlib.Tactic.NormNum.Ordinal
import Mathlib.Tactic.NormNum.Parity
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.Topology.Sheaves.Init
import Proofs.Flock.Claims.Complete.Zk.InnerGo
import Proofs.Flock.Claims.Complete.ZkTables.Table
import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictInner
import Proofs.Flock.Soundness.Refine.Arith

/-!
# The pads' opened columns and salts read from the views are the session's (`repOpenRest_pads`)

`FinalRest`'s pads half: in a rep's context (`RepCtx`), where the rep read from the views (`repVE`) and the session's
rep (`repHE`) both return at one history `l'`, their inner proofs open the same columns and salts.

* `FlockComplete.RunPost`: what every returning run satisfies, with its `bind`, `ite` and `throw` rules.
* `FlockComplete.repCut_padsAt`, `FlockComplete.repPZk_padsAt`: answered by `asksCut`, both reps open their pads
  commitment at `padQs`, the last round's `Q` coins mod the commitment's size (`PadsAt`): the sample is the last thing
  `innerCut` and `innerP` do (`sampleVecP_asksCut`).
* `Masked.colPAt_exe`, `Masked.srcV_pads`: at an opened position's tree position the views' columns and salt are the
  codes of `h ‖ pad_h` and `μ ‖ pad_μ` and the tape's pads salt fitted to 192 bytes, as in the session's commitment
  (`innerCommitP_rows`, `innerCommitP_salts`).
* `Masked.padPos_of_mem`: a queried position is opened.
* `Masked.repOpenRest_pads`: the session's rep ends at the next rep's first round (`repExact`), so the last round is
  `innerOff 3`'s, whose coins are the table's `qP`. Each queried position is then opened (`coinedOf_sP_val`), and there
  the views' commitment (`fillP`) is the session's.
-/

@[expose] public section

namespace FlockComplete

open Flock

/-- **What every returning run of `m` satisfies**: `P` at its value, its last transcript and its last history. -/
def RunPost {α : Type} (m : TMW PS α) (P : α → Transcript → Array Hash.Msg → Prop) : Prop :=
  ∀ s l a t l', (m.run s).go l = (.ok (a, t), l') → P a t l'

namespace RunPost

variable {α β : Type} {P : β → Transcript → Array Hash.Msg → Prop}

theorem bind {x : TMW PS α} {f : α → TMW PS β} (h : ∀ a, RunPost (f a) P) : RunPost (x >>= f) P := by
  intro s l b t l' e
  rw [StateT.run_bind] at e
  obtain ⟨⟨a, s'⟩, l₁, -, e₂⟩ := JsonRT.go_bind_ok e
  exact h a s' l₁ b t l' e₂

theorem bind_pure {x : TMW PS α} {g : α → β} (h : RunPost x fun a t l => P (g a) t l) :
    RunPost (x >>= fun a => pure (g a)) P := by
  intro s l b t l' e
  rw [StateT.run_bind] at e
  obtain ⟨⟨a, s'⟩, l₁, e₁, e₂⟩ := JsonRT.go_bind_ok e
  have e₃ : ((pure (g a) : TMW PS β).run s').go l₁ = (.ok (g a, s'), l₁) := rfl
  rw [e₃] at e₂
  simp only [Prod.mk.injEq, Except.ok.injEq] at e₂
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := e₂
  exact h s l a s' l₁ e₁

theorem ite {c : Prop} [Decidable c] {x y : TMW PS β} (hx : RunPost x P) (hy : RunPost y P) :
    RunPost (if c then x else y) P := by
  split
  · exact hx
  · exact hy

theorem throw {e : String} : RunPost (MonadExcept.throw e : TMW PS β) P := by
  intro s l a t l' h
  cases h

theorem mono {x : TMW PS β} {Q : β → Transcript → Array Hash.Msg → Prop} (h : RunPost x Q)
    (hQP : ∀ a t l, Q a t l → P a t l) : RunPost x P :=
  fun s l a t l' e => hQP _ _ _ (h s l a t l' e)

end RunPost

/-- **A sample of `m ≠ 0` coins answered by `asksCut`** returns the coin of its round, the last of its history. -/
theorem sampleVecP_asksCut (coin : ℕ → ℕ → F128) (n : ℕ) {m : ℕ} (hm : m ≠ 0) :
    RunPost (sampleVecP (asksCut coin n) m) fun v _ l => v = (Array.range m).map (coin (l.size - 1)) := by
  intro s l v t l' e
  simp only [sampleVecP, squeezeP, StateT.run, hm, ite_false] at e
  obtain ⟨a, l₁, e₁, e₂⟩ := JsonRT.go_bind_ok e
  have e₀ : ((asksCut coin n).round (Transcript.framed s 2 m)).go l =
      (if n ≤ l.size then (MonadExcept.throw "past the openings" : PS (ℕ → F128)) else pure (coin l.size)).go
        (l.push (Claims.toMsg (Transcript.framed s 2 m))) := rfl
  rw [e₀] at e₁
  by_cases hn : n ≤ l.size
  · simp only [hn, ↓reduceIte] at e₁
    cases e₁
  · simp only [hn, ↓reduceIte] at e₁
    simp only [JsonRT.go_pure, Prod.mk.injEq, Except.ok.injEq] at e₁
    obtain ⟨rfl, rfl⟩ := e₁
    simp only [JsonRT.go_pure, Prod.mk.injEq, Except.ok.injEq] at e₂
    obtain ⟨⟨rfl, -⟩, rfl⟩ := e₂
    simp

/-- **The pads positions the inner proof queries** at its last history `l`: its last round's `Q` coins, each mod `n`. -/
def padQs (coin : ℕ → ℕ → F128) (l : Array Hash.Msg) (n : ℕ) : Array ℕ :=
  ((Array.range Zk.Q).map (coin (l.size - 1))).map fun w => w.lo.toNat % n

/-- **An inner proof opens `ic` at the queried positions**: its columns and salts are `ic`'s at `padQs`. -/
def PadsAt (coin : ℕ → ℕ → F128) (ic : InnerCommit) (ip : Zk.InnerProof) (l : Array Hash.Msg) : Prop :=
  ip.opened = (padQs coin l ic.ch.size).map (fun j => (ic.ch[j]!, ic.cm[j]!)) ∧
    ip.salts = (padQs coin l ic.ch.size).map fun j => ic.salts[j]!

theorem padsAt_last (coin : ℕ → ℕ → F128) (n : ℕ) (ic : InnerCommit) {g : Array F128 → Zk.InnerProof}
    (hg : ∀ v, (g v).opened = (v.map fun w => w.lo.toNat % ic.ch.size).map (fun j => (ic.ch[j]!, ic.cm[j]!)) ∧
      (g v).salts = (v.map fun w => w.lo.toNat % ic.ch.size).map fun j => ic.salts[j]!) :
    RunPost (sampleVecP (asksCut coin n) Zk.Q >>= fun v => pure (g v)) fun ip _ l => PadsAt coin ic ip l :=
  RunPost.bind_pure (RunPost.mono (sampleVecP_asksCut coin n (by decide)) fun v _ l hv => by
    subst hv
    exact hg _)

/-- **`innerCut` answered by `asksCut` opens its commitment at the queried positions.** -/
theorem innerCut_padsAt (coin : ℕ → ℕ → F128) (n : ℕ) (lay : Zk.PadLayout) (ic : InnerCommit) (finalC : F128)
    (src : RepSrc) (cons : Array (String × Zk.Lin)) :
    RunPost (innerCut (asksCut coin n) lay ic finalC src cons) fun ip _ l => PadsAt coin ic ip l := by
  unfold innerCut
  refine RunPost.bind fun _ => RunPost.bind fun _ => RunPost.bind fun _ => RunPost.bind fun _ =>
    RunPost.bind fun _ => RunPost.bind fun _ => RunPost.bind fun _ => ?_
  dsimp only
  refine RunPost.ite (RunPost.bind fun _ => ?_) ?_ <;>
    exact RunPost.bind fun _ => padsAt_last coin n ic fun _ => ⟨rfl, rfl⟩

/-- **`innerP` answered by `asksCut` opens its commitment at the queried positions.** -/
theorem innerP_padsAt (coin : ℕ → ℕ → F128) (n : ℕ) (hs : Hashes PS) (lay : Zk.PadLayout) (p : PadsZk)
    (ic : InnerCommit) (finalC : F128) (cons : Array (String × Zk.Lin)) :
    RunPost (innerP (asksCut coin n) hs lay p ic finalC cons) fun ip _ l => PadsAt coin ic ip l := by
  unfold innerP
  refine RunPost.bind fun _ => RunPost.bind fun _ => RunPost.bind fun _ => RunPost.bind fun _ =>
    RunPost.bind fun _ => ?_
  dsimp only
  refine RunPost.ite (RunPost.bind fun _ => ?_) ?_ <;>
  · refine RunPost.bind fun _ => RunPost.bind fun _ => RunPost.bind fun _ => ?_
    refine RunPost.ite (RunPost.bind fun _ => ?_) ?_ <;>
      exact RunPost.bind fun _ => padsAt_last coin n ic fun _ => ⟨rfl, rfl⟩

/-- **The rep from the source answered by `asksCut` opens its pads commitment at the queried positions.** -/
theorem repCut_padsAt (coin : ℕ → ℕ → F128) (n : ℕ) (hs : Hashes PS) (st : Setup) (sch : Schedule) (rep : ℕ)
    (dom : ByteArray) (cm0 : Commit) (extras : Array Claim) (ic : InnerCommit) (src : RepSrc)
    (prior : Array (List F128)) (words : List ℕ) :
    RunPost (repCut (asksCut coin n) hs st sch rep dom cm0 extras ic src prior words)
      fun p _ l => PadsAt coin ic p.inner l := by
  unfold repCut
  exact RunPost.bind fun ⟨_, _, _, _, _⟩ => RunPost.bind fun ⟨_, _, _⟩ => RunPost.bind fun _ =>
    RunPost.bind fun ⟨_, _⟩ => RunPost.bind fun _ =>
      RunPost.bind_pure (RunPost.mono (innerCut_padsAt coin n _ ic _ src _) fun _ _ _ h => h)

/-- **The session's rep answered by `asksCut` opens its pads commitment at the queried positions.** -/
theorem repPZk_padsAt (coin : ℕ → ℕ → F128) (n : ℕ) (hs : Hashes PS) (st : Setup) (sch : Schedule) (tPad rep : ℕ)
    (dom : ByteArray) (tr : Trace) (t : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk)
    (ic : InnerCommit) (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64)
    (prior : Array (List F128)) (words : List ℕ) :
    RunPost
      (repPZk (asksCut coin n) hs st sch tPad rep dom tr t cm0 extras pads ic extra lanePad salt nonce prior words)
      fun p _ l => PadsAt coin ic p.inner l := by
  unfold repPZk
  exact RunPost.bind fun ⟨_, _⟩ => RunPost.bind fun ⟨_, _⟩ => RunPost.bind fun _ => RunPost.bind fun ⟨_, _, _⟩ =>
    RunPost.bind fun ⟨_, _, _⟩ => RunPost.bind fun _ => RunPost.bind fun ⟨_, _⟩ => RunPost.bind fun _ =>
      RunPost.bind_pure (RunPost.mono (innerP_padsAt coin n hs _ pads ic _ _) fun _ _ _ h => h)

end FlockComplete

namespace Claims.ZKMal.Masked

open Claims FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge CoinLayer

attribute [local irreducible] Composed.treeEquiv

/-- **A `--zk` table's pads read from cell `j` are the tape's**, entry by entry, at rep `r` and the pad layout: the
sizes of `h ‖ pad_h` and `μ ‖ pad_μ`, and their entries at each pad's layout index and at each padding symbol's. -/
theorem pads_any (P : Composed.LigProver) {st : _root_.Flock.Stmt} (z : ZkHidden.ZkTab st)
    (t : Fin Claims.Flock.zkTableCap → ExeCell) (μ : ℕ → ℕ → _root_.Flock.F128) (j : Fin Claims.Flock.zkTableCap)
    (r : Fin 2) :
    let L := _root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0
    let pd := FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val L
    let B : ZkView.Base (tabOf P z).z (tabOf P z).Hi := (cellRead P z (t j)).1
    L.len = (tabOf P z).z.nE + 4 ∧
      (pd.h ++ pd.padH).size = (tabOf P z).z.nE + 4 + (tabOf P z).z.nPad ∧
      (pd.mu ++ pd.padMu).size = (tabOf P z).z.nE + 4 + (tabOf P z).z.nPad ∧
      (∀ i : ZK.PadIdx (tabOf P z).z.nE, fOf (pd.h ++ pd.padH)[Composed.padIdx i]! =
        Composed.padH (nE := (tabOf P z).z.nE) ⟨L.fa, Nat.lt_of_succ_lt (Composed.fa_lt z.table st)⟩
          ⟨L.fb, Composed.fa_lt z.table st⟩ (B.2.2.1 r) i) ∧
      (∀ i : ZK.PadIdx (tabOf P z).z.nE, fOf (pd.mu ++ pd.padMu)[Composed.padIdx i]! = B.2.2.2.2.2.1 r i) ∧
      (∀ k : Fin (tabOf P z).z.nPad, fOf (pd.h ++ pd.padH)[(tabOf P z).z.nE + 4 + k.val]! = B.2.2.2.1 r k) ∧
      ∀ k : Fin (tabOf P z).z.nPad,
        fOf (pd.mu ++ pd.padMu)[(tabOf P z).z.nE + 4 + k.val]! = B.2.2.2.2.1 r k := by
  intro L pd B
  have hL : L = _root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0 := rfl
  have hpd : pd = FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val L := rfl
  have hB : B = (cellRead P z (t j)).1 := rfl
  set T : FlockComplete.TapeZk := { exeTape t with mask := μ } with hT
  have hz := fits_zkTab P z
  have hE : (tabOf P z).z.nE = L.hab := by
    show L.len - 4 = L.hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hlen : L.len = (tabOf P z).z.nE + 4 := by
    rw [hE]
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
  have hE64 : (tabOf P z).z.nE ≤ 2 ^ 64 := hz.nE
  have hfa : L.fa < L.fb := by simp only [_root_.Flock.Zk.PadLayout.fb]; omega
  have hfb : L.fb < L.hab := Composed.ZerocheckMasked.fb_lt_hab L
  have htx : L.tx = L.hab + 1 := rfl
  have hty : L.ty = L.hab + 2 := rfl
  have htw : L.tw = L.hab + 3 := rfl
  have hhs := FlockComplete.padsOf_size T j.val r.val L
  have hpH : (FlockComplete.padsOf T j.val r.val L).padH.size = _root_.Flock.Zk.K_PAD := by
    simp [FlockComplete.padsOf]
  have hms : (FlockComplete.padsOf T j.val r.val L).mu.size = L.len := by simp [FlockComplete.padsOf]
  have hpM : (FlockComplete.padsOf T j.val r.val L).padMu.size = _root_.Flock.Zk.K_PAD := by
    simp [FlockComplete.padsOf]
  have tH : ∀ k : Fin (2 ^ 64 + 4), fOf (T.h j.val r.val k.val) = (t j).1.2.2.1 r k := fun k => by
    show fOf (fAt 0 (fun r => fAt 0 ((cellAt t j.val).1.2.2.1 r) k.val) r.val) = _
    rw [cellAt_lt t j.isLt, fAt_lt _ _ r.isLt]; exact fAt_lt _ _ k.isLt
  have tM : ∀ k : Fin (2 ^ 64 + 4), fOf (T.mu j.val r.val k.val) = (t j).1.2.2.2.2.2.1 r k := fun k => by
    show fOf (fAt 0 (fun r => fAt 0 ((cellAt t j.val).1.2.2.2.2.2.1 r) k.val) r.val) = _
    rw [cellAt_lt t j.isLt, fAt_lt _ _ r.isLt]; exact fAt_lt _ _ k.isLt
  have tPH : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padH j.val r.val k.val) = (t j).1.2.2.2.1 r k :=
    fun k => by
      show fOf (fAt 0 (fun r => fAt 0 ((cellAt t j.val).1.2.2.2.1 r) k.val) r.val) = _
      rw [cellAt_lt t j.isLt, fAt_lt _ _ r.isLt]; exact fAt_lt _ _ k.isLt
  have tPM : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padMu j.val r.val k.val) = (t j).1.2.2.2.2.1 r k :=
    fun k => by
      show fOf (fAt 0 (fun r => fAt 0 ((cellAt t j.val).1.2.2.2.2.1 r) k.val) r.val) = _
      rw [cellAt_lt t j.isLt, fAt_lt _ _ r.isLt]; exact fAt_lt _ _ k.isLt
  have hsz : (pd.h ++ pd.padH).size = (tabOf P z).z.nE + 4 + (tabOf P z).z.nPad := by
    rw [Array.size_append, hhs, hpH, hlen]; rfl
  have hszm : (pd.mu ++ pd.padMu).size = (tabOf P z).z.nE + 4 + (tabOf P z).z.nPad := by
    rw [Array.size_append, hms, hpM, hlen]; rfl
  have hget0 : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → pd.h[k]! = T.h j.val r.val k :=
    fun k hk h1 h2 => FlockComplete.padsOf_get T _ _ L k hk h1 h2
  have hget : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → (pd.h ++ pd.padH)[k]! = T.h j.val r.val k :=
    fun k hk h1 h2 => by rw [FlockComplete.get_append_left _ _ (by rw [hhs]; exact hk), hget0 k hk h1 h2]
  have hfaE : L.fa < (tabOf P z).z.nE := by omega
  have hfbE : L.fb < (tabOf P z).z.nE := by omega
  have hEv : ∀ b : Fin 2, (hEmb hz (.inr b)).val = L.hab + 1 + b.val := fun b => by
    show (tabOf P z).z.nE + 1 + b.val = _
    rw [hE]
  have hf : ∀ i : ZK.PadIdx (tabOf P z).z.nE, fOf (pd.h ++ pd.padH)[Composed.padIdx i]! =
      Composed.padH (nE := (tabOf P z).z.nE) ⟨L.fa, hfaE⟩ ⟨L.fb, hfbE⟩ (B.2.2.1 r) i := by
    rintro (k | i)
    · have hk := k.isLt
      show fOf (pd.h ++ pd.padH)[k.val]! = (t j).1.2.2.1 r (hEmb hz (.inl k))
      rw [hget k.val (by omega) (by omega) (by omega)]
      exact tH (hEmb hz (.inl k))
    · fin_cases i
      · show fOf (pd.h ++ pd.padH)[(tabOf P z).z.nE + 1]! = (t j).1.2.2.1 r (hEmb hz (.inr 0))
        rw [hget ((tabOf P z).z.nE + 1) (by omega) (by omega) (by omega), ← tH, hEv, hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabOf P z).z.nE + 2]! = (t j).1.2.2.1 r (hEmb hz (.inr 1))
        rw [hget ((tabOf P z).z.nE + 2) (by omega) (by omega) (by omega), ← tH, hEv, hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabOf P z).z.nE + 0]! =
          (t j).1.2.2.1 r (hEmb hz (.inl ⟨L.fa, hfaE⟩)) *
            (t j).1.2.2.1 r (hEmb hz (.inl ⟨L.fb, hfbE⟩))
        rw [FlockComplete.get_append_left _ _ (by rw [hhs]; omega), show (tabOf P z).z.nE + 0 = L.hab by omega,
          FlockComplete.padsOf_hab, hget0 L.fa (by omega) (by omega) (by omega),
          hget0 L.fb (by omega) (by omega) (by omega), fOf_mul, tH ⟨L.fa, by omega⟩, tH ⟨L.fb, by omega⟩]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabOf P z).z.nE + 3]! =
          (t j).1.2.2.1 r (hEmb hz (.inr 0)) * (t j).1.2.2.1 r (hEmb hz (.inr 1))
        rw [FlockComplete.get_append_left _ _ (by rw [hhs]; omega), show (tabOf P z).z.nE + 3 = L.tw by omega,
          FlockComplete.padsOf_tw, hget0 L.tx (by omega) (by omega) (by omega),
          hget0 L.ty (by omega) (by omega) (by omega), fOf_mul, ← tH, ← tH, hEv, hEv]
        rfl
  have hfm : ∀ i : ZK.PadIdx (tabOf P z).z.nE, fOf (pd.mu ++ pd.padMu)[Composed.padIdx i]! = B.2.2.2.2.2.1 r i := by
    intro i
    have hi := Composed.padIdx_lt i
    rw [FlockComplete.get_append_left _ _ (by rw [hms]; omega),
      show pd.mu[Composed.padIdx i]! = T.mu j.val r.val (Composed.padIdx i) from Composed.Zerocheck.get_map_range _ (by omega)]
    exact tM (padEmb' hz i)
  have hg : ∀ k : Fin (tabOf P z).z.nPad, fOf (pd.h ++ pd.padH)[(tabOf P z).z.nE + 4 + k.val]! = B.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabOf P z).z.nE + 4 + k.val = pd.h.size + k.val by rw [hhs, hlen],
      FlockComplete.get_append_right _ _ (by rw [hpH]; exact hk),
      show pd.padH[k.val]! = T.padH j.val r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPH ⟨k.val, hk⟩
  have hgm : ∀ k : Fin (tabOf P z).z.nPad,
      fOf (pd.mu ++ pd.padMu)[(tabOf P z).z.nE + 4 + k.val]! = B.2.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabOf P z).z.nE + 4 + k.val = pd.mu.size + k.val by rw [hms, hlen],
      FlockComplete.get_append_right _ _ (by rw [hpM]; exact hk),
      show pd.padMu[k.val]! = T.padMu j.val r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPM ⟨k.val, hk⟩
  exact ⟨hlen, hsz, hszm, hf, hfm, hg, hgm⟩

/-- **A `--zk` table's rep `r` pads column and salt at tree position `p`**, read from cell `j`: the codes of `h ‖ pad_h`
and `μ ‖ pad_μ` at `X = p + 1` and the tape's pads salt `p` fitted to 192 bytes (`exeOf_pads`' leaf's parts), at every
coin vector. -/
theorem padsColumn_any (P : Composed.LigProver) {st : _root_.Flock.Stmt} (z : ZkHidden.ZkTab st)
    (t : Fin Claims.Flock.zkTableCap → ExeCell) (μ : ℕ → ℕ → _root_.Flock.F128) (j : Fin Claims.Flock.zkTableCap)
    (c : Composed.CoinsZK (tabOf P z).Rest)
    (w : Model.Witness (tabOf P z).S.m) (r : Fin 2)
    (p : Fin ((tabOf P z).z.nQ + (tabOf P z).z.nPU)) :
    (((tabOf P z).T c).colPAt w (cellRead P z (t j)).1 r p).1 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).h ++
          (FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).padH) p.val) ∧
      (((tabOf P z).T c).colPAt w (cellRead P z (t j)).1 r p).2 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).mu ++
          (FlockComplete.padsOf { exeTape t with mask := μ } j.val r.val
            (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)).padMu) p.val) ∧
      ZkView.saltBytes ((cellRead P z (t j)).2.1 (.inr (.inl (r, p)))) =
        FlockComplete.fitBytes 192 (({ exeTape t with mask := μ } : FlockComplete.TapeZk).innerSalt j.val r.val p.val) := by
  obtain ⟨hlen, hsz, hszm, hf, hfm, hg, hgm⟩ := pads_any P z t μ j r
  have hz := fits_zkTab P z
  have hpl : Composed.padLenOf z.table st = (tabOf P z).z.nE + 4 := hlen
  set T : FlockComplete.TapeZk := { exeTape t with mask := μ } with hT
  set L := _root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0 with hLy
  set B : ZkView.Base (tabOf P z).z (tabOf P z).Hi := (cellRead P z (t j)).1 with hB
  set pd := FlockComplete.padsOf T j.val r.val L with hpd
  have h1 : (((tabOf P z).T c).colPAt w B r p).1 =
      fOf (_root_.Flock.Zk.codeAt (pd.h ++ pd.padH) p.val) := by
    rw [colPAt_any, ZkExec.fOf_codeAt _ p.val _ hsz]
    exact Composed.sum_padCode hpl (pd.h ++ pd.padH) (ZkLink.innerPt p.val) _ _ hf hg
  have h2 : (((tabOf P z).T c).colPAt w B r p).2 =
      fOf (_root_.Flock.Zk.codeAt (pd.mu ++ pd.padMu) p.val) := by
    rw [colPAt_any, ZkExec.fOf_codeAt _ p.val _ hszm]
    exact Composed.sum_padCode hpl (pd.mu ++ pd.padMu) (ZkLink.innerPt p.val) _ _ hfm hgm
  have hp : p.val < _root_.Flock.Zk.Q + 2 ^ 64 := by
    have h1 := p.isLt
    have h2 : (tabOf P z).z.nQ ≤ _root_.Flock.Zk.Q := hz.nQ
    have h3 : (tabOf P z).z.nPU ≤ 2 ^ 64 := hz.nPU
    omega
  have hs : ZkView.saltBytes ((cellRead P z (t j)).2.1 (.inr (.inl (r, p)))) =
      FlockComplete.fitBytes 192 (T.innerSalt j.val r.val p.val) := by
    show ZkView.saltBytes ((t j).2.1.2.1 r (Fin.castLE (Nat.add_le_add hz.nQ hz.nPU) p)) =
      FlockComplete.fitBytes 192 (fAt ByteArray.empty (fun r => fAt ByteArray.empty
        (fun p => ZkView.saltBytes ((cellAt t j.val).2.1.2.1 r p)) p.val) r.val)
    rw [cellAt_lt t j.isLt, fAt_lt _ _ r.isLt, fitBytes_of_size (by rw [fAt_lt _ _ hp]; exact saltBytes_size _),
      fAt_lt _ _ hp]
    rfl
  exact ⟨h1, h2, hs⟩

/-- **Table `j`'s rep `r` pads column and salt at tree position `p`** at the executable's layout: the codes of
`h ‖ pad_h` and `μ ‖ pad_μ` at `X = p + 1` and the tape's pads salt `p` fitted to 192 bytes (`exeOf_pads`' leaf's
parts), at every coin vector. -/
theorem colPAt_exe (P : Composed.LigProver) {x : Msg} (w : Claims.Flock.Wit)
    (t : Fin Claims.Flock.zkTableCap → ExeCell) (cz : ∀ j, Composed.CoinsZK (tabC P x j).Rest) (j : Fin (jOf x))
    (r : Fin 2) (p : Fin ((tabC P x j).z.nQ + (tabC P x j).z.nPU)) :
    (((tabC P x j).T (cz j)).colPAt (wtOf P x w j) (((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).1 j)
        r p).1 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t)
            j.val r.val (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).h ++
          (FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val r.val
            (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).padH) p.val) ∧
      (((tabC P x j).T (cz j)).colPAt (wtOf P x w j) (((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).1 j)
        r p).2 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t)
            j.val r.val (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).mu ++
          (FlockComplete.padsOf ((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t) j.val r.val
            (_root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0)).padMu) p.val) ∧
      ZkView.saltBytes (((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tape x t).2.1 ⟨j, .inr (.inl (r, p))⟩) =
        FlockComplete.fitBytes 192 (((TapePlan.ofLayout (TapeLayout.exe P) exeTape).tapeZk t).innerSalt j.val r.val
          p.val) :=
  padsColumn_any P (zkTab x j) t _ (Fin.castLE (jOf_le_cap x) j) (cz j) (wtOf P x w j) r p

/-- `atP` at an opened position's tree position is its value. -/
theorem atP_sP (P : Composed.LigProver) (x : Msg) (cz : ∀ j, Composed.CoinsZK (tabC P x j).Rest) (j : Fin (jOf x))
    (r : Fin 2) {α : Type} (d : α) (f : Fin (tabC P x j).z.nQ → α) (a : Fin (tabC P x j).z.nQ) :
    atP P x cz j r d f (((tabC P x j).T (cz j)).sP r (.inl a)).val = f a := by
  unfold atP
  simp only [Fin.isLt, ↓reduceDIte, Fin.eta, Equiv.symm_apply_apply]

/-- **The views' pads columns and salt at an opened position are the session's pads'**: at the tree position of opened
position `a`, table `i`'s rep `r` source from the views reads the codes of `h ‖ pad_h` and `μ ‖ pad_μ` and the tape's
pads salt fitted to 192 bytes (`colPAt_exe`). -/
theorem srcV_pads (x : Msg) (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape) {i r : ℕ}
    (hi : i < jOf x) (hr : r < 2) (a : Fin (tabC PE x ⟨i, hi⟩).z.nQ) :
    ((srcV x c w τ i).rep r).ch (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a)).val =
        _root_.Flock.Zk.codeAt ((FlockComplete.padsOf (UE.tapeZk τ) i r
            (_root_.Flock.Zk.PadLayout.new (stAt x ⟨i, hi⟩).m (stAt x ⟨i, hi⟩).c.kLog (zkTab x ⟨i, hi⟩).sch.k0)).h ++
          (FlockComplete.padsOf (UE.tapeZk τ) i r
            (_root_.Flock.Zk.PadLayout.new (stAt x ⟨i, hi⟩).m (stAt x ⟨i, hi⟩).c.kLog (zkTab x ⟨i, hi⟩).sch.k0)).padH)
          (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a)).val ∧
      ((srcV x c w τ i).rep r).cm (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a)).val =
        _root_.Flock.Zk.codeAt ((FlockComplete.padsOf (UE.tapeZk τ) i r
            (_root_.Flock.Zk.PadLayout.new (stAt x ⟨i, hi⟩).m (stAt x ⟨i, hi⟩).c.kLog (zkTab x ⟨i, hi⟩).sch.k0)).mu ++
          (FlockComplete.padsOf (UE.tapeZk τ) i r
            (_root_.Flock.Zk.PadLayout.new (stAt x ⟨i, hi⟩).m (stAt x ⟨i, hi⟩).c.kLog (zkTab x ⟨i, hi⟩).sch.k0)).padMu)
          (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a)).val ∧
      ((srcV x c w τ i).rep r).padSalt (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a)).val =
        FlockComplete.fitBytes 192 ((UE.tapeZk τ).innerSalt i r
          (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a)).val) := by
  obtain ⟨h1, h2, h3⟩ := colPAt_exe PE w τ (czExe PE x c) ⟨i, hi⟩ ⟨r, hr⟩
    (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a))
  have e : (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).colPAt (wtOf PE x w ⟨i, hi⟩) ((UE.tape x τ).1 ⟨i, hi⟩)
      ⟨r, hr⟩ (((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a))) =
      ((viewsE x c w τ ⟨i, hi⟩).ch ⟨r, hr⟩ a, (viewsE x c w τ ⟨i, hi⟩).cm ⟨r, hr⟩ a) := by
    unfold ZkView.Coined.colPAt
    simp only [Equiv.symm_apply_apply]
    rfl
  rw [e] at h1 h2
  have es : (viewsE x c w τ ⟨i, hi⟩).saltsP ⟨r, hr⟩ a = (UE.tape x τ).2.1
      ⟨⟨i, hi⟩, .inr (.inl (⟨r, hr⟩, ((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩ (.inl a)))⟩ := by
    set_option maxRecDepth 8000 in rfl
  rw [← es] at h3
  show ((tabSrcView PE x (czExe PE x c) (viewsE x c w τ) i).rep r).ch _ = _ ∧
    ((tabSrcView PE x (czExe PE x c) (viewsE x c w τ) i).rep r).cm _ = _ ∧
    ((tabSrcView PE x (czExe PE x c) (viewsE x c w τ) i).rep r).padSalt _ = _
  unfold tabSrcView
  rw [dite_eq_left hi]
  dsimp only
  rw [dite_eq_left hr]
  dsimp only
  rw [atP_sP, atP_sP, atP_sP]
  refine ⟨?_, ?_, ?_⟩
  · exact congrArg FlockLevel3.GF128.val h1
  · exact congrArg FlockLevel3.GF128.val h2
  · exact h3

/-- **A queried position below `L` is opened**: where at most `t` positions are queried, `padPos` places each queried
position below `L` at some index below `t`, since it lists them first. -/
theorem padPos_of_mem {L t : ℕ} {qs : List ℕ} (hl : qs.length ≤ t) {q : ℕ} (hq : q ∈ qs) (hqL : q < L) :
    ∃ a : Fin t, Composed.padPos L t qs a = q :=
  FinRep.padPos_mem hl hq hqL

/-- **The pads' opened columns and salts read from the views are the session's** (`FinalRest`'s pads half): in a rep's
context, where the rep read from the views and the session's rep both return, at one transcript and history and with
proofs equal up to `eraseZ`, the pads' opened columns and salts agree. -/
theorem repOpenRest_pads : ∀ x w τ c spec i hi r cm0 extras ic l, RepCtx x w τ c spec i hi r cm0 extras ic l →
    ∀ p q t l', (repVE x w τ c spec i hi r cm0 extras ic).go l = (.ok (p, t), l') →
      (repHE x w τ c spec i hi r cm0 extras ic).go l = (.ok (q, t), l') →
      FlockComplete.eraseZ p = FlockComplete.eraseZ q →
        p.inner.opened = q.inner.opened ∧ p.inner.salts = q.inner.salts := by
  intro x w τ c spec i hi r cm0 extras ic l hC p q t l' hp hq _
  have hE := repExact x w τ c spec i hi r cm0 extras ic l hC q t l' hq
  obtain ⟨-, -, -, ⟨s, hsx⟩, hr, -, hic, -, -⟩ := hC
  obtain ⟨hP1, hP2⟩ := FlockComplete.repCut_padsAt (fun k i => slotAt c k i) (refK x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    hp
  obtain ⟨hQ1, hQ2⟩ := FlockComplete.repPZk_padsAt (fun k i => slotAt c k i) (refK x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    _ _ _ _ _ _ _ hq
  have hi' : i < (stsOf x).size := lt_of_jOf ⟨i, hi⟩
  have htab : (FlockDeploy.tabsOf (stsOf x))[i]! = _root_.Flock.Setup.ofCircuit (stAt x ⟨i, hi⟩) := by
    rw [getElem!_pos (FlockDeploy.tabsOf (stsOf x)) i (by simpa [FlockDeploy.tabsOf] using hi')]
    simp [FlockDeploy.tabsOf, stAt]
  have hlay : finLayE x i hi =
      _root_.Flock.Zk.PadLayout.new (stAt x ⟨i, hi⟩).m (stAt x ⟨i, hi⟩).c.kLog (zkTab x ⟨i, hi⟩).sch.k0 := by
    unfold finLayE
    rw [htab]
    rfl
  have hst : (stsOf x)[(2 * i + r) / 2]! = stAt x ⟨i, hi⟩ := by
    rw [show (2 * i + r) / 2 = i by omega]
    exact getElem!_pos (stsOf x) i hi'
  have hz : _root_.Flock.Zk.schedule (stsOf x)[(2 * i + r) / 2]!.wideLeaf (stsOf x)[(2 * i + r) / 2]!.m =
      .ok ((zkTab x ⟨i, hi⟩).sch, (zkTab x ⟨i, hi⟩).tPad) := by
    rw [hst]
    exact (zkTab x ⟨i, hi⟩).hz
  have hk6 : 6 ≤ (stsOf x)[(2 * i + r) / 2]!.c.kLog := by
    rw [hst]
    exact (zkTab x ⟨i, hi⟩).wf.1.hk6
  have hrr : FlockDeploy.repRounds true spec (stsOf x)[(2 * i + r) / 2]! =
      FlockComplete.piopRoundsZk spec (stsOf x)[(2 * i + r) / 2]! +
        ((zkTab x ⟨i, hi⟩).sch.k0 + 7 + 11 * ((zkTab x ⟨i, hi⟩).sch.levels.size - 1)) + 4 := by
    unfold FlockDeploy.repRounds FlockComplete.piopRoundsZk
    simp only [↓reduceIte, hz]
    omega
  have hslot : l'.size - 1 = repSlot x (2 * i + r) (innerOff 3) := by
    rw [hE, repBase_eq hsx, FlockComplete.ZkTables.repStart_succ, hrr, repSlot_eq hsx hz]
    unfold innerOff
    omega
  have hpdH : ((FlockComplete.padsOf (UE.tapeZk τ) i r (finLayE x i hi)).h ++
      (FlockComplete.padsOf (UE.tapeZk τ) i r (finLayE x i hi)).padH).size =
        (finLayE x i hi).len + _root_.Flock.Zk.K_PAD := by
    rw [Array.size_append, FlockComplete.padsOf_size]
    simp [FlockComplete.padsOf]
  obtain ⟨hch, hcm⟩ := FlockComplete.Replay.innerCommitP_rows hic
  have hsl := FlockComplete.innerCommitP_salts hic
  rw [hpdH] at hch hcm hsl
  set N := ((finLayE x i hi).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE
    with hN
  have hfN : (fillP x c w τ i r N ic).ch.size = N := by simp [fillP]
  have hicN : ic.ch.size = N := by rw [hch, Array.size_map, Array.size_range]
  rw [hfN] at hP1 hP2
  rw [hicN] at hQ1 hQ2
  have hb := padN_bounds x ⟨i, hi⟩
  have hNp : Composed.padNOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩) = N := by
    rw [hN, hlay]
    rfl
  have hNpos : 0 < N := by
    rw [← hNp]
    exact lt_of_lt_of_le (by decide) hb.1
  have key : ∀ j ∈ FlockComplete.padQs (fun k i => slotAt c k i) l' N,
      (fillP x c w τ i r N ic).ch[j]! = ic.ch[j]! ∧ (fillP x c w τ i r N ic).cm[j]! = ic.cm[j]! ∧
        (fillP x c w τ i r N ic).salts[j]! = ic.salts[j]! := by
    intro j hj
    simp only [FlockComplete.padQs, Array.map_map, Array.mem_map, Array.mem_range, Function.comp_apply] at hj
    obtain ⟨e, he, hj⟩ := hj
    rw [hslot] at hj
    have hjN : j < N := hj ▸ Nat.mod_lt _ hNpos
    have hjq : j ∈ (Composed.bodyOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩)).padQueries ⟨r, hr⟩
        (czExe PE x c ⟨i, hi⟩).rest := by
      show j ∈ (List.ofFn ((czExe PE x c ⟨i, hi⟩).rest.qP ⟨r, hr⟩)).map
        fun w => w.lo.toNat % Composed.padNOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩)
      rw [hNp]
      exact List.mem_map.2 ⟨_, List.mem_ofFn.2 ⟨⟨e, he⟩, rfl⟩, hj⟩
    have hlen : ((Composed.bodyOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩)).padQueries ⟨r, hr⟩
        (czExe PE x c ⟨i, hi⟩).rest).length ≤ _root_.Flock.Zk.Q := by
      show ((List.ofFn ((czExe PE x c ⟨i, hi⟩).rest.qP ⟨r, hr⟩)).map
        fun w => w.lo.toNat % Composed.padNOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩)).length ≤ _
      simp
    have hL : max (min (Composed.padNOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩)) (2 ^ 63)) _root_.Flock.Zk.Q = N := by
      rw [min_eq_left hb.2, max_eq_left hb.1, hNp]
    obtain ⟨a, ha⟩ := padPos_of_mem (L := max (min (Composed.padNOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩))
      (2 ^ 63)) _root_.Flock.Zk.Q) hlen hjq (by rw [hL]; exact hjN)
    have hsp : ((((tabC PE x ⟨i, hi⟩).T (czExe PE x c ⟨i, hi⟩)).sP ⟨r, hr⟩) (.inl a)).val = j :=
      (Composed.coinedOf_sP_val PE _ _ _ hb.1 hb.2 _ _).trans ha
    obtain ⟨s1, s2, s3⟩ := srcV_pads x c w τ hi hr a
    rw [hsp, ← hlay] at s1 s2
    rw [hsp] at s3
    refine ⟨?_, ?_, ?_⟩
    · show ((Array.range N).map ((srcV x c w τ i).rep r).ch)[j]! = ic.ch[j]!
      rw [FlockSoundness.Refine.getElem!_range_map _ hjN, hch, FlockSoundness.Refine.getElem!_range_map _ hjN, s1]
    · show ((Array.range N).map ((srcV x c w τ i).rep r).cm)[j]! = ic.cm[j]!
      rw [FlockSoundness.Refine.getElem!_range_map _ hjN, hcm, FlockSoundness.Refine.getElem!_range_map _ hjN, s2]
    · show ((Array.range N).map ((srcV x c w τ i).rep r).padSalt)[j]! = ic.salts[j]!
      rw [FlockSoundness.Refine.getElem!_range_map _ hjN, hsl, FlockSoundness.Refine.getElem!_range_map _ hjN, s3]
  rw [hP1, hP2, hQ1, hQ2]
  refine ⟨Array.map_congr_left fun j hj => ?_, Array.map_congr_left fun j hj => (key j hj).2.2⟩
  obtain ⟨h1, h2, -⟩ := key j hj
  rw [h1, h2]

end Claims.ZKMal.Masked
