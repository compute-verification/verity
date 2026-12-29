module

public import Proofs.Flock.Claims.ZK.FinExe
public import Proofs.Flock.Claims.ZK.HiSalts
public import Proofs.Flock.Claims.ZK.Round1Root
public import Proofs.Flock.Claims.ZK.SimInner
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

/-- **Two inner proofs that open two commitments at one last history open the same columns and salts** where the
commitments agree at every queried position. -/
theorem padsAt_congr {coin : ℕ → ℕ → F128} {ic ic' : InnerCommit} {ip ip' : Zk.InnerProof} {l : Array Hash.Msg}
    (hs : ic.ch.size = ic'.ch.size)
    (h : ∀ q ∈ padQs coin l ic.ch.size, ic.ch[q]! = ic'.ch[q]! ∧ ic.cm[q]! = ic'.cm[q]! ∧ ic.salts[q]! = ic'.salts[q]!)
    (hC : PadsAt coin ic ip l) (hP : PadsAt coin ic' ip' l) : ip.opened = ip'.opened ∧ ip.salts = ip'.salts := by
  obtain ⟨hC1, hC2⟩ := hC
  obtain ⟨hP1, hP2⟩ := hP
  rw [← hs] at hP1 hP2
  rw [hC1, hC2, hP1, hP2]
  refine ⟨Array.map_congr_left fun q hq => ?_, Array.map_congr_left fun q hq => (h q hq).2.2⟩
  obtain ⟨h1, h2, -⟩ := h q hq
  rw [h1, h2]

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

/-- **A rep's queried pads positions are opened positions**, at any `--zk` table and coins: query `e` is some opened
position's tree position. -/
theorem padQ_opened_any (P : Composed.LigProver) {st : _root_.Flock.Stmt} (z : ZkHidden.ZkTab st)
    (cz : Composed.CoinsZK (tabOf P z).Rest) (r : Fin 2) (e : Fin _root_.Flock.Zk.Q) :
    ∃ a : Fin (tabOf P z).z.nQ, (((tabOf P z).T cz).sP r (.inl a)).val =
      ((cz.rest : Composed.RestOf z.table st).qP r e).lo.toNat % Composed.padNOf z.table st := by
  have hb := padN_bounds_any z
  have hL : max (min (Composed.padNOf z.table st) (2 ^ 63)) _root_.Flock.Zk.Q = Composed.padNOf z.table st := by
    rw [min_eq_left hb.2, max_eq_left hb.1]
  obtain ⟨a, ha⟩ := FinRep.padPos_mem (t := _root_.Flock.Zk.Q)
    (L := max (min (Composed.padNOf z.table st) (2 ^ 63)) _root_.Flock.Zk.Q)
    (qs := (Composed.bodyOf z.table st).padQueries r cz.rest)
    (by show ((List.ofFn (cz.rest.qP r)).map fun w => w.lo.toNat % Composed.padNOf z.table st).length ≤ _; simp)
    (List.mem_map.2 ⟨_, List.mem_ofFn.2 ⟨e, rfl⟩, rfl⟩)
    (by rw [hL]; exact Nat.mod_lt _ (lt_of_lt_of_le (by decide) hb.1))
  exact ⟨a, (Composed.coinedOf_sP_val P z.table st cz hb.1 hb.2 r (.inl a)).trans ha⟩

/-- **Two inner proofs of rep `r` that open two pads commitments at the query round open the same columns and salts**,
at any `--zk` table: the commitments' columns and salts are `f`, `f'` over the code's positions and agree at the model's
opened positions, and the round's coins are the table's queries. -/
theorem padsAt_any (P : Composed.LigProver) {st : _root_.Flock.Stmt} (z : ZkHidden.ZkTab st)
    (cz : Composed.CoinsZK (tabOf P z).Rest) (r : Fin 2) {coin : ℕ → ℕ → _root_.Flock.F128}
    {ic ic' : FlockComplete.InnerCommit} {ip ip' : _root_.Flock.Zk.InnerProof} {l : Array Hash.Msg}
    (hq : ∀ e : Fin _root_.Flock.Zk.Q, coin (l.size - 1) e.val = (cz.rest : Composed.RestOf z.table st).qP r e)
    {f f' g g' : ℕ → _root_.Flock.F128} {y y' : ℕ → ByteArray}
    (h1 : ic.ch = (Array.range (Composed.padNOf z.table st)).map f)
    (h2 : ic.cm = (Array.range (Composed.padNOf z.table st)).map g)
    (h3 : ic.salts = (Array.range (Composed.padNOf z.table st)).map y)
    (h1' : ic'.ch = (Array.range (Composed.padNOf z.table st)).map f')
    (h2' : ic'.cm = (Array.range (Composed.padNOf z.table st)).map g')
    (h3' : ic'.salts = (Array.range (Composed.padNOf z.table st)).map y')
    (hs : ∀ a, let q := (((tabOf P z).T cz).sP r (.inl a)).val; f q = f' q ∧ g q = g' q ∧ y q = y' q)
    (hC : FlockComplete.PadsAt coin ic ip l) (hP : FlockComplete.PadsAt coin ic' ip' l) :
    ip.opened = ip'.opened ∧ ip.salts = ip'.salts := by
  have hN : ic.ch.size = Composed.padNOf z.table st := by rw [h1, Array.size_map, Array.size_range]
  refine FlockComplete.padsAt_congr (by rw [h1, h1', Array.size_map, Array.size_map]) (fun q hj => ?_) hC hP
  rw [hN] at hj
  simp only [FlockComplete.padQs, Array.map_map, Array.mem_map, Array.mem_range, Function.comp_apply] at hj
  obtain ⟨e, he, hj⟩ := hj
  obtain ⟨a, ha⟩ := padQ_opened_any P z cz r ⟨e, he⟩
  rw [← hq ⟨e, he⟩, hj] at ha
  have hjN : q < Composed.padNOf z.table st :=
    hj ▸ Nat.mod_lt _ (lt_of_lt_of_le (by decide) (padN_bounds_any z).1)
  obtain ⟨s1, s2, s3⟩ := hs a
  rw [ha] at s1 s2 s3
  rw [h1, h2, h3, h1', h2', h3']
  simp only [FlockSoundness.Refine.getElem!_range_map _ hjN]
  exact ⟨s1, s2, s3⟩

/-- **A view's opened pads columns and salt are the tape's pads'**, at any `--zk` table, coins, and tape `T` of cells: at opened
position `a`'s tree position, the view of the cell's randomness holds the codes of `h ‖ pad_h` and `μ ‖ pad_μ` and the
tape's pads salt fitted to 192 bytes (`padsColumn_any`). -/
theorem viewPads_any (P : Composed.LigProver) {st : _root_.Flock.Stmt} (z : ZkHidden.ZkTab st)
    (t : Fin Claims.Flock.zkTableCap → ExeCell) {T : FlockComplete.TapeZk} {μ : ℕ → ℕ → _root_.Flock.F128}
    (hT : T = { exeTape t with mask := μ }) (j : Fin Claims.Flock.zkTableCap)
    (c : Composed.CoinsZK (tabOf P z).Rest) (w : Model.Witness (tabOf P z).S.m) (r : Fin 2)
    (a : Fin (tabOf P z).z.nQ) :
    let ρ := tabRand ((tabOf P z).T c) (cellRead P z (t j))
    let v := ((tabOf P z).T c).viewExe w ρ.1 ρ.2
    let pd := FlockComplete.padsOf T j.val r.val (_root_.Flock.Zk.PadLayout.new st.m st.c.kLog z.sch.k0)
    let q := (((tabOf P z).T c).sP r (.inl a)).val
    FlockLevel3.GF128.val (v.ch r a) = _root_.Flock.Zk.codeAt (pd.h ++ pd.padH) q ∧
      FlockLevel3.GF128.val (v.cm r a) = _root_.Flock.Zk.codeAt (pd.mu ++ pd.padMu) q ∧
      ZkView.saltBytes (v.saltsP r a) =
        FlockComplete.fitBytes 192 (T.innerSalt j.val r.val q) := by
  subst hT
  intro ρ v pd q
  obtain ⟨h1, h2, h3⟩ := padsColumn_any P z t μ j c w r (((tabOf P z).T c).sP r (.inl a))
  have e : ((tabOf P z).T c).colPAt w (cellRead P z (t j)).1 r (((tabOf P z).T c).sP r (.inl a)) =
      (v.ch r a, v.cm r a) := by
    unfold ZkView.Coined.colPAt
    simp only [Equiv.symm_apply_apply]
    rfl
  rw [e] at h1 h2
  have es : v.saltsP r a = (cellRead P z (t j)).2.1 (.inr (.inl (r, ((tabOf P z).T c).sP r (.inl a)))) := by
    set_option maxRecDepth 8000 in rfl
  rw [← es] at h3
  exact ⟨congrArg FlockLevel3.GF128.val h1, congrArg FlockLevel3.GF128.val h2, h3⟩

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
  show ((tabSrcView PE x (czExe PE x c) (viewsE x c w τ) i).rep r).ch _ = _ ∧
    ((tabSrcView PE x (czExe PE x c) (viewsE x c w τ) i).rep r).cm _ = _ ∧
    ((tabSrcView PE x (czExe PE x c) (viewsE x c w τ) i).rep r).padSalt _ = _
  unfold tabSrcView
  rw [dite_eq_left hi]
  dsimp only
  rw [dite_eq_left hr]
  dsimp only
  rw [atP_sP, atP_sP, atP_sP]
  exact viewPads_any PE (zkTab x ⟨i, hi⟩) τ rfl (Fin.castLE (jOf_le_cap x) ⟨i, hi⟩) (czExe PE x c ⟨i, hi⟩)
    (wtOf PE x w ⟨i, hi⟩) ⟨r, hr⟩ a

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
  have hP := FlockComplete.repCut_padsAt (fun k i => slotAt c k i) (refK x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    hp
  have hQ := FlockComplete.repPZk_padsAt (fun k i => slotAt c k i) (refK x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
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
  have hNp : Composed.padNOf (zkTab x ⟨i, hi⟩).table (stAt x ⟨i, hi⟩) = N := by
    rw [hN, hlay]
    rfl
  rw [← hNp] at hch hcm hsl hP
  refine padsAt_any PE (zkTab x ⟨i, hi⟩) (czExe PE x c ⟨i, hi⟩) ⟨r, hr⟩ (fun e => by rw [hslot]; rfl)
    rfl rfl rfl hch hcm hsl (fun a => ?_) hP hQ
  rw [hlay]
  exact srcV_pads x c w τ hi hr a

end Claims.ZKMal.Masked
