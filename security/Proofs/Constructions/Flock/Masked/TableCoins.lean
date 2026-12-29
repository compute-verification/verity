import Proofs.Constructions.Flock.Run.Follow
import Proofs.Constructions.Flock.Run.TableCoins
import Proofs.Constructions.Flock.Run.Ops
import Proofs.Constructions.Flock.Masked.Setup
import Proofs.Constructions.Flock.Masked.Complete
import Proofs.Flock.Soundness.Discharge.ZkLink.Inh
import Proofs.Flock.Soundness.Discharge.ZkLink.Sched

/-!
# The coins the masked table game draws

`shapeRepZC`: one masked repetition draws a prefix of `repCoinsZ`, or leaves it after a refused opening, whatever it is
sent. `planAgreesZ`: at every setting `Masked.setting` builds these are the plan's coins, so masked Flock's headlines
take no hypothesis on the plan.
-/

namespace FlockArgument

open Verity Verity.Game FlockSoundness FlockSoundness.Model FlockSoundness.Accounting
open FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]

omit [DecidableEq F] in
/-- A coin of one element is no reading of an entry of two or more. -/
theorem Coding.not_std_one (vec : Coding F) {n : ℕ} (hn : 2 ≤ n) : ∀ e, ¬ vec.Std n F e := by
  rintro e (⟨h1, -, -⟩ | ⟨hC, -⟩)
  · omega
  · have h := Fintype.card_congr (Equiv.cast hC)
    rw [Fintype.card_fun, Fintype.card_fin] at h
    have h2 : Fintype.card F < Fintype.card F ^ n :=
      calc Fintype.card F = Fintype.card F ^ 1 := (pow_one _).symm
        _ < Fintype.card F ^ n := Nat.pow_lt_pow_right Fintype.one_lt_card (by omega)
    exact (ne_of_lt h2) h

/-- Masked Ligerito's coins after its first: `β₀`, the lane rounds, level 0's two `𝕂` coins, then Ligerito's from the
code switch on. -/
def ligTailZ (sch : Schedule) (e : ℕ) : List ℕ :=
  [1] ++ (List.replicate sch.k0 2 ++ (List.replicate e 2 ++
    match sch.levels with
    | lv₀ :: lv₁ :: rest => oodCoins (sch.m - 7 - sch.k0 + 1) ++ (queryCoins lv₀ ++ recursiveCoins (lv₁ :: rest))
    | _ => []))

/-- Masked Ligerito's coins: the out-of-domain point, then `ligTailZ`. -/
def ligeritoCoinsZ (sch : Schedule) (e : ℕ) : List ℕ := (sch.m - 7) :: ligTailZ sch e

/-- The inner proof's coins: `ε`, the `nA + 3` batching coins, `β`, and the `q` queries. -/
def innerCoins (nA q : ℕ) : List ℕ := [1, nA + 3, 1, q]

/-- The coins of one masked repetition, in order: the zerocheck's, the lincheck's, the opening's, masked Ligerito's, and
the inner proof's over a repetition's seven rows. -/
def repCoinsZ (m kLog : ℕ) (sch : Schedule) (claims e q : ℕ) : List ℕ :=
  zerocheckCoins m ++ (lincheckCoins kLog ++ (openingCoins claims ++ (ligeritoCoinsZ sch e ++ innerCoins 7 q)))

noncomputable section

variable (vec : Coding F) {D Sl : Type}

def exactResidualRoundsZK {np : ℕ} (P : PadsA np) : ∀ (n j : ℕ) (req : Fin n → F) (claim : LinF F np),
    Exact vec.Std (List.replicate n 1) (residualRoundsZK P n j req claim)
  | 0, _, _, _ => Exact.pure _
  | n + 1, j, req, claim => by
      simp only [residualRoundsZK]
      refine Exact.cast (L := [] ++ ([1] ++ (List.replicate n 1 ++ []))) (by simp [List.replicate_succ]) ?_
      refine Exact.bind (Exact.recv _) fun g => Exact.bind (Exact.draw vec.one vec.std_one) fun ρ =>
        Exact.bind (exactResidualRoundsZK P n _ _ _) fun x => ?_
      exact Exact.pure _

def exactLincheckRoundsZK {np : ℕ} (P : PadsA np) : ∀ (n j : ℕ) (claim : LinF F np),
    Exact vec.Std (List.replicate n 1) (lincheckRoundsZK P n j claim)
  | 0, _, _ => Exact.pure _
  | n + 1, j, claim => by
      simp only [lincheckRoundsZK]
      refine Exact.cast (L := [] ++ ([1] ++ (List.replicate n 1 ++ []))) (by simp [List.replicate_succ]) ?_
      refine Exact.bind (Exact.recv _) fun q => Exact.bind (Exact.draw vec.one vec.std_one) fun t =>
        Exact.bind (exactLincheckRoundsZK P n _ _) fun x => ?_
      exact Exact.pure _

def exactZerocheckZK (A : Arith F K) (m : ℕ) {np : ℕ} (P : PadsA np) (tr : Triple np) :
    Exact vec.Std (zerocheckCoins m) (zerocheckZK A m P tr) := by
  unfold zerocheckZK zerocheckCoins
  refine Exact.bind (Exact.draw (vec.at 6) (vec.std_at 6)) fun _ =>
    Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun rs =>
    Exact.bind (Exact.recv _) fun msg => Exact.bind (Exact.draw vec.one vec.std_one) fun z =>
      Exact.bind (exactResidualRoundsZK vec P _ _ _ _) fun x => Exact.bind (Exact.recv _) fun v => ?_
  exact Exact.pure _

def exactLincheckZK (A : Arith F K) (S : Statement) {np : ℕ} (P : PadsA np) (zc : ZcZK F np S.m) :
    Exact vec.Std (lincheckCoins S.kLog) (lincheckZK A S P zc) := by
  unfold lincheckZK lincheckCoins
  refine Exact.bind (Exact.draw vec.one vec.std_one) fun α => Exact.bind (Exact.draw vec.one vec.std_one) fun β =>
    Exact.bind (exactLincheckRoundsZK vec P _ _ _) fun x => Exact.bind (Exact.recv _) fun zPartial =>
      Exact.bind (Exact.draw vec.one vec.std_one) fun r' => ?_
  exact Exact.pure _

def exactOpStep {m : ℕ} (c : Claim F m) : Exact vec.Std [7] (opStep c) :=
  Exact.bind (L₁ := []) (Exact.recv _) fun _ =>
    Exact.bind (L₁ := [7]) (Exact.draw (vec.at 7) (vec.std_at 7)) fun _ => Exact.pure _

def exactOpeningZK (A : Arith F K) {m : ℕ} (hm : 7 ≤ m) (a c : Claim F m) (extra : List (Claim F m)) :
    Exact vec.Std (openingCoins (extra.length + 2)) (openingZK A hm a c extra) := by
  unfold openingZK openingCoins
  exact Exact.cast (by simp [List.replicate_succ])
    (Exact.bind (exactOpStep vec a) fun _ => Exact.bind (exactOpStep vec c) fun _ =>
      Exact.bind (exactMapMLoop vec _ (exactOpStep vec) extra []) fun _ =>
        Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun _ => Exact.pure _)

def exactSampleKs (A : Arith F K) : ∀ e : ℕ, Exact vec.Std (List.replicate e 2) (sampleKs A e)
  | 0 => Exact.pure _
  | e + 1 => by
      simp only [sampleKs, drawK]
      exact Exact.cast (by simp [List.replicate_succ])
        (Exact.bind (Exact.bind (Exact.draw (vec.at 2) (vec.std_at 2)) fun _ => Exact.pure _) fun _ =>
          Exact.bind (exactSampleKs A e) fun _ => Exact.pure _)

def exactFoldRoundsZK (A : Arith F K) {np e : ℕ} (P : Pads0 np e) :
    ∀ (k j : ℕ) (s : LinK K np) (q : QuadL K np), Exact vec.Std (List.replicate k 2) (foldRoundsZK A P k j s q)
  | 0, _, _, _ => Exact.pure _
  | 1, _, _, _ => by
      simp only [foldRoundsZK, drawK]
      exact Exact.cast (by simp)
        (Exact.bind (Exact.bind (Exact.draw (vec.at 2) (vec.std_at 2)) fun _ => Exact.pure _) fun _ => Exact.pure _)
  | k + 2, j, _, q => by
      simp only [foldRoundsZK, drawK]
      exact Exact.cast (by simp [List.replicate_succ])
        (Exact.bind (Exact.bind (Exact.draw (vec.at 2) (vec.std_at 2)) fun _ => Exact.pure _) fun _ =>
          Exact.bind (Exact.recv _) fun _ => Exact.bind (exactFoldRoundsZK A P (k + 1) (j + 1) _ _) fun _ =>
            Exact.pure _)

def exactQueryAndBatchPadC (A : Arith F K) (r : ℕ) (lv : Level) (col : List F → ℕ → K) (start : ℕ)
    (st : LigStateC F K D) : Exact vec.Std (queryCoins lv) (queryAndBatchPadC A r lv col start st) := by
  unfold queryAndBatchPadC queryCoins
  exact Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun _ =>
    Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun _ =>
      Exact.cast (L := [] ++ ([1] ++ [])) rfl
        (Exact.bind (Exact.recv _) fun _ => Exact.bind (Exact.draw vec.one vec.std_one) fun _ => Exact.pure _)

/-- Masked Ligerito draws `ligeritoCoinsZ` at a schedule of two levels or more. -/
def exactLigeritoPadZC (A : Arith F K) {np e : ℕ} (P : Pads0 np e) (sch : Schedule) (t : ℕ) (c₀ : F) (r : ℕ)
    (T : F) (b : ℕ → F) (h2 : 2 ≤ sch.levels.length) :
    Exact vec.Std (ligeritoCoinsZ sch e) (ligeritoPadZC (D := D) A P sch t c₀ r T b) := by
  unfold ligeritoPadZC ligeritoCoinsZ ligTailZ
  cases hl : sch.levels with
  | nil => simp [hl] at h2
  | cons lv₀ rest =>
    cases rest with
    | nil => simp [hl] at h2
    | cons lv₁ rest' =>
      simp only [ligTailC]
      exact Exact.cast (by simp)
        (Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun _ => Exact.bind (Exact.recv _) fun _ =>
          Exact.bind (Exact.draw vec.one vec.std_one) fun _ => Exact.bind (Exact.recv _) fun _ =>
          Exact.bind (exactFoldRoundsZK vec A P _ _ _ _) fun _ => Exact.bind (Exact.recv _) fun _ =>
          Exact.bind (exactSampleKs vec A _) fun _ => Exact.bind (Exact.recv _) fun _ =>
          Exact.bind (Exact.recv _) fun _ =>
          Exact.bind (Exact.bind (Exact.recv _) fun _ => Exact.bind (Exact.recv _) fun _ =>
            Exact.bind (exactTwoOodC vec A _ _ _ _) fun _ =>
            Exact.bind (exactQueryAndBatchPadC vec A _ _ _ _ _) fun _ =>
              exactRecursiveRoundsC vec A _ _ _ _ _ _ _) fun _ => Exact.pure _)

def exactInnerGameC (H : List UInt8 → D) (Ep : Merkle.Enc (F × F) D) (Lp : Merkle.Leaf (F × F) Sl D H)
    (Lτ : Merkle.Leaf F Sl D H) {N : ℕ} (dom : Fin N ↪ F) (s nP q : ℕ) (pos : F → Fin N) {nA : ℕ}
    (rows : Fin nA → Lin F s) (tr : Triple s) (root : D) :
    Exact vec.Std (innerCoins nA q) (innerGameC H Ep Lp Lτ dom s nP q pos rows tr root) := by
  unfold innerGameC innerCoins
  exact Exact.cast (by simp)
    (Exact.bind (Exact.draw vec.one vec.std_one) fun _ => Exact.bind (Exact.recv _) fun _ =>
      Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun _ => Exact.bind (Exact.recv _) fun _ =>
      Exact.bind (Exact.draw vec.one vec.std_one) fun _ => Exact.bind (Exact.recv _) fun _ =>
      Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun _ => Exact.pure _)

variable [Nonempty D] {mPts : ℕ}

/-- One masked repetition draws a prefix of `repCoinsZ` or, after a refused opening, leaves it at Ligerito's first coin
and draws the inner proof's alone, whatever it is sent. -/
def shapeRepZC (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (r : ℕ) (extra : List (Claim F T.S.m)) :
    Shape vec.Std (repCoinsZ T.S.m T.S.kLog T.sch (extra.length + 2) T.e T.q) (repZC A Hs T r extra) := by
  have h2 : 2 ≤ T.sch.levels.length := T.hshape.1
  have hm2 : 2 ≤ T.sch.m - 7 := by have := T.hm; have := T.hmsch; omega
  unfold repZC repMaskedZC restZC repCoinsZ
  simp only [Verity.Game.map, bind_eq, pure_eq, Verity.Game.bind_assoc, Verity.Game.bind_ret]
  refine Shape.bind (L₁ := []) (Exact.recv _) fun root => ?_
  refine Shape.bind (exactZerocheckZK vec A T.S.m T.padsA T.tr) fun o => ?_
  refine Shape.bind (exactLincheckZK vec A T.S T.padsA o.1) fun o' => ?_
  refine Shape.bind (exactOpeningZK vec A _ _ _ extra) fun op => ?_
  obtain ⟨_ | op, ca, cc⟩ := op
  · simp only [Verity.Game.bind_ret]
    refine Shape.skip (Coding.not_std_one vec hm2) ?_
    exact Play.lefts (ligTailZ T.sch T.e)
      (Exact.play _ (Exact.cast (List.append_nil _) (Exact.bind (exactInnerGameC vec _ _ _ _ _ _ _ _ _ _ _ _)
        fun _ => Exact.pure _)) (FlockSoundness.Game.AllInh.bind (fun _ => .ret _) (allInh_innerGameC _ _ _ _ _ _ _ _ _ _ _ _)))
  · simp only [Verity.Game.bind_assoc, Verity.Game.bind_ret]
    refine Shape.bind (exactLigeritoPadZC vec A T.pads T.sch T.t T.c₀ r op.T op.b h2) fun lv => ?_
    refine Shape.bind (L₁ := []) (Exact.recv _) fun fc => ?_
    exact Shape.cast (List.append_nil _) (Exact.shape []
      (Exact.cast (List.append_nil _) (Exact.bind (exactInnerGameC vec _ _ _ _ _ _ _ _ _ _ _ _) fun _ => Exact.pure _)))

end

namespace Masked

open Verity.Flock.Argument FlockSoundness.Refine FlockSoundness.Discharge.ZkHidden

local notation "𝔽" => FlockLevel3.GF128

/-- `planZk` is the masked game's coins at every `--zk` schedule, statement and claim count. -/
theorem planZk_eq {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {tPad claims : ℕ}
    (hz : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad)) :
    planZk t sch claims = repCoinsZ t.m t.c.kLog (schedOf sch) claims 2 _root_.Flock.Zk.Q := by
  have hlig := of_schedules (fun sch => ligeritoCoinsZ (schedOf sch) 2 =
    (_root_.Flock.ZkServer.Session.ligeritoCoins sch).toList) (by decide +kernel) hz
  simp only [planZk, tailCoins, repCoinsZ, hlig, zerocheckCoins, lincheckCoins, openingCoins, innerCoins,
    _root_.Flock.ZkServer.Session.replayCoins, _root_.Flock.ZkServer.Session.INNER_CONS, Array.toList_append,
    Array.toList_replicate, List.append_assoc, List.nil_append, List.append_nil, List.cons_append]

variable {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}

open FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec in
/-- Every masked repetition draws the plan's coins at a setting `Masked.setting` builds. -/
theorem planAgreesZ {n : ℕ} (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) {t : _root_.Flock.Stmt}
    (hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t))
    (y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample))
    (hy : y.x.st = t) (hS : ∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)) :
    Plan.PlanAgreesZ s y.table := by
  intro pts r
  have hz := y.hz
  rw [hy] at hz
  obtain ⟨sch, tPad, hz', -, -, hplan⟩ := plan_of_setting h hsu
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj (hz.symm.trans hz'))
  rw [planZk_eq hz] at hplan
  have hspec := (masked_setupHidden hT hc hsu).2.1
  obtain ⟨hwf, hS⟩ := hS
  refine ⟨Shape.cast ?_ (shapeRepZC (recordWire s.spec.mPts).coins execArith hs512 y.table r.val
    (extraClaims y.table.S y.table.ptLocal s.spec.mPts pts))⟩
  have hpt : s.spec.points = 2 := by rw [hspec]; rfl
  rw [hplan, hpt, extraClaims_length, hS]
  simp only [stmtOf, regionsOf, List.length_map, Array.length_toList]
  congr 1
  omega

end Masked

end FlockArgument
