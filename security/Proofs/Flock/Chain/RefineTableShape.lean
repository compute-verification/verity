import Proofs.Flock.Chain.RefineShape
import Definitions.Flock.Compiled
import Flock.RecVStar

/-!
# The coins the table game draws

Each component of one repetition's game draws the same coins whatever it is sent (`Exact`), so the
repetition does (`shapeRepC`), and the table game reads the link points' bits and each repetition's coins
for every strategy (`coinSpaceTableC`). `PlanAgrees` says the executable's round schedule is the game's coin list;
it is decidable, and checked here at one size.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game FlockSoundness FlockSoundness.Model FlockSoundness.Accounting

variable {α : Type}

section Cast

variable {std : (n : ℕ) → (C : Type) → ((Fin (128 * n) → Bool) ≃ C) → Prop}

def Exact.cast {L L' : List ℕ} (h : L = L') {g : Game α} (e : Exact std L g) : Exact std L' g := h ▸ e

def Shape.cast {L L' : List ℕ} (h : L = L') {g : Game α} (e : Shape std L g) : Shape std L' g := h ▸ e

end Cast

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]

/-- **How coins travel**: `n` field elements as `128·n` bits. -/
abbrev Coding (F : Type) := (n : ℕ) → (Fin (128 * n) → Bool) ≃ (Fin n → F)

/-- One field element as 128 bits. -/
def Coding.one (vec : Coding F) : (Fin (128 * 1) → Bool) ≃ F := (vec 1).trans (Equiv.funUnique (Fin 1) F)

/-- One field element as the bits of a coin of one element. -/
def Coding.oneAt (vec : Coding F) (n : ℕ) (hn : n = 1) : (Fin (128 * n) → Bool) ≃ F :=
  (vec n).trans (hn ▸ Equiv.funUnique (Fin 1) F)

open Classical in
/-- `n` field elements as the bits of a coin: `vec n`, and one element where a vector of one element is an
element (the two types are then one, and a coin of that type is read as the element). -/
noncomputable def Coding.at (vec : Coding F) (n : ℕ) : (Fin (128 * n) → Bool) ≃ (Fin n → F) :=
  if h : n = 1 ∧ F = (Fin n → F) then (vec.oneAt n h.1).trans (Equiv.cast h.2) else vec n

/-- **A coin read the standard way**: a coin of one element as that element, or a coin of a vector as
`Coding.at`. -/
def Coding.Std (vec : Coding F) (n : ℕ) (C : Type) (e : (Fin (128 * n) → Bool) ≃ C) : Prop :=
  (∃ (hn : n = 1) (hC : C = F), e = (vec.oneAt n hn).trans (Equiv.cast hC.symm)) ∨
    ∃ hC : C = (Fin n → F), e = (vec.at n).trans (Equiv.cast hC.symm)

omit [Field F] [Fintype F] [DecidableEq F] in
theorem Coding.std_one (vec : Coding F) : vec.Std 1 F vec.one := .inl ⟨rfl, rfl, rfl⟩

omit [Field F] [Fintype F] [DecidableEq F] in
theorem Coding.std_at (vec : Coding F) (n : ℕ) : vec.Std n (Fin n → F) (vec.at n) := .inr ⟨rfl, rfl⟩

noncomputable section

variable (vec : Coding F)

def exactResidualRounds : ∀ (n : ℕ) (req : Fin n → F) (claim : F),
    Exact vec.Std (List.replicate n 1) (residualRounds n req claim)
  | 0, _, _ => Exact.pure _
  | n + 1, req, claim => by
      simp only [residualRounds]
      refine Exact.cast (L := [] ++ ([1] ++ (List.replicate n 1 ++ []))) (by simp [List.replicate_succ]) ?_
      refine Exact.bind (Exact.recv _) fun g => Exact.bind (Exact.draw vec.one vec.std_one) fun ρ =>
        Exact.bind (exactResidualRounds n _ _) fun x => ?_
      exact Exact.pure _

def exactLincheckRounds : ∀ (n : ℕ) (claim : F), Exact vec.Std (List.replicate n 1) (lincheckRounds n claim)
  | 0, _ => Exact.pure _
  | n + 1, claim => by
      simp only [lincheckRounds]
      refine Exact.cast (L := [] ++ ([1] ++ (List.replicate n 1 ++ []))) (by simp [List.replicate_succ]) ?_
      refine Exact.bind (Exact.recv _) fun q => Exact.bind (Exact.draw vec.one vec.std_one) fun t =>
        Exact.bind (exactLincheckRounds n _) fun x => ?_
      exact Exact.pure _

/-- The zerocheck's coins: the six skipped, the outer point, one, and one per residual round. -/
def zerocheckCoins (m : ℕ) : List ℕ := [6] ++ ([m - 13] ++ ([] ++ ([1] ++ (List.replicate (m - 6) 1 ++ ([] ++ [])))))

def exactZerocheck (A : Arith F K) (m : ℕ) : Exact vec.Std (zerocheckCoins m) (zerocheck A m) := by
  unfold zerocheck zerocheckCoins
  refine Exact.bind (Exact.draw (vec.at 6) (vec.std_at 6)) fun _ =>
    Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun rs =>
    Exact.bind (Exact.recv _) fun msg => Exact.bind (Exact.draw vec.one vec.std_one) fun z =>
      Exact.bind (exactResidualRounds vec _ _ _) fun x => Exact.bind (Exact.recv _) fun v => ?_
  exact Exact.pure _

/-- The lincheck's coins: two, one per round, and one. -/
def lincheckCoins (kLog : ℕ) : List ℕ := [1] ++ ([1] ++ (List.replicate (kLog - 6) 1 ++ ([] ++ ([1] ++ []))))

def exactLincheck (A : Arith F K) (S : Statement) (zc : ZcOut F S.m) :
    Exact vec.Std (lincheckCoins S.kLog) (lincheck A S zc) := by
  unfold lincheck lincheckCoins
  refine Exact.bind (Exact.draw vec.one vec.std_one) fun α => Exact.bind (Exact.draw vec.one vec.std_one) fun β =>
    Exact.bind (exactLincheckRounds vec _ _) fun x => Exact.bind (Exact.recv _) fun zPartial =>
      Exact.bind (Exact.draw vec.one vec.std_one) fun r' => ?_
  exact Exact.pure _

def exactMapMLoop {β γ : Type} (f : β → Game γ) (hf : ∀ b, Exact vec.Std [7] (f b)) :
    ∀ (bs : List β) (acc : List γ), Exact vec.Std (List.replicate bs.length 7) (List.mapM.loop f bs acc)
  | [], _ => Exact.pure _
  | b :: bs, acc => by
      simp only [List.mapM.loop]
      refine Exact.cast (L := [7] ++ List.replicate bs.length 7) (by simp [List.replicate_succ]) ?_
      exact Exact.bind (hf b) fun c => exactMapMLoop f hf bs (c :: acc)

/-- The opening's coins: seven per claim, then one per claim. -/
def openingCoins (claims : ℕ) : List ℕ := List.replicate claims 7 ++ ([claims] ++ [])

def exactOpening (A : Arith F K) {m : ℕ} (hm : 7 ≤ m) (claims : List (Claim F m)) :
    Exact vec.Std (openingCoins claims.length) (opening A hm claims) := by
  unfold opening openingCoins
  refine Exact.bind (exactMapMLoop vec _ (fun c => ?_) claims []) fun switched =>
    Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun γ => ?_
  · exact Exact.bind (L₁ := []) (Exact.recv _) fun s =>
      Exact.bind (L₁ := [7]) (Exact.draw (vec.at 7) (vec.std_at 7)) fun r'' => Exact.pure _
  · exact Exact.pure _

/-! ## Ligerito -/

variable {D : Type}

def exactFoldRoundsC (A : Arith F K) : ∀ (k : ℕ) (s : Opens F D → K) (q : Opens F D → Quad K),
    Exact vec.Std (List.replicate k 2) (foldRoundsC A k s q)
  | 0, _, _ => Exact.pure _
  | k + 1, s, q => by
      simp only [foldRoundsC, drawK]
      refine Exact.cast (L := ([2] ++ []) ++ ([] ++ (List.replicate k 2 ++ []))) (by simp [List.replicate_succ]) ?_
      refine Exact.bind (Exact.bind (Exact.draw (vec.at 2) (vec.std_at 2)) fun w => Exact.pure _) fun r =>
        Exact.bind (Exact.recv _) fun msg => Exact.bind (exactFoldRoundsC A k _ _) fun x => ?_
      exact Exact.pure _

/-- The coins of two out-of-domain points of `dim` coordinates, each with its batching coin. -/
def oodCoins (dim : ℕ) : List ℕ := [dim] ++ ([] ++ ([] ++ ([1] ++ ([dim] ++ ([] ++ ([] ++ ([1] ++ [])))))))

def exactTwoOodC (A : Arith F K) (dim split : ℕ) (s : Opens F D → K) (q : Opens F D → Quad K) :
    Exact vec.Std (oodCoins dim) (twoOodC A dim split s q) := by
  unfold twoOodC oodCoins
  refine Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun z₁ => Exact.bind (Exact.recv _) fun y₁ =>
    Exact.bind (Exact.recv _) fun m₁ => Exact.bind (Exact.draw vec.one vec.std_one) fun β₁ =>
    Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun z₂ => Exact.bind (Exact.recv _) fun y₂ =>
    Exact.bind (Exact.recv _) fun m₂ => Exact.bind (Exact.draw vec.one vec.std_one) fun β₂ => ?_
  exact Exact.pure _

/-- The coins of one level's queries: the positions, the batching point, and one. -/
def queryCoins (lv : Level) : List ℕ := [lv.queries] ++ ([ceilLog2 lv.queries] ++ [1])

def exactQueryAndBatchC (A : Arith F K) (r : ℕ) (lv : Level) (ch : List K) (start : ℕ) (st : LigStateC F K D)
    (withMessage : Bool) : Exact vec.Std (queryCoins lv) (queryAndBatchC A r lv ch start st withMessage) := by
  unfold queryAndBatchC queryCoins
  refine Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun w =>
    Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun α => ?_
  cases withMessage
  · exact Exact.cast (L := [] ++ ([1] ++ [])) rfl
      (Exact.bind (Exact.pure _) fun msg => Exact.bind (Exact.draw vec.one vec.std_one) fun β => Exact.pure _)
  · exact Exact.cast (L := [] ++ ([] ++ ([1] ++ []))) rfl
      (Exact.bind (Exact.recv _) fun m => Exact.bind (Exact.pure _) fun msg =>
        Exact.bind (Exact.draw vec.one vec.std_one) fun β => Exact.pure _)

/-- The coins of the recursive rounds over the remaining levels. -/
def recursiveCoins : List Level → List ℕ
  | [] => []
  | [lv] => List.replicate lv.lanes 2 ++ ([] ++ (queryCoins lv ++ []))
  | lv :: lv' :: rest =>
    List.replicate lv.lanes 2 ++ ([] ++ (oodCoins (lv'.logCols + lv'.lanes) ++ (queryCoins lv ++
      recursiveCoins (lv' :: rest))))

def exactRecursiveRoundsC (A : Arith F K) (r n : ℕ) (b : ℕ → F) (initial : List K) (ext : ℕ) :
    ∀ (lvs : List Level) (st : LigStateC F K D),
      Exact vec.Std (recursiveCoins lvs) (recursiveRoundsC A r n b initial ext lvs st)
  | [], _ => Exact.pure _
  | [lv], st => by
      simp only [recursiveRoundsC, recursiveCoins]
      refine Exact.bind (exactFoldRoundsC vec A _ _ _) fun x => Exact.bind (Exact.recv _) fun yr =>
        Exact.bind (exactQueryAndBatchC vec A _ _ _ _ _ _) fun st' => ?_
      exact Exact.pure _
  | lv :: lv' :: rest, st => by
      simp only [recursiveRoundsC, recursiveCoins]
      refine Exact.bind (exactFoldRoundsC vec A _ _ _) fun x => Exact.bind (Exact.recv _) fun C' =>
        Exact.bind (exactTwoOodC vec A _ _ _ _) fun y => Exact.bind (exactQueryAndBatchC vec A _ _ _ _ _ _) fun st' => ?_
      exact exactRecursiveRoundsC A r n b initial ext (lv' :: rest) _

/-- The coins of Ligerito on a schedule. -/
def ligeritoCoins (sch : Schedule) : List ℕ :=
  match sch.levels with
  | [] => []
  | lv₀ :: rest =>
    match rest with
    | [] => [sch.m - 7] ++ ([] ++ ([1] ++ ([] ++ (List.replicate sch.k0 2 ++ []))))
    | _ :: _ => [sch.m - 7] ++ ([] ++ ([1] ++ ([] ++ (List.replicate sch.k0 2 ++ ([] ++
        (oodCoins (sch.m - 7 - sch.k0 + 1) ++ (queryCoins lv₀ ++ recursiveCoins rest)))))))

def exactLigeritoC (A : Arith F K) (r : ℕ) (sch : Schedule) (T : F) (b : ℕ → F) :
    Exact vec.Std (ligeritoCoins sch) (ligeritoC (D := D) A r sch T b) := by
  unfold ligeritoC ligeritoCoins
  cases hl : sch.levels with
  | nil => exact Exact.pure _
  | cons lv₀ rest =>
    cases rest with
    | nil =>
      simp only
      refine Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun z₀ => Exact.bind (Exact.recv _) fun y₀ =>
        Exact.bind (Exact.draw vec.one vec.std_one) fun β₀ => Exact.bind (Exact.recv _) fun msg =>
        Exact.bind (exactFoldRoundsC vec A _ _ _) fun x => ?_
      exact Exact.pure _
    | cons lv₁ rest' =>
      simp only
      refine Exact.bind (Exact.draw (vec.at _) (vec.std_at _)) fun z₀ => Exact.bind (Exact.recv _) fun y₀ =>
        Exact.bind (Exact.draw vec.one vec.std_one) fun β₀ => Exact.bind (Exact.recv _) fun msg =>
        Exact.bind (exactFoldRoundsC vec A _ _ _) fun x => Exact.bind (Exact.recv _) fun C₁ =>
        Exact.bind (exactTwoOodC vec A _ _ _ _) fun y =>
        Exact.bind (exactQueryAndBatchC vec A _ _ _ _ _ _) fun st => ?_
      exact exactRecursiveRoundsC vec A _ _ _ _ _ _ _

/-! ## One repetition and the table -/

/-- **The coins of one repetition**, in order: the zerocheck's, the lincheck's, the opening's, Ligerito's. -/
def repCoins (m kLog : ℕ) (sch : Schedule) (claims : ℕ) : List ℕ :=
  zerocheckCoins m ++ (lincheckCoins kLog ++ (openingCoins claims ++ ligeritoCoins sch))

/-- **One repetition draws a prefix of `repCoins`, whatever it is sent**: it stops early only by rejecting. -/
def shapeRepC (A : Arith F K) (r : ℕ) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m)
    (extra : List (Claim F S.m)) :
    Shape vec.Std (repCoins S.m S.kLog sch (extra.length + 2)) (repC (D := D) A r S sch hm extra) := by
  unfold repC repCoins
  refine Shape.bind (exactZerocheck vec A S.m) fun zc => ?_
  cases zc with
  | none => exact PUnit.unit
  | some zc =>
    refine Shape.bind (exactLincheck vec A S zc) fun ab => ?_
    cases ab with
    | none => exact PUnit.unit
    | some ab =>
      refine Shape.bind (exactOpening vec A (by omega) (ab :: cClaim A zc :: extra)) fun op => ?_
      cases op with
      | none => exact PUnit.unit
      | some op => exact Shape.cast (List.append_nil _) (Exact.shape [] (exactLigeritoC vec A r sch op.T op.b))

/-- **The table game reads the link points' bits and each repetition's coins**, for every strategy: whichever
repetition the prover advances, and whatever it sends. -/
noncomputable def coinSpaceTableC (point : (mPts : ℕ) → (Fin (128 * (2 * mPts)) → Bool) ≃ (Fin 2 → Fin mPts → F)) (A : Arith F K)
    (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (S : Statement) (sch : Schedule) (hm : 13 ≤ S.m)
    (ptLocal mPts : ℕ) :
    CoinSpace ((Fin (128 * (2 * mPts)) → Bool) ×
        (Bits (repCoins S.m S.kLog sch (2 * S.regions.length + 2)) ×
          Bits (repCoins S.m S.kLog sch (2 * S.regions.length + 2))))
      (tableC A H E S sch hm ptLocal mPts) := by
  have hlen : ∀ pts : Fin 2 → Fin mPts → F, (extraClaims S ptLocal mPts pts).length = 2 * S.regions.length := fun pts => by
    simp [extraClaims, List.length_flatMap, Nat.mul_comm]
  unfold tableC
  intro cap₀
  refine ⟨_, inferInstance, Equiv.prodCongr (point mPts) (Equiv.refl _), fun pts => ?_⟩
  refine (CoinSpace.bind (Ω₂ := Unit) (CoinSpace.interleave
    (Shape.coinSpace (Shape.cast (by rw [hlen]) (shapeRepC vec A 0 S sch hm (extraClaims S ptLocal mPts pts))))
    (Shape.coinSpace (Shape.cast (by rw [hlen]) (shapeRepC vec A 1 S sch hm (extraClaims S ptLocal mPts pts)))))
    fun pend => ?_).congr (Equiv.prodPUnit _).symm
  exact fun o => PUnit.unit

end

/-! ## The executable's schedule -/

/-- **The code's rounds are the game's coins**: the game's `repCoins` are the coin counts of the executable's
schedule for one repetition (`RecVStar.repRounds`), its rounds that draw no coin dropped. The game then has no
coin of no element. -/
def PlanAgrees (m kLog claims : ℕ) : Prop :=
  ∃ sch rounds, fast100 m = some sch ∧ _root_.Flock.RecVStar.repRounds m kLog claims = some rounds ∧
    repCoins m kLog sch claims = ((rounds.map (·.1)).filter (· != 0)).toList

instance (m kLog claims : ℕ) : Decidable (PlanAgrees m kLog claims) :=
  decidable_of_iff ((fast100 m).any fun sch => (_root_.Flock.RecVStar.repRounds m kLog claims).any fun rounds =>
      decide (repCoins m kLog sch claims = ((rounds.map (·.1)).filter (· != 0)).toList)) (by
    unfold PlanAgrees
    cases fast100 m <;> cases _root_.Flock.RecVStar.repRounds m kLog claims <;> simp)

/-- The schedules agree at `m = 25`, `k_log = 22` and eight claims. -/
theorem planAgrees_25_22_8 : PlanAgrees 25 22 8 := by decide +kernel

/-- Where the schedules agree, the game's coins are the plan a setting takes of the executable's rounds. -/
theorem PlanAgrees.plan {m kLog claims : ℕ} (h : PlanAgrees m kLog claims) {sch : Schedule}
    (hs : fast100 m = some sch) {rounds : Array _root_.Flock.RecVStar.SchedRound}
    (hr : _root_.Flock.RecVStar.repRounds m kLog claims = some rounds) :
    repCoins m kLog sch claims = ((rounds.map (·.1)).filter (· != 0)).toList := by
  obtain ⟨sch', rounds', hs', hr', e⟩ := h
  obtain rfl := Option.some.inj (hs.symm.trans hs')
  obtain rfl := Option.some.inj (hr.symm.trans hr')
  exact e

end FlockChain
