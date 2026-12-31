module

public import Proofs.Constructions.FlockTyped.DeployedOpeningQueries
public import Proofs.Flock.Soundness.Refine.Final

/-! The last word's weights against the deployed final check's (`Refine.finalProg`, read as `Refine.resE`): the typed
`residual` at y, a number of K, is the deployed weight at y under `wide`, when the domain's q-th point is q's low
64 bits (`omega`), the levels' coins, samples and queries are the deployed ones under the obvious maps, and the deployed
basis at the original point is the typed basis there. The two compute the same sums in the same order. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 OodCtx ConsCtx LState)
open FlockSoundness.Refine (resE origE extract_toList range_foldl)

/-- The domain's q-th point, as the deployed `whats` reads it: q's low 64 bits. -/
def omega (q : ℕ) : F128 := ⟨q.toUInt64, 0⟩

/-- Numbers of K as the deployed array. -/
def wides (l : List (Wide F128)) : Array F256 := (l.map wide).toArray

/-- The levels' coins as the deployed arrays. -/
def levelArrays (levels : List (List (Wide F128))) : Array (Array F256) := (levels.map wides).toArray

/-- An out-of-domain sample as the deployed context. -/
def oodCtx (o : Sample F128) : OodCtx := ⟨o.point.toArray, o.β, o.split⟩

/-- A level's queries as the deployed consistency context. -/
def consCtx (cs : Consistency F128) : ConsCtx := ⟨cs.cols, cs.positions.toArray, cs.alpha.toArray, cs.β, cs.start⟩

/-- The original point `residual` reads: level 0's coins, then each later level's after its first. -/
def origT (initial : List (Wide F128)) (levels : List (List (Wide F128))) : List (Wide F128) :=
  levels.foldl (fun acc l => acc ++ l.tail) initial

/-- y's low `ext` bits as numbers of K, lowest first. -/
def bitsT (ext y : ℕ) : List (Wide F128) := (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F128) else 0

/-- **The weights are the deployed ones.** For any deployed basis `basisAtD`, levels' coins, samples and queries, on a
state whose samples and queries are the typed ones (`oods`, `conss`): when the table's bits number below 64 (`small`),
each level's queries are within its consistency coins' table (`batching`), the deployed basis has 2^ext entries
(`width`, a deployed refusal) and is the typed basis at the original point (`basis`), the deployed weight at every
y < 2^ext is the typed `residual` at y. -/
def ResidualDeployed : Prop :=
  ∀ (basisAtD : Array F256 → ℕ → Array F256) (n ext : ℕ) (b : ℕ → F128) (initial : List (Wide F128))
    (levels : List (List (Wide F128))) (samples : List (Sample F128)) (cons : List (Consistency F128)) (st : LState),
    (oods : st.oods = (samples.map oodCtx).toArray) → (conss : st.conss = (cons.map consCtx).toArray) →
    (small : n < 64) → (batching : ∀ cs ∈ cons, cs.positions.length ≤ 2 ^ cs.alpha.length) →
    (width : (basisAtD (origE (wides initial) (levelArrays levels)) ext).size = 2 ^ ext) →
    (basis : ∀ y < 2 ^ ext, (basisAtD (origE (wides initial) (levelArrays levels)) ext)[y]! =
      wide (basisAt n b (origT initial levels ++ bitsT ext y))) →
    ∀ y < 2 ^ ext, (resE basisAtD n (wides initial) (levelArrays levels) ext st)[y]! =
      wide (residual omega n ext b initial levels samples cons y)

/-! ## The typed weight's pieces, as `residual` computes them -/
section pieces
variable (n ext : ℕ) (levels : List (List (Wide F128)))

def prodFromT (a : ℕ) : Wide F128 := ((levels.map (·.headD 0)).drop a).foldl (fun acc c => acc * cff c) (1 : Wide F128)

def headT (o : Sample F128) (fixed : List (Wide F128)) : Wide F128 :=
  (List.range fixed.length).foldl (fun acc t => acc * (1 + Wide.ofE (o.point.getD t 0) + fixed.getD t 0)) (1 : Wide F128)

def tailT (y : ℕ) (o : Sample F128) (fixed : List (Wide F128)) : F128 :=
  (List.range ext).foldl (fun acc j =>
    let zj := o.point.getD (fixed.length + j) 0
    acc * (if (y >>> j) % 2 = 1 then zj else 1 + zj)) (1 : F128)

def splitT (s : ℕ) : List (Wide F128) :=
  (levels.drop s).foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) []

def pjT (fixed : List (Wide F128)) (wh : List F128) : Wide F128 :=
  (List.range fixed.length).foldl (fun acc i => acc * (1 + fixed.getD i 0 * Wide.ofE (1 + wh.getD i 0))) (1 : Wide F128)

def tjT (y : ℕ) (fixed : List (Wide F128)) (wh : List F128) : F128 :=
  (List.range ext).foldl (fun acc i => if (y >>> i) % 2 = 1 then acc * wh.getD (fixed.length + i) 0 else acc) (1 : F128)

def fixedT (start : ℕ) : List (Wide F128) := (levels.drop start).foldl (fun acc l => acc ++ l.tail) []

def addT (y : ℕ) (cs : Consistency F128) : Wide F128 :=
  cs.positions.zipIdx.foldl (fun acc (p, j) =>
    let wh := whats omega (svTable omega (n + 1)) p cs.cols
    acc + pjT (fixedT levels cs.start) wh * eqList cs.alpha j * tjT ext y (fixedT levels cs.start) wh) (0 : Wide F128)

theorem residual_eq (b : ℕ → F128) (initial : List (Wide F128)) (samples : List (Sample F128))
    (cons : List (Consistency F128)) (y : ℕ) :
    residual omega n ext b initial levels samples cons y =
      cons.foldl (fun r cs => r + addT n ext levels y cs * prodFromT levels cs.start * cs.β)
        (samples.foldl (fun r o => r + (match o.split with
            | none => headT o (origT initial levels) * prodFromT levels 0 * o.β * tailT ext y o (origT initial levels)
            | some s => headT o (splitT levels s) * prodFromT levels (s + 1) * o.β * tailT ext y o (splitT levels s)))
          (basisAt n b (origT initial levels ++ bitsT ext y) * prodFromT levels 0)) := by
  simp only [residual, ResidualParts.at, residualParts, List.foldl_map]
  refine congrArg₂ (List.foldl · · cons) rfl ?_
  refine congrArg₂ (List.foldl · · samples) ?_ rfl
  funext r o
  cases o.split <;> rfl
end pieces

/-! ## The maps -/

theorem omega_pow : ∀ i < 64, omega (2 ^ i) = F128.monomial i := by decide +kernel

theorem toList_getD (a : Array F128) (i : ℕ) : a.toList.getD i 0 = a[i]! := by
  rw [List.getD_eq_getElem?_getD, Array.getElem?_toList, getElem!_def]
  cases a[i]? <;> rfl

theorem toArray_get (l : List F128) (i : ℕ) : l.toArray[i]! = l.getD i 0 := by
  rw [← toList_getD]

theorem wides_get (l : List (Wide F128)) (i : ℕ) : (wides l)[i]! = wide (l.getD i 0) := by
  unfold wides
  rw [getElem!_def, List.getElem?_toArray, List.getElem?_map, List.getD_eq_getElem?_getD]
  cases l[i]? <;> rfl

theorem wides_size (l : List (Wide F128)) : (wides l).size = l.length := by simp [wides]

theorem wides_tail (l : List (Wide F128)) : (wides l).extract 1 (wides l).size = wides l.tail := by
  apply Array.ext'
  rw [extract_toList]
  simp [wides, List.drop_one]

theorem wides_tails (L : List (List (Wide F128))) : ∀ acc : List (Wide F128),
    (L.map wides).foldl (fun acc l => acc ++ l.extract 1 l.size) (wides acc) = wides (L.foldl (fun acc l => acc ++ l.tail) acc) := by
  induction L with
  | nil => intro acc; rfl
  | cons l L ih =>
    intro acc
    rw [List.map_cons, List.foldl_cons, List.foldl_cons, wides_tail, ← ih]
    congr 1
    simp [wides]

theorem wides_split (L : List (List (Wide F128))) : ∀ acc : List (Wide F128),
    (L.map wides).foldl (fun acc l => if acc.isEmpty then l else acc ++ l.extract 1 l.size) (wides acc) =
      wides (L.foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) acc) := by
  induction L with
  | nil => intro acc; rfl
  | cons l L ih =>
    intro acc
    rw [List.map_cons, List.foldl_cons, List.foldl_cons, ← ih]
    congr 1
    have he : (wides acc).isEmpty = acc.isEmpty := by
      cases acc <;> rfl
    rw [he]
    cases acc.isEmpty
    · rw [wides_tail]; simp [wides]
    · rfl

theorem levels_drop (L : List (List (Wide F128))) (s : ℕ) :
    ((levelArrays L).extract s (levelArrays L).size).toList = (L.drop s).map wides := by
  rw [extract_toList]
  simp [levelArrays]

theorem origE_eq (initial : List (Wide F128)) (L : List (List (Wide F128))) :
    origE (wides initial) (levelArrays L) = wides (origT initial L) := by
  unfold origE origT
  rw [← Array.foldl_toList, show (levelArrays L).toList = L.map wides by simp [levelArrays], wides_tails]

theorem consFixed_eq (L : List (List (Wide F128))) (start : ℕ) :
    FlockSoundness.Refine.consFixed (levelArrays L) start = wides (fixedT L start) := by
  unfold FlockSoundness.Refine.consFixed fixedT
  rw [← Array.foldl_toList, levels_drop]
  exact wides_tails _ []

theorem wide_cff (c : Wide F128) : wide (cff c) = _root_.Flock.cff (wide c) := by
  unfold cff _root_.Flock.cff
  rw [wide_add, wide_mul, wide_add]
  rfl

theorem wide_foldl_mul {α : Type} (f : α → Wide F128) : ∀ (l : List α) (x : Wide F128),
    wide (l.foldl (fun acc a => acc * f a) x) = l.foldl (fun acc a => acc * wide (f a)) (wide x)
  | [], _ => rfl
  | a :: l, x => by rw [List.foldl_cons, List.foldl_cons, wide_foldl_mul f l, wide_mul]

theorem wide_foldl_add {α : Type} (f : α → Wide F128) (g : α → F256) : ∀ (l : List α) (x : Wide F128),
    (∀ a ∈ l, wide (f a) = g a) → wide (l.foldl (fun acc a => acc + f a) x) = l.foldl (fun acc a => acc + g a) (wide x)
  | [], _, _ => rfl
  | a :: l, x, h => by
    rw [List.foldl_cons, List.foldl_cons, wide_foldl_add f g l _ fun b hb => h b (List.mem_cons_of_mem a hb), wide_add,
      h a (List.mem_cons_self ..)]

theorem prodFrom_eq (L : List (List (Wide F128))) (a : ℕ) :
    FlockSoundness.Refine.prodFromE (levelArrays L) a = wide (prodFromT L a) := by
  unfold FlockSoundness.Refine.prodFromE prodFromT
  rw [← Array.foldl_toList, extract_toList, wide_foldl_mul, wide_one]
  have hh : ((levelArrays L).map fun l => l[0]!).toList = (L.map (·.headD 0)).map wide := by
    simp only [levelArrays, List.map_toArray, List.map_map]
    refine List.map_congr_left fun l _ => ?_
    simp only [Function.comp, wides_get, List.getD_eq_getElem?_getD, List.head?_eq_getElem?, List.headD_eq_head?_getD]
  rw [hh, ← List.map_drop, List.foldl_map]
  simp only [wide_cff]

theorem split_eq (L : List (List (Wide F128))) (s : ℕ) :
    ((levelArrays L).extract s (levelArrays L).size).foldl
      (fun acc l => if acc.isEmpty then l else acc ++ l.extract 1 l.size) #[] = wides (splitT L s) := by
  rw [← Array.foldl_toList, levels_drop]
  exact wides_split _ []

/-! ## The domain -/

theorem sIter_eq (sv : Array F128) : ∀ (k : ℕ) (y : F128), _root_.Flock.sIter sv k y = sIter sv.toList k y
  | 0, _ => rfl
  | k + 1, y => by simp only [_root_.Flock.sIter, sIter, sIter_eq sv k y, toList_getD]

theorem svTable_eq : ∀ k ≤ 64, (_root_.Flock.svTable k).toList = svTable omega k
  | 0, _ => rfl
  | k + 1, hk => by
    simp only [_root_.Flock.svTable, svTable, Array.toList_push, sIter_eq, svTable_eq k (by omega),
      omega_pow k (by omega)]

theorem whatsGo_eq (sv : Array F128) : ∀ (fuel i : ℕ) (s : F128) (out : Array F128),
    (_root_.Flock.whatsGo sv fuel i s out).toList = whatsGo sv.toList fuel i s out.toList
  | 0, _, _, _ => rfl
  | fuel + 1, i, s, out => by
    simp only [_root_.Flock.whatsGo, whatsGo]
    rw [whatsGo_eq sv fuel, Array.toList_push, toList_getD]
    rfl

theorem whats_get (n q c i : ℕ) (hn : n < 64) :
    (_root_.Flock.whats (_root_.Flock.svTable (n + 1)) q c)[i]! = (whats omega (svTable omega (n + 1)) q c).getD i 0 := by
  rw [← toList_getD]
  unfold _root_.Flock.whats whats
  rw [whatsGo_eq, svTable_eq (n + 1) (by omega)]
  rfl

/-! ## The terms -/

theorem ood_term (ext y : ℕ) (o : Sample F128) (fixed : List (Wide F128)) (scale : Wide F128) :
    FlockSoundness.Refine.oodTerm ext (wides fixed, wide scale) (oodCtx o) y =
      wide (headT o fixed * scale * o.β * tailT ext y o fixed) := by
  rw [wide_smul, wide_smul, wide_mul]
  unfold FlockSoundness.Refine.oodTerm headT tailT
  rw [range_foldl, range_foldl, wide_foldl_mul, wide_one, wides_size]
  simp only [oodCtx, wides_get, toArray_get, wide_add, beq_iff_eq]
  rfl

theorem cons_term (n ext y : ℕ) (hn : n < 64) (hy : y < 2 ^ ext) (L : List (List (Wide F128)))
    (cs : Consistency F128) (hb : cs.positions.length ≤ 2 ^ cs.alpha.length) :
    FlockSoundness.Refine.consTerm (_root_.Flock.svTable (n + 1)) ext (levelArrays L) (consCtx cs) y =
      wide (addT n ext L y cs * prodFromT L cs.start * cs.β) := by
  unfold FlockSoundness.Refine.consTerm
  rw [wide_smul, wide_mul, show (consCtx cs).start = cs.start from rfl, prodFrom_eq,
    FlockSoundness.Refine.consAdd_get _ _ _ _ hy, consFixed_eq]
  congr 2
  unfold addT
  rw [zipIdx_eq, List.foldl_map]
  show _ = wide (List.foldl (fun acc j => acc +
    (pjT (fixedT L cs.start) (whats omega (svTable omega (n + 1)) cs.positions[j]! cs.cols) * eqList cs.alpha j *
      tjT ext y (fixedT L cs.start) (whats omega (svTable omega (n + 1)) cs.positions[j]! cs.cols))) 0
    (List.range cs.positions.length))
  rw [wide_foldl_add _ (FlockSoundness.Refine.consAddTerm (_root_.Flock.svTable (n + 1)) ext
    (wides (fixedT L cs.start)) (consCtx cs) y) _ 0 fun j hj => ?_]
  · simp only [consCtx, List.size_toArray]
    rfl
  · have hj : j < cs.positions.length := List.mem_range.mp hj
    unfold FlockSoundness.Refine.consAddTerm pjT tjT
    rw [wide_smul, wide_smul, eqList_table cs.alpha j (by omega), range_foldl, range_foldl, wide_foldl_mul, wide_one,
      wides_size]
    simp only [consCtx, wides_get, wide_add, wide_mul, whats_get n _ _ _ hn, beq_iff_eq, List.getElem!_toArray]
    rfl

/-! ## The weights -/

theorem residual_deployed : ResidualDeployed := by
  intro basisAtD n ext b initial levels samples cons st oods conss small batching width basis y hy
  unfold resE
  rw [FlockSoundness.Refine.consFold_get _ _ _ hy, FlockSoundness.Refine.oodFold_get _ _ hy, residual_eq, conss, oods]
  simp only [List.foldl_map]
  rw [wide_foldl_add _ _ _ _ fun cs hcs => (cons_term n ext y small hy levels cs (batching cs hcs)).symm]
  congr 1
  rw [wide_foldl_add _ (fun o => FlockSoundness.Refine.oodTerm ext (FlockSoundness.Refine.oodFixed (levelArrays levels)
    (origE (wides initial) (levelArrays levels)) (oodCtx o)) (oodCtx o) y) _ _ fun o _ => ?_]
  · congr 1
    rw [getElem!_pos _ y (by simpa [width] using hy), Array.getElem_map, ← getElem!_pos _ y (by simpa [width] using hy),
      basis y hy, prodFrom_eq, wide_mul]
  · cases hs : o.split with
    | none =>
      simp only [FlockSoundness.Refine.oodFixed, oodCtx, hs]
      rw [origE_eq, prodFrom_eq, ← ood_term]
      rfl
    | some s =>
      simp only [FlockSoundness.Refine.oodFixed, oodCtx, hs]
      rw [split_eq, prodFrom_eq, ← ood_term]
      rfl

/-- **A level's queries fit its consistency coins' table** when the coins have the schedule's lengths
    (`OpeningCoins.Fit`'s |α| = log₂(q − 1) + 1): `ResidualDeployed`'s `batching`, for any coins. -/
theorem batching_fit {E : Type} (low : E → ℕ) (lv : Level) (coins alpha : List E)
    (h : alpha.length = Nat.log2 (lv.queries - 1) + 1) : (positions low lv coins).length ≤ 2 ^ alpha.length := by
  have hs : (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length = lv.queries :=
    slots_length lv
  have hq := Nat.lt_log2_self (n := lv.queries - 1)
  simp only [positions, List.length_map, List.length_zip, hs, h]
  omega

end Constructions.FlockTyped.Deployed
