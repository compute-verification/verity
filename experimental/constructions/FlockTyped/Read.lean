module

public import constructions.FlockTyped.Compile
public import constructions.FlockTyped.Authentication

/-! What the algebra sees after authentication. Replacing caps by tables
can change the path check. It preserves the equations and the shape checks
as soon as the same ordered rows reach the algebra. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Common Verity
variable {D E : Type}

def values (o : Queried D) : Queried Row := ⟨o.rows,[],[]⟩

def withTable (t : Codeword) (f : Fold D E) : Fold Row E :=
  ⟨f.rounds,t,f.samples,f.batch⟩

def replace (tables : Nat → Codeword) (fs : List (Fold D E)) :=
  fs.zipIdx.map fun (f,l) => withTable (tables l) f

theorem erase_replace (tables : Nat → Codeword) (fs : List (Fold D E)) :
    (replace tables fs).map (withTable []) = fs.map (withTable []) := by
  unfold replace
  rw [List.map_map]
  have h := congrArg (List.map (withTable [])) (List.zipIdx_map_fst 0 fs)
  rw [List.map_map] at h
  exact h

/-- Discharge a full read one batch at a time. The lists must have the
same length so a truncated final batch cannot be silently dropped. -/
theorem read_of_queries (tables : List Codeword) (qs : List (Level × List Nat)) (os : Openings D)
    (n : tables.length = qs.length) (m : qs.length = os.length)
    (good : ∀ t lv is o, ((t,lv,is),o) ∈ (tables.zip qs).zip os →
      Oracle.query lv.d t is = some o.rows ∧ o.rows.all (·.length == 2^lv.lanes) = true) :
    read (fun _ lv => Oracle.query lv.d) tables qs = some (os.map values) := by
  let fetch := fun (x : (Codeword × Level × List Nat) × Nat) => do
    let (t,lv,is) := x.1
    let rows ← Oracle.query lv.d t is
    guard (rows.all (·.length == 2^lv.lanes))
    return (⟨rows,[],[]⟩ : Queried Row)
  have batches (xs : List (Codeword × Level × List Nat)) (l : Nat) (len : xs.length = os.length)
      (h : ∀ t lv is o, ((t,lv,is),o) ∈ xs.zip os →
        Oracle.query lv.d t is = some o.rows ∧ o.rows.all (·.length == 2^lv.lanes) = true) :
      (xs.zipIdx l).mapM fetch = some (os.map values) := by
    clear m good
    induction xs generalizing os l with
    | nil => cases os <;> simp_all
    | cons x xs ih =>
      obtain ⟨t,lv,is⟩ := x
      cases os with
      | nil => simp at len
      | cons o os =>
        obtain ⟨q,w⟩ := h t lv is o (by simp)
        have tl := ih os (l+1) (by simpa using len) (fun a b c d hx => h a b c d (by simp [hx]))
        have hd : fetch ((t,lv,is),l) = some (values o) := by
          simp only [fetch,q,Option.bind_eq_bind,Option.bind_some]
          simp only [guard,ite_eq_left w]
          rfl
        simp [List.mapM_cons,hd,tl]
  have h := batches (tables.zip qs) 0 (by simp [n,m]) good
  simpa [read,guard,n,fetch] using h

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
  (ω : Nat → E) (pack : Word → E) (low : E → Nat)

def carry (sch : List Level) (fs : List (Fold Row E)) (cs : List (FoldCoins E))
    (os : Openings Row) (start : Carried E E) :=
  ((List.range (sch.length - 1)).zip (fs.zip cs)).foldl (fun s (l,f,fc) =>
    (level pack low l (sch.getD l noLevel) f fc (os.getD l ⟨[],[],[]⟩) s).1) start

theorem values_get (os : Openings D) (i : Nat) :
    (os.map values).getD i ⟨[],[],[]⟩ = values (os.getD i ⟨[],[],[]⟩) := by
  simp only [List.getD_eq_getElem?_getD,List.getElem?_map]
  cases os[i]? <;> rfl

omit [Inv E] in
theorem carry_eq (sch : List Level) (fs : List (Fold D E)) (cs : List (FoldCoins E))
    (os : Openings D) (start : Carried E E) (cap : List D) :
    (((List.range (sch.length - 1)).zip (fs.zip cs)).foldl (fun (s,caps,pos) (l,f,fc) =>
      let (t,p) := level pack low l (sch.getD l noLevel) f fc (os.getD l ⟨[],[],[]⟩) s
      (t,caps ++ [f.cap],pos ++ [p])) (start,[cap],[])).1 =
    carry pack low sch (fs.map (withTable [])) cs (os.map values) start := by
  simp only [carry,List.zip_map_left,List.zip_map_right,List.foldl_map]
  symm
  apply List.foldl_hom (init := (start,[cap],([] : List (List Nat)))) Prod.fst
  intro state a
  dsimp only [Prod.map,id]
  rw [values_get]
  rfl

omit [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] in
theorem shapes_eq (sch : List Level) (fs : List (Fold D E)) (tables : Nat → Codeword) :
    let gs := replace tables fs
    gs.length = fs.length ∧
    gs.all (·.samples.length == 2) = fs.all (·.samples.length == 2) ∧
    (gs.zipIdx.drop 1).all (fun (f,l) => f.Sends sch l) =
      (fs.zipIdx.drop 1).all (fun (f,l) => f.Sends sch l) ∧
    (gs.zipIdx.take 1).all (fun (f,l) => f.Sends sch l) =
      (fs.zipIdx.take 1).all (fun (f,l) => f.Sends sch l) := by
  have h := erase_replace tables fs
  refine ⟨by simp [replace],?_,?_,?_⟩
  · simpa only [List.all_map,Function.comp_def,withTable] using congrArg (fun l => l.all (fun f => f.samples.length == 2)) h
  · have e := congrArg (fun l => (l.zipIdx.drop 1).all (fun (f,j) => f.Sends sch j)) h
    simpa only [List.zipIdx_map,← List.map_drop,List.all_map,Function.comp_def,Fold.Sends,Prod.map,id,withTable] using e
  · have e := congrArg (fun l => (l.zipIdx.take 1).all (fun (f,j) => f.Sends sch j)) h
    simpa only [List.zipIdx_map,← List.map_take,List.all_map,Function.comp_def,Fold.Sends,Prod.map,id,withTable] using e

theorem algebra_eq (sch : List Level) (S : Constraints) (cap : List D) (t : Codeword)
    (basis : BasisSums E) (r : OpeningResponse D E) (c : OpeningCoins E)
    (os : Openings D) (start : Carried E E) (tables : Nat → Codeword) :
    let raw := checkFrom ω pack low sch S cap basis r.folds r.last r.word c os start
    let ideal := checkFrom ω pack low sch S t basis (replace tables r.folds)
      r.last r.word c (os.map values) start
    (ideal.1,ideal.2.1) = (raw.1,raw.2.1) := by
  obtain ⟨len,samples,drop,_⟩ := shapes_eq sch r.folds tables
  have twice : (os.map values).map values = os.map values := by rw [List.map_map]; rfl
  simp only [checkFrom,carry_eq,twice,erase_replace,len,samples,drop,List.length_map]
  simp only [values_get]
  rfl

variable {S : Constraints}

/-- Keep the entire algebraic exchange. Each fold's cap is replaced
by the table chosen at that fold, in the same order. -/
def interpret (tables : Nat → Codeword) (m : RepetitionResponse D E E S) :
    RepetitionResponse Row E E S :=
  let r := m.opening
  ⟨m.zerocheck,m.lincheck,m.ringSwitch,⟨r.value,r.first,replace tables r.folds,r.last,r.word⟩⟩

def ReadsFrom (initial : Codeword) (tables : Nat → Codeword)
    (m : RepetitionResponse D E E S) (c : RepetitionCoins E S) (o : Openings D) : Prop :=
  read (fun _ lv => Oracle.query lv.d) (initial :: (replace tables m.opening.folds).map (·.cap))
    (requests low (schedule S.m) c.opening) = some (o.map values)

variable [DecidableEq D] [DecidableEq E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (packing : Packing E) (node : D → D → D) (leaf : Row → List Bool → D) (saltBits : Nat)

/-- The part of the decision that direct table access does not test. -/
def authenticates (cap : List D) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse D E E S) (c : RepetitionCoins E S) (o : Openings D) : Bool :=
  let front := checkFront lagrange skip pinned packing S links m.zerocheck m.lincheck m.ringSwitch c
    (foldedRow lagrange S) (basisTable packing S)
  let r := m.opening
  opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes)
    (levelsOf packing ω low S cap front.1 r c.opening o) o

/-- Exact factorization, including rejection. Agreement of the addressed
rows suffices. No assumption about the prover's other messages is needed. -/
theorem check_eq_of_reads (cap : List D) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse D E E S) (c : RepetitionCoins E S) (o : Openings D)
    (initial : Codeword) (tables : Nat → Codeword)
    (same : ReadsFrom low initial tables m c o) :
    Plain.check lagrange skip pinned packing ω node leaf saltBits low S cap links m c o =
      (check lagrange skip pinned packing ω low (fun _ lv => Oracle.query lv.d)
        (schedule S.m) S initial links (interpret tables m) c &&
       authenticates ω low lagrange skip pinned packing node leaf saltBits cap links m c o) := by
  simp only [Plain.check_eq]
  let front := checkFront lagrange skip pinned packing S links m.zerocheck m.lincheck m.ringSwitch c
    (foldedRow lagrange S) (basisTable packing S)
  let r := m.opening
  have sameAlgebra := algebra_eq ω packing.pack low (schedule S.m) S cap initial front.1.sums
    m.opening c.opening o (begin front.1.total r.value r.first c.opening.point c.opening.batch) tables
  have eqs := congrArg Prod.fst sameAlgebra
  have sizes := congrArg Prod.snd sameAlgebra
  have sends := (shapes_eq (schedule S.m) m.opening.folds tables).2.2.2
  unfold ReadsFrom at same
  dsimp only [front,r] at eqs sizes
  simp only [checkRepetition,plainParts,checkOpeningOn,checkOpeningWith,check,interpret,same,Option.any_some,
    eqs,sizes,sends,authenticates,levelsOf]
  ac_rfl

/-- Both repetitions read one initial table. The subsequent tables can
differ. Each path check remains a separate, necessary conjunct. -/
theorem replay_eq_of_reads (m : SessionResponse D E E S) (c : SessionCoins E S)
    (initial : Codeword) (left right : Nat → Codeword)
    (first : ReadsFrom low initial left m.first c.first m.openings.1)
    (second : ReadsFrom low initial right m.second c.second m.openings.2) :
    let links := fun i => (link S c.points i).lift (A := E)
    let auth := authenticates ω low lagrange skip pinned packing node leaf saltBits m.root links
    Plain.replay lagrange skip pinned packing ω node leaf saltBits low S m c =
      (accepts lagrange skip pinned packing ω low S
        ⟨initial,interpret left m.first,interpret right m.second⟩ c &&
       auth m.first c.first m.openings.1 && auth m.second c.second m.openings.2) := by
  simp only [Plain.replay_checks,accepts,
    check_eq_of_reads ω low lagrange skip pinned packing node leaf saltBits _ _ _ _ _ initial left first,
    check_eq_of_reads ω low lagrange skip pinned packing node leaf saltBits _ _ _ _ _ initial right second]
  ac_rfl

end Constructions.FlockTyped.IOP
