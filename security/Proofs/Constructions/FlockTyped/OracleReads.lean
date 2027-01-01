module

public import constructions.FlockTyped.Read
public import Proofs.Constructions.FlockTyped.OpeningCarried
public import Proofs.Constructions.FlockTyped.OpeningShape

/-! A family of possible answers is indexed by the information fixed at
commitment time. A single table for that history, level and cap must
serve every later continuation. This gives an existence result only. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Common
variable {D E : Type} (low : E → Nat)

private theorem requests_length (sch : List Level) (c : OpeningCoins E)
    (hc : c.folds.length = sch.length-1) :
    (requests low sch c).length = sch.length-1+1 := by
  simp [requests,rounds,hc]

/-- On a complete schedule the final query is exactly the one following
the folds. The circuit can therefore route challenges by level index. -/
theorem requests_by_level (sch : List Level) (c : OpeningCoins E)
    (pos : 0 < sch.length) (hc : c.folds.length = sch.length-1) :
    requests low sch c = sch.zipIdx.map fun (lv,i) =>
      (lv,positions low lv ((c.folds.map (·.query)).getD i c.query).queries) := by
  apply List.ext_getElem
  · rw [requests_length low sch c hc]; simp; omega
  intro i hi hj
  have lt : i < sch.length := by simpa using hj
  have len : (rounds sch c).length = sch.length-1 := by simp [rounds,hc]
  by_cases h : i < sch.length-1
  · simp [requests,requestAt,List.getElem_append_left,rounds,hc,h,lt,List.getD_eq_getElem?_getD]
  · have e : i = sch.length-1 := by omega
    subst i
    simp only [requests]
    rw [List.getElem_append_right (by simp [len])]
    simp [len,requestAt,lt,List.getD_eq_getElem?_getD,List.getElem?_eq_none (show c.folds.length ≤ sch.length-1 by omega)]

/-- The cap at a level always authenticates the addresses requested at that level. -/
theorem checked_requests (sch : List Level) (cap : List D)
    (fs : List (Fold D E)) (c : OpeningCoins E)
    (pos : 0 < sch.length) (hf : fs.length = sch.length-1) (hc : c.folds.length = sch.length-1) :
    checkedLevels low sch cap fs c =
      ((cap :: fs.map (·.cap)).zip (requests low sch c)).map fun (a,l,is) => (l,a,is) := by
  let xs := (List.range (sch.length-1)).zip (fs.zip c.folds)
  have caps : xs.map (fun x => x.2.1.cap) = fs.map (·.cap) := by
    apply List.ext_getElem
    · simp [xs,hf,hc]
    · intros; simp [xs]
  have idx : (requests low sch c).map Prod.fst = sch := by
    simp [requests_by_level low sch c pos hc,Function.comp_def,List.map_map]
  have qs : (requests low sch c).map Prod.snd =
      (xs.map fun z => positions low (sch.getD z.1 noLevel) z.2.2.query.queries) ++
        [positions low (sch.getD (sch.length-1) noLevel) c.query.queries] := by
    simp only [requests,requestAt,List.map_append,List.map_map,List.map_cons,List.map_nil]
    apply congrArg (· ++ _)
    apply List.ext_getElem
    · simp [xs,rounds,hf,hc]
    · intros; simp [xs,rounds]
  unfold checkedLevels
  rw [caps,← qs]
  generalize requests low sch c = us at idx ⊢
  rw [← idx]
  apply List.ext_getElem
  · simp [List.length_zip,Nat.min_comm]
  · intros; simp

variable {H : Type} [DecidableEq D] (node : D → D → D) (leaf : Row → List Bool → D)
    (saltBits : Nat)

abbrev Batches (H D : Type) := H → Level → List D → List Nat → Queried D → Prop
variable (possible : Batches H D)

/-- The key records what is fixed when a cap is sent. -/
def Consistent : Prop :=
  ∀ h lv cap, Verity.Commitment.Binding (Oracle.Reads fun is xs => ∃ o, possible h lv cap is o ∧
    paths node leaf saltBits lv cap is o = true ∧ o.rows = xs)

def Realizes (table : H → Level → List D → Codeword) : Prop :=
  ∀ h lv cap, (table h lv cap).length = 2^lv.d ∧
    ∀ ⦃is o⦄, possible h lv cap is o → paths node leaf saltBits lv cap is o = true →
      Oracle.query lv.d (table h lv cap) is = some o.rows

theorem consistent_iff :
    Consistent node leaf saltBits possible ↔ ∃ table, Realizes node leaf saltBits possible table := by
  constructor
  · intro ok
    have one := fun h (lv : Level) cap => (paths_table_iff node leaf saltBits (2^lv.lanes) lv cap
      (possible h lv cap) lv.cap_le).mp (ok h lv cap)
    exact ⟨fun h lv cap => Classical.choose (one h lv cap),
      fun h lv cap => Classical.choose_spec (one h lv cap)⟩
  · rintro ⟨table,r⟩ h lv cap
    exact (paths_table_iff node leaf saltBits (2^lv.lanes) lv cap (possible h lv cap)
      lv.cap_le).mpr ⟨_,r h lv cap⟩

def Covered (key : Nat → H) (levels : List (Level × List D × List Nat)) (os : Openings D) : Prop :=
  ∀ e ∈ levels.zipIdx, possible (key e.2) e.1.1 e.1.2.1 e.1.2.2 (os.getD e.2 ⟨[],[],[]⟩)

variable (table : H → Level → List D → Codeword)
  (real : Realizes node leaf saltBits possible table)

include real in
theorem read_of_paths (key : Nat → H) (caps : List (List D))
    (qs : List (Level × List Nat)) (os : Openings D)
    (n : caps.length = qs.length) (m : qs.length = os.length) :
    let levels := (caps.zip qs).map fun (a,l,is) => (l,a,is)
    Covered possible key levels os →
    opened node leaf saltBits (fun _ lv => 2^lv.lanes) levels os = true →
    read (fun _ lv => Oracle.query lv.d)
      (levels.zipIdx.map fun (e,i) => table (key i) e.1 e.2.1) qs = some (os.map values) := by
  intro levels cover ok
  apply read_of_queries _ _ _ (by simp [levels,n]) m
  intro t lv is o mem
  obtain ⟨i,hi,e⟩ := List.getElem_of_mem mem
  simp only [List.getElem_zip,List.getElem_map,List.getElem_zipIdx,Prod.mk.injEq,Nat.zero_add] at e
  have h : i < levels.zipIdx.length := by simpa [levels,n,m] using hi
  have found := List.getElem_mem h
  have use := cover _ found
  have pass := List.all_eq_true.mp ok _ found
  have ho : i < os.length := by simpa [levels,n,m] using hi
  simp only [levels,List.getElem_zipIdx,List.getElem_map,List.getElem_zip,Nat.zero_add,
    List.getD_eq_getElem?_getD,List.getElem?_eq_getElem ho,Option.getD_some] at use pass
  obtain ⟨⟨rfl,hq⟩,rfl⟩ := e
  simp only [levels,List.getElem_map,List.getElem_zip]
  rw [hq] at use pass ⊢
  exact ⟨(real _ _ _).2 use pass,pathsAt_width node leaf saltBits _ _ _ _ _ pass⟩

def after (key : Nat → H) (sch : List Level) (fs : List (Fold D E)) (i : Nat) : Codeword :=
  table (key (i+1)) (sch.getD (i+1) noLevel) ((fs.map (·.cap)).getD i [])

omit [DecidableEq D] in
private theorem tables_eq (key : Nat → H) (sch : List Level) (cap : List D)
    (fs : List (Fold D E)) (c : OpeningCoins E)
    (pos : 0 < sch.length) (hf : fs.length = sch.length-1) (hc : c.folds.length = sch.length-1) :
    ((checkedLevels low sch cap fs c).zipIdx.map fun (e,i) => table (key i) e.1 e.2.1) =
      table (key 0) (sch.getD 0 noLevel) cap ::
        (replace (after table key sch fs) fs).map (·.cap) := by
  apply List.ext_getElem
  · simp [checkedLevels,replace,hf,hc]
    omega
  · intro i hi hj
    have h : i < sch.length := by simp [replace,hf] at hj; omega
    simp only [checkedLevels,List.getElem_map,List.getElem_zipIdx,List.getElem_zip,Nat.zero_add]
    cases i with
    | zero => simp [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem h]
    | succ i =>
      have hx : i < fs.length := by omega
      simp [replace,withTable,after,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem h,
        List.getElem?_eq_getElem hx]

variable {S : Constraints}
include real in
theorem readsFrom_of_paths (key : Nat → H) (cap : List D)
    (r : RepetitionResponse D E E S) (c : RepetitionCoins E S) (os : Openings D)
    (hf : r.opening.folds.length = (schedule S.m).length-1)
    (hc : c.opening.folds.length = (schedule S.m).length-1)
    (ho : os.length = (schedule S.m).length-1+1) :
    let sch := schedule S.m
    let levels := checkedLevels low sch cap r.opening.folds c.opening
    Covered possible key levels os →
    opened node leaf saltBits (fun _ lv => 2^lv.lanes) levels os = true →
    ReadsFrom low (table (key 0) (sch.getD 0 noLevel) cap)
      (after table key sch r.opening.folds) r c os := by
  intro sch levels cover ok
  have pos : 0 < sch.length := by
    simp only [sch,schedule,List.length_map,List.length_range,levelsAt]
    split_ifs <;> omega
  unfold ReadsFrom
  rw [← tables_eq low table key sch cap _ c.opening pos hf hc]
  unfold levels at cover ok
  rw [checked_requests low sch cap _ c.opening pos hf hc] at cover ok ⊢
  exact read_of_paths node leaf saltBits possible table real key _ _ _
    (by rw [List.length_cons,List.length_map,hf,requests_length low sch c.opening hc])
    ((requests_length low sch c.opening hc).trans ho.symm) cover ok

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (packing : Packing E) (ω : Nat → E)

include real in
private theorem check_reads (key : Nat → H) (cap : List D) (links : Fin (2*S.regions.length) → Claim E E S)
    (r : RepetitionResponse D E E S) (c : RepetitionCoins E S) (os : Openings D)
    (cover : Covered possible key (checkedLevels low (schedule S.m) cap r.opening.folds c.opening) os)
    (pass : Plain.check lagrange skip pinned packing ω node leaf saltBits low S cap links r c os = true) :
    ReadsFrom low (table (key 0) ((schedule S.m).getD 0 noLevel) cap)
      (after table key (schedule S.m) r.opening.folds) r c os := by
  simp only [Plain.check_eq,checkRepetition_eq,checkOpening_levels,Bool.and_eq_true] at pass
  obtain ⟨⟨⟨⟨shape,paths⟩,_⟩,_⟩,_⟩ := pass
  obtain ⟨hf,hc,ho,_⟩ := checkFrom_shapes ω low packing.pack _ _ _ _ _ _ _ _ _ _ shape
  unfold levelsOf at paths
  rw [checkFrom_levels] at paths
  exact readsFrom_of_paths low node leaf saltBits possible table real key cap r c os hf hc ho cover paths

include real in
/-- Both repetitions use one initial table. Every later table is selected
by its own history and cap. The original challenge record is unchanged. -/
theorem accepts_of_replay (m : SessionResponse D E E S) (c : SessionCoins E S)
    (a b : Nat → H) (shared : a 0 = b 0)
    (left : Covered possible a (checkedLevels low (schedule S.m) m.root m.first.opening.folds
      c.first.opening) m.openings.1)
    (right : Covered possible b (checkedLevels low (schedule S.m) m.root m.second.opening.folds
      c.second.opening) m.openings.2)
    (pass : Plain.replay lagrange skip pinned packing ω node leaf saltBits low S m c = true) :
    accepts lagrange skip pinned packing ω low S
      ⟨table (a 0) ((schedule S.m).getD 0 noLevel) m.root,
       interpret (after table a (schedule S.m) m.first.opening.folds) m.first,
       interpret (after table b (schedule S.m) m.second.opening.folds) m.second⟩ c = true := by
  have ok := pass
  rw [Plain.replay_checks] at ok
  simp only [Bool.and_eq_true] at ok
  obtain ⟨l,r⟩ := ok
  have h := check_reads (S := S) low node leaf saltBits possible table real lagrange skip pinned packing ω
  have x := h a m.root _ m.first c.first m.openings.1 left l
  have y := h b m.root _ m.second c.second m.openings.2 right r
  rw [← shared] at y
  rw [replay_eq_of_reads ω low lagrange skip pinned packing node leaf saltBits m c _ _ _ x y] at pass
  simp only [Bool.and_eq_true] at pass
  exact pass.1.1

end Constructions.FlockTyped.IOP
