module
public import Proofs.Constructions.FlockTyped.TableBatches
public import Proofs.Constructions.FlockTyped.OracleReads
public import Proofs.Constructions.FlockTyped.OpeningAsk

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Common

variable {E D : Type}

def Fits (sch : List Level) (initial : Codeword) (fs : List (Fold Row E)) : Prop :=
  let ts := initial :: fs.map (·.cap)
  ts.length = sch.length ∧ ∀ i (h : i < sch.length), Sized sch[i] (ts.getD i [])

variable [DecidableEq D] [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
    (salt : Nat) (low : E → Nat) (sch : List Level) (rootTape tape : List Bool)

theorem schedule_batches (initial : Codeword) (fs : List (Fold Row E)) (c : OpeningCoins E)
    (size : Fits sch initial fs) (fit : c.folds.length = sch.length-1)
    (first : (sch.map fun lv => 2^lv.d * salt).sum ≤ rootTape.length)
    (later : (sch.map fun lv => 2^lv.d * salt).sum ≤ tape.length) :
    let ts := initial :: fs.map (·.cap)
    let gs := publish node leaf salt sch rootTape 0 initial :: trees node leaf salt sch tape 0 fs
    let qs := requests low sch c
    let os := batches gs qs
    let levels := ((gs.map Merkle.Tree.cap).zip qs).map fun (a,l,is) => (l,a,is)
    read (fun _ lv => Oracle.query lv.d) ts qs = some (os.map values) ∧
      opened node leaf salt (fun _ lv => 2^lv.lanes) levels os = true := by
  intro ts gs qs
  have len : ts.length = sch.length := size.1
  have pos : 0 < sch.length := by rw [← len]; exact Nat.zero_lt_succ _
  have ng : gs.length = sch.length := by simp [gs,trees,← len,ts]
  have nq : qs.length = sch.length := by
    simp only [qs,requests_by_level low sch c pos fit,List.length_map,List.length_zipIdx]
  apply batches_correct node leaf salt ts gs qs (len.trans nq.symm) (ng.trans nq.symm)
  intro i hi
  have h : i < sch.length := by rwa [← nq]
  have ht : i < ts.length := by rwa [len]
  have a : Sized sch[i] ts[i] := by
    have := size.2 i h
    change Sized sch[i] (ts.getD i []) at this
    simpa [List.getD_eq_getElem?_getD,ht] using this
  have t := requests_by_level low sch c pos fit
  have q : qs[i] = (sch[i],positions low sch[i] ((c.folds.map (·.query)).getD i c.query).queries) := by
    simp [qs,t]
  dsimp only
  rw [q]
  refine ⟨a,positions_lt low _ _,?_⟩
  let bits := if i = 0 then rootTape else tape
  have enough : (sch.map fun lv => 2^lv.d * salt).sum ≤ bits.length := by
    unfold bits
    split <;> assumption
  refine ⟨saltsAt salt sch bits i,?_,saltsAt_bits salt sch bits i h enough,?_⟩
  · simp [saltsAt_length,List.getD_eq_getElem?_getD,h]
  · cases i with
    | zero =>
      simp [gs,publish,publishM,bits,ts,List.getD_eq_getElem?_getD,h]
    | succ j =>
      simp [gs,trees,publish,publishM,bits,ts,List.getD_eq_getElem?_getD,h]

end Constructions.FlockTyped.IOP
