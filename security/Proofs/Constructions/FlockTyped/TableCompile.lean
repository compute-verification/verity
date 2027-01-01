module

public import Proofs.Constructions.FlockTyped.TableSchedule
public import Proofs.Constructions.FlockTyped.Completeness

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Common

variable {D E : Type} [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
    (salt : Nat)

private def later (fs : List (Fold Row E)) (i : Nat) :=
  ((fs[i]?).map (·.cap)).getD []

private theorem replace_headers (sch : List Level) (tape : List Bool) (fs : List (Fold Row E)) :
    replace (later fs) (headers node leaf salt sch tape 0 fs) = fs := by
  apply List.ext_getElem
  · simp [replace,headers]
  · intro i hi hj
    simp [replace,headers,withTable,later,hj]

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq D]
    (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (packing : Packing E) (ω : Nat → E) (low : E → Nat)
    (S : Constraints)
local notation "sch" => (schedule S.m)
local notation "makeTree" => (prepareTree node leaf)

/-- The compilation may change the representation of every codeword.
Only dimensions matter. No honest computation or passing check is assumed. -/
theorem check_compiled (rootTape tape : List Bool)
    (first : ((sch).map fun lv => 2^lv.d * salt).sum ≤ rootTape.length)
    (rest : ((sch).map fun lv => 2^lv.d * salt).sum ≤ tape.length)
    (initial : Codeword) (links : Fin (2 * S.regions.length) → Claim E E S)
    (r : RepetitionResponse Row E E S) (c : RepetitionCoins E S)
    (size : Fits sch initial r.opening.folds) (fit : c.opening.folds.length = (sch).length-1) :
    let root := publish node leaf salt sch rootTape 0 initial
    let out := compileRepetitionM (M := Id) salt low makeTree Merkle.Tree.cap answersAt sch tape root c r
    Plain.check lagrange skip pinned packing ω node leaf salt low S root.cap links out.2 c out.1 =
    check lagrange skip pinned packing ω low (fun _ lv => Oracle.query lv.d) sch S initial links r c := by
  intro root out
  have len := size.1
  simp only [List.length_cons,List.length_map] at len
  have n : r.opening.folds.length = (rounds sch c.opening).length := by
    simp [rounds,fit]; omega
  let gs := root :: trees node leaf salt sch tape 0 r.opening.folds
  let fs := headers node leaf salt sch tape 0 r.opening.folds
  have layout : out =
      (batches gs (requests low sch c.opening),⟨r.zerocheck,r.lincheck,r.ringSwitch,
        ⟨r.opening.value,r.opening.first,fs,r.opening.last,r.opening.word⟩⟩) := by
    have hit := opening_layout node leaf salt sch tape low root c.opening r.opening n
    exact congrArg (fun a => (a.1,(⟨r.zerocheck,r.lincheck,r.ringSwitch,a.2⟩ :
      RepetitionResponse D E E S))) hit
  generalize out = out' at layout ⊢
  have folds : out'.2.opening.folds = fs := by rw [layout]
  obtain ⟨rows,paths⟩ := schedule_batches node leaf salt low sch rootTape tape initial r.opening.folds
    c.opening size fit first rest
  have os : out'.1 = batches gs (requests low sch c.opening) := by rw [layout]
  have same : ReadsFrom low initial (later r.opening.folds) out'.2 c out'.1 := by
    rw [ReadsFrom,folds,os]
    unfold fs
    rw [replace_headers]
    exact rows
  have restored : interpret (later r.opening.folds) out'.2 = r := by
    rw [layout]
    simp only [interpret,fs,replace_headers]
  rw [check_eq_of_reads ω low lagrange skip pinned packing node leaf salt _ _ _ _ _ _ _ same,restored]
  have auth : authenticates ω low lagrange skip pinned packing node leaf salt root.cap links out'.2 c out'.1 = true := by
    unfold authenticates levelsOf
    dsimp only
    rw [checkFrom_levels,folds,checked_requests low sch _ _ _ (by omega)
      (by simp [fs,headers];omega) fit,os]
    have caps : root.cap :: fs.map (·.cap) = gs.map Merkle.Tree.cap := by
      simp [gs,fs,trees,headers,Function.comp_def]
    rw [caps]
    exact paths
  rw [auth,Bool.and_true]

end Constructions.FlockTyped.IOP
