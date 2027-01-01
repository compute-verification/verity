module
public import constructions.FlockTyped.Compile
public import constructions.FlockTyped.Read

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Common
variable {E D : Type} [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
  (saltBits : Nat) (sch : List Level) (tape : List Bool)

def trees (l : Nat) (fs : List (Fold Row E)) : List (Committed D) :=
  fs.zipIdx l |>.map fun (f,i) => publish node leaf saltBits sch tape (i+1) f.cap

def headers (l : Nat) (fs : List (Fold Row E)) : List (Fold D E) :=
  fs.zipIdx l |>.map fun (f,i) =>
    ⟨f.rounds,(publish node leaf saltBits sch tape (i+1) f.cap).cap,f.samples,f.batch⟩

omit [Inhabited D] in
def batches (ts : List (Committed D)) (rs : List (Level × List Nat)) : Openings D :=
  (ts.zip rs).map fun (t,lv,is) => answersAt t lv is

private theorem consume_layout (qs : List (Level × List Nat)) (last : Level × List Nat)
    (fs : List (Fold Row E)) (count : qs.length = fs.length)
    (l : Nat) (root : Committed D) (pre : List (Fold D E)) (os : Openings D) :
    let step := consumeRequestM (M := Id) saltBits (prepareTree node leaf) Merkle.Tree.cap answersAt sch tape
    let acc := ((qs.zipIdx l).zip fs).foldl (fun a x => step a x.1 x.2) (root,pre,os)
    acc.2.1 = pre ++ headers node leaf saltBits sch tape l fs ∧
    acc.2.2 ++ [answersAt acc.1 last.1 last.2] =
      os ++ batches (root :: trees node leaf saltBits sch tape l fs) (qs ++ [last]) := by
  induction qs generalizing fs root l pre os with
  | nil =>
    cases fs with
    | nil => simp [headers,trees,batches]
    | cons => simp at count
  | cons q qs ih =>
    cases fs with
    | nil => simp at count
    | cons f fs =>
      let next := publish node leaf saltBits sch tape (l+1) f.cap
      have h := ih fs (Nat.succ.inj count) (l+1) next
        (pre ++ [⟨f.rounds,next.cap,f.samples,f.batch⟩]) (os ++ [answersAt root q.1 q.2])
      rcases q with ⟨lv,is⟩
      simpa only [List.zipIdx_cons,List.zip_cons_cons,List.foldl_cons,List.cons_append,List.map_cons,
        headers,trees,batches,List.append_assoc,List.singleton_append,List.nil_append,next] using! h

theorem opening_layout (low : E → Nat) (root : Committed D) (c : OpeningCoins E)
    (r : OpeningResponse Row E) (count : r.folds.length = (rounds sch c).length) :
    compileOpening node leaf saltBits low sch tape root c r =
      (batches (root :: trees node leaf saltBits sch tape 0 r.folds) (requests low sch c),
       ⟨r.value,r.first,headers node leaf saltBits sch tape 0 r.folds,r.last,r.word⟩) := by
  let qs := (rounds sch c).map fun (l,fc) => requestAt low sch l fc.query
  let last := requestAt low sch (sch.length-1) c.query
  have h := consume_layout node leaf saltBits sch tape qs last r.folds
    (by simpa only [qs,List.length_map] using count.symm) 0 root [] []
  simp only [List.nil_append] at h
  simp only [compileOpening,compileOpeningM,compileReadsM,show requests low sch c = qs ++ [last] from rfl,
    List.dropLast_concat,List.getLast_concat,List.foldl_eq_foldlM] at *
  simp only [bind,pure] at *
  erw [h.1,h.2]

end Constructions.FlockTyped.IOP
