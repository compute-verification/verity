module
public import constructions.FlockTyped.FrameSizes
public import Proofs.Constructions.FlockTyped.OpeningLengths
public import Proofs.Constructions.FlockTyped.OpeningPhaseLaw

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

namespace Frame

private theorem column {X : Type} (f : Format X) (k n : Nat)
    (width : ∀ x, (f.write x).length = k) (xs : List (List X))
    (len : ∀ i (h : i < xs.length), xs[i].length = n) :
    ((Format.list (Format.list f)).write xs).length = blockBits (blockBits k n) xs.length := by
  have h : (xs.map (Format.list f).write).map List.length =
      List.replicate xs.length (blockBits k n) := by
    apply List.ext_getElem
    · simp
    · intro i hi _
      simp only [List.length_map] at hi
      simp [length_list f k width,len i hi,blockBits]
  simp only [Format.list,List.length_append,List.length_replicate,List.length_cons,List.length_flatten] at h ⊢
  rw [h,List.sum_replicate]
  simp [blockBits]

variable {D : Type} [DecidableEq D] (digest : Codec D) (db : Nat)
    (dw : ∀ x, (digest.encode x).length = db)
    (node : D → D → D) (leaf : List Word → List Bool → D) (salt : Nat)

include dw in
theorem levelBits_eq (lv : Level) (cap : List D) (is : List Nat) (o : Queried D)
    (size : is.length = lv.queries) (ok : paths node leaf salt lv cap is o = true) :
    cap.length = 2^lv.cap ∧
    ((Format.queried (Format.paths digest db)).write o).length = levelBits db salt lv := by
  simp only [paths,pathsAt,Bool.and_eq_true,beq_iff_eq] at ok
  obtain ⟨⟨⟨⟨hc,hr⟩,hs⟩,hp⟩,pass⟩ := ok
  have dims (i : Nat) (hi : i < is.length) :
      (o.rows[i]'(by omega)).length = 2^lv.lanes ∧
      (o.paths[i]'(by omega)).length = lv.d - lv.cap ∧
      (o.salts[i]'(by omega)).length = salt := by
    have h := List.getElem_mem (l := is.zip (o.rows.zip (o.salts.zip o.paths))) (n := i) (by simp; omega)
    have good := List.all_eq_true.mp pass _ h
    simp only [List.getElem_zip,opens,Bool.and_eq_true,beq_iff_eq] at good
    exact ⟨good.1.1.1,good.1.1.2,good.1.2⟩
  refine ⟨hc,?_⟩
  have word : ∀ x, (Format.word.write x).length = 128 := length_writeVector Format.bit 1 (fun _ => rfl) 128
  simp only [Format.queried,Function.comp_def,Format.map,Format.pair,List.length_append,Format.rows_eq,Format.salts_eq,
    Format.words_eq,Format.bits_eq,Format.paths_eq,Format.fixedList,Format.fields_eq]
  rw [column Format.word 128 (2^lv.lanes) word _ (fun i hi => (dims i (by omega)).1),
    column Format.bit 1 salt (fun _ => rfl) _ (fun i hi => (dims i (by omega)).2.2),
    column (Format.fixed digest db) db (lv.d-lv.cap) dw _ (fun i hi => (dims i (by omega)).2.1),
    hr,hs,hp,size]
  rfl

include dw in
theorem answersBits_eq (caps : List (List D)) (rs : List (Level × List Nat)) (os : Openings D)
    (len : caps.length = rs.length) (count : os.length = rs.length)
    (sizes : ∀ x ∈ rs, x.2.length = x.1.queries)
    (ok : opened node leaf salt (fun _ lv => 2^lv.lanes)
      ((caps.zip rs).map fun (a,l,is) => (l,a,is)) os = true) :
    caps.map List.length = rs.map (fun x => 2^x.1.cap) ∧
    ((Format.queries digest db).write os).length = answersBits db salt (rs.map Prod.fst) := by
  have each (i : Nat) (hi : i < rs.length) :
      (caps[i]'(by omega)).length = 2^rs[i].1.cap ∧
      ((Format.queried (Format.paths digest db)).write (os[i]'(by omega))).length =
        levelBits db salt rs[i].1 := by
    have h := List.getElem_mem
      (l := ((caps.zip rs).map fun (a,l,is) => (l,a,is)).zipIdx) (n := i) (by simp [len,hi])
    have good := List.all_eq_true.mp ok _ h
    simp only [List.getElem_zipIdx,List.getElem_map,List.getElem_zip,List.getD_eq_getElem?_getD,
      Nat.zero_add,List.getElem?_eq_getElem (show i < os.length by omega),Option.getD_some] at good
    exact levelBits_eq digest db dw node leaf salt _ _ _ _ (sizes _ (List.getElem_mem hi)) good
  constructor
  · apply List.ext_getElem
    · simp [len]
    · intro i hi hj
      simp only [List.getElem_map]
      exact (each i (by simpa using hj)).1
  · have h : (os.map (Format.queried (Format.paths digest db)).write).map List.length =
        (rs.map Prod.fst).map (levelBits db salt) := by
      apply List.ext_getElem
      · simp [count]
      · intro i hi hj
        simp only [List.getElem_map]
        exact (each i (by simpa using hj)).2
    rw [Format.queries_eq]
    simp only [Format.list,List.length_append,List.length_replicate,List.length_cons,List.length_flatten,
      h,answersBits,count,List.length_map]

variable {E : Type} (coin : Codec E) (bits : Nat) (width : ∀ x, (coin.encode x).length = bits)

private theorem copies {X : Type} (n : Nat) (x : X) :
    (List.replicate n [x]).flatten = List.replicate n x := by
  induction n <;> simp_all [List.replicate_succ]

include dw width
omit [DecidableEq D] in
theorem foldBits_eq (m l : Nat) (f : Fold D E)
    (rs : f.rounds.length = lanesAt m l) (cap : f.cap.length = 2^(levelAt m (l+1)).cap) :
    ((foldPhase coin bits digest db m l).messages f).map List.length = foldBits bits db m l := by
  have tail : f.rounds.length - (lanesAt m l - 1) = 1 := by have := lanesAt_pos m l; omega
  simp only [foldPhase,lanesPhase,Phase.rounds,closePhase,samplePhase,Phase.messages,
    List.map_append,List.map_flatten,List.map_ofFn,Function.comp_def,List.map_cons,List.map_nil,
    Format.fixedList,Format.fields_eq,Format.pair,List.length_append,
    length_list _ _ (length_said coin bits width),length_list _ db (show ∀ x,
      ((Format.fixed digest db).write x).length = db from dw),
    length_said coin bits width,length_number coin bits width,List.length_drop,tail,cap,
    List.ofFn_const,List.nil_append,List.append_nil,copies,foldBits,foldFrames,tailBits,blockBits]
  rfl

omit [DecidableEq D] in
theorem openingBits_eq (m : Nat) (o : OpeningResponse D E)
    (len : o.folds.length = levelsAt m - 1) (ls : o.last.length = 4)
    (ws : o.word.length = 2^(lastCols m + 1))
    (rs : ∀ i (hi : i < o.folds.length), o.folds[i].rounds.length = lanesAt m i)
    (cap : ∀ i (hi : i < o.folds.length), o.folds[i].cap.length = 2^(levelAt m (i+1)).cap) :
    (openingMessages coin bits digest db m o).map List.length = openingBits bits db m := by
  have hh : ((Phase.list (List.range (levelsAt m - 1)) (foldPhase coin bits digest db m)).messages
      o.folds).map List.length = (List.range (levelsAt m - 1)).flatMap (foldBits bits db m) := by
    rw [Phase.messages,List.map_flatMap,List.flatMap_def,List.flatMap_def]
    apply congrArg List.flatten
    apply List.ext_getElem
    · simp [len]
    · intro i hi hj
      simp only [List.length_map,List.length_range] at hj
      simp only [List.getElem_map,List.getElem_zip,List.getElem_range]
      exact foldBits_eq digest db dw coin bits width m i _ (rs i (by omega)) (cap i (by omega))
  simp only [Phase.messages] at hh
  simp only [openingMessages,openingPhase,lastPhase,lanesPhase,Phase.rounds,Phase.messages,
    List.map_append,List.map_flatten,List.map_ofFn,Function.comp_def,List.map_cons,List.map_nil,
    Format.fields_eq,Format.pair,List.length_append,hh,
    length_list _ _ (length_said coin bits width),length_list _ _ (length_number coin bits width),
    length_said coin bits width,length_number coin bits width,List.length_drop,ls,ws,List.ofFn_const,
    List.nil_append,List.append_nil,copies,openingBits,openingFrames,tailBits,blockBits,List.append_assoc]
  rfl

end Frame
end Constructions.FlockTyped
