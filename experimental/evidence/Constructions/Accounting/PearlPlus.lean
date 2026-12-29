module

import all Init.Data.String.Defs
public import evidence.Constructions.Accounting.PearlPlusOutput
public import security.Proofs.Correspondence
public import verity.protocols.Encoding

/-! The input bits checked by the reference Pearl+ verifier. Only the last
step assumes anything about the actual prover circuit. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.PearlPlus
open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words
open Properties.Pouw.PearlPlus Flock.HmRow

/-- The local variable `joined` in Words.leaf. In each 32-column chunk
the formed products precede the peeled words. Neither array is served Y. -/
def payload (ch : Checked) : ByteArray :=
  (ch.c.zip ch.u).foldl (fun acc (crow, urow) =>
    (List.range ((crow.size + CHUNK - 1) / CHUNK)).foldl (fun acc h =>
      acc ++ le32s (crow.extract (CHUNK * h) (CHUNK * h + CHUNK)) ++
        le32s (urow.extract (CHUNK * h) (CHUNK * h + CHUNK))) acc) ByteArray.empty

/-- The inner messages only. The last message hashes their digests. -/
def segments (b : ByteArray) := (segHashed b).dropLast

def digest (b : ByteArray) :=
  Flock.Sha512.hash ((segments b).foldl
    (fun acc msg => acc ++ Flock.Sha512.hash msg) (rowPrefixSeg (8 * b.size)))

theorem leaf_payload (ch : Checked) : leaf ch = digest (payload ch) := by
  change segDigest (8 * (payload ch).size) (payload ch) = _
  simp only [digest, segments, segHashed, List.dropLast_concat, List.foldl_map, segDigest]

/-- Follow the run's own plan to one requested tile. An over-bound
tile can pass the run but receives no credit under the uncredited rule. -/
theorem requested_tile (i : Input) (opener : Nat → Nat → Except String TileOpening)
    (pl : Plan) (pi tid : Nat) (one : (check i opener).accept = true)
    (plan_ok : (check i opener).plan = some pl) (requested : (pi,tid) ∈ pl.todo) :
    ∃ p o bound pos rows cols ops ch,
      pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧
      (bound = none ∨ i.overInertBound = .uncredited) ∧
      checkTile p (noiseOf p tid) tid o = (match bound with
        | none => .pass | some why => .overInertBound why) ∧
      p.tile? tid = some (pos,rows,cols) ∧
      let r := p.records[pos]!
      let u := r.matmul
      o.a.map (·.position) = rows ∧ o.b.map (·.position) = cols ∧
      o.a.all (opens (rowsDomain (activationBinding p.salt u.index) u.index u.m HM96 false)
        p.rootsA[pos]! PouwCommit.ROW_SCHEMA) ∧
      o.b.all (opens (rowsDomain (weightBinding u.weight) (-2) u.n HM96 false)
        ((p.weightRoots.lookup u.weight).getD ByteArray.empty) PouwCommit.ROW_SCHEMA) ∧
      formed p (noiseOf p tid) rows cols u o = .ok (ops,ch) ∧
      o.leaf.position = tid ∧
      opens (transcriptDomain p.salt p.weightsRoot p.count HM96) p.transcriptRoot TILE_SCHEMA o.leaf ∧
      digest (payload ch) = openedValue o.leaf.value ∧
      Rule.inertBoundCheck p.scheme r rows cols ops = .ok bound ∧
      (hasCreditedCell r → ∃ root ys, p.yRoots[pos]! = some root ∧ o.y = .ok ys ∧
        ys.map (·.position) = rows.filter (· < r.realRows) ∧
        ys.all (opens (rowsDomain (yBinding p.salt u.index) u.index r.realRows HM96 false)
          root PouwCommit.ROW_SCHEMA) ∧
        ∀ row ∈ (ys.map fun y => words32 (openedValue y.value)).zipIdx, ∀ col ∈ cols.zipIdx,
          row.1[col.1]? = some (Pouw.PearlC.unscale ch.u[row.2]![col.2]! ops.a.alpha[row.2]!
            ops.b.alpha[col.2]! <<< 16)) := by
  obtain ⟨q,hplan,hq,_,_,_,all⟩ := acceptMeans i opener one
  cases Option.some.inj (hq.symm.trans plan_ok)
  obtain ⟨p,o,hp,ho,ok⟩ := all pi tid requested
  obtain ⟨bound,mode,outcome⟩ : ∃ bound : Option String,
      (bound = none ∨ i.overInertBound = .uncredited) ∧
      checkTile p (noiseOf p tid) tid o = (match bound with
        | none => .pass | some why => .overInertBound why) := by
    rcases ok with pass | ⟨mode,why,over⟩
    · exact ⟨none,.inl rfl,pass⟩
    · exact ⟨some why,.inr mode,over⟩
  obtain ⟨pos,rows,cols,ops,ch,tile,ra,rb,index,a,b,root,words,leaf_ok,_,cap,output⟩ :=
    tileAcceptMeans p (noiseOf p tid) tid o bound outcome
  refine ⟨p,o,bound,pos,rows,cols,ops,ch,hp,ho,mode,outcome,tile,ra,rb,a,b,words,index,root,
    (leaf_payload ch).symm.trans leaf_ok,cap,?_⟩
  intro credit
  obtain ⟨_,_,loaded⟩ := mapM_ok_mem (planMeans i pl hplan).2.1 p (List.mem_of_getElem? hp)
  obtain ⟨yRoot,hy⟩ := loaded_output loaded pos (tile?_pos tile) credit
  obtain ⟨ys,opened,real,verified,correct⟩ := output yRoot hy
  exact ⟨yRoot,ys,hy,opened,real,verified,output_eq _ _ _ _ _ correct⟩

private theorem prefix_size (j n m : Nat) : (segmentPrefix j n m).size = 128 := by
  have size (x : Nat) : (be64 x).size = 8 := by simp [be64, ByteArray.size]
  simp only [segmentPrefix, Flock.Hm96.pad, ByteArray.size_append, size]
  rfl

/-- The same address works for a short last segment. -/
theorem byte_in_segment (b : ByteArray) (i : Nat) (hi : i < b.size) :
    ((segments b)[i / 1024]?).bind (fun msg => msg[128 + i % 1024]?) = some b[i] := by
  let s := (segShape (8*b.size)).1
  let j := i / 1024
  have hj : j < s.size := by
    simp only [s,segShape,Array.size_map,Array.size_range,ROW_SEG_BITS,j]
    omega
  have len : s[j]!.1 = min (8*b.size - 8192*j) 8192 := by
    rw [getElem!_pos s j hj]
    simp [s,segShape,ROW_SEG_BITS]
  let a := segmentPrefix j s.size s[j]!.1
  let part := b.extract (1024*j) (1024*j + (s[j]!.1+7)/8)
  have ha : a.size = 128 := prefix_size ..
  have hb : i%1024 < part.size := by
    rw [show part.size = _ from ByteArray.size_extract,len]
    unfold j
    omega
  have h : 128 + i%1024 < (a ++ part).size := by rw [ByteArray.size_append,ha]; omega
  simp only [segments,segHashed,List.dropLast_concat]
  rw [List.getElem?_map, getElem?_pos _ _ (by simpa using hj), List.getElem_range]
  change (a ++ part)[128 + i%1024]? = _
  rw [getElem?_pos (a ++ part) (128 + i%1024) h, ByteArray.getElem_append_right (by omega),ByteArray.getElem_extract]
  congr 1
  congr 1
  unfold j
  omega

/-- Q includes all earlier queries. For the queries in scope, wire gives
the ordered inputs in the actual circuit. A cached or externally supplied
digest may leave a nominated segment without such a query. -/
theorem materialized_or_external {G I : Type} (ch : Checked) (τ : G → Bool)
    (pos : I → Fin (8 * (payload ch).size)) (Q : List ByteArray)
    (inScope : ByteArray → Prop) (wire : ByteArray → Nat → Fin 8 → Option G)
    (prior : ∀ m ∈ segments (payload ch), m ∈ Q)
    (observed : ∀ m ∈ Q, inScope m → ∀ j byte, m[j]? = some byte →
      ∀ t : Fin 8, (wire m j t).map τ = some (byte.toBitVec.getLsbD t.val)) :
    (∃ i m, (segments (payload ch))[(pos i).val / 8 / 1024]? = some m ∧ m ∈ Q ∧ ¬inScope m) ∨
    Materialized τ (Bits.ofBytes (payload ch) ∘ pos) (fun i =>
      let b := (pos i).val / 8
      (segments (payload ch))[b / 1024]?.bind fun m =>
        wire m (128 + b % 1024) ⟨(pos i).val % 8, by omega⟩) := by
  apply Classical.or_iff_not_imp_left.mpr
  intro covered i
  dsimp only
  have h := byte_in_segment (payload ch) ((pos i).val / 8) (by have := (pos i).isLt; omega)
  cases e : (segments (payload ch))[(pos i).val / 8 / 1024]? with
  | none => simp [e] at h
  | some m =>
    rw [e] at h
    have mem := prior m (List.mem_of_getElem? e)
    have inside : inScope m := Classical.byContradiction fun out => covered ⟨i,m,e,mem,out⟩
    exact observed m mem inside _ _ h ⟨(pos i).val % 8, by omega⟩

end Verity.PearlPlus
