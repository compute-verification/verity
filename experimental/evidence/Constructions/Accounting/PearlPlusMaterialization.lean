module

public import evidence.Constructions.Accounting.PearlPlus
public import Proofs.Properties.Pouw.PearlPlus.Open

/-! Trace a requested tile back to the prover's hash inputs. The root and
query history must be fixed before sampling. Only the verifier's actual checks
matter. The probability of a later query hitting a target is a separate
question, as is the interpretation of the history on the prover's machine. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.PearlPlus
open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words
open Properties.Pouw.PearlPlus Flock.Hm96.Default512

/-- Targets determined before sampling. A digest can occur literally in
an earlier message, or under the HM96 mask with both messages present.
Neither the sampled index nor the verifier's recomputation enters here. -/
def Target (root : ByteArray) (Q : List ByteArray) (y : ByteArray) : Prop :=
  y = root ∨ (∃ m ∈ Q, y.data.toList <:+: m.data.toList) ∨
    (y.size = 64 ∧ ∃ s : ByteArray, s.size = HM96_SALT ∧
      saltPrefix ++ s ∈ Q ∧ leafPrefix ++ commitString y s ∈ Q)

variable {root : ByteArray} {Q : List ByteArray}

private theorem frame_target {tag : String} {xs : List ByteArray} {x : ByteArray}
    (prior : frameBytes tag xs ∈ Q) (field : x ∈ xs) : Target root Q x := by
  refine .inr (.inl ⟨_, prior, ?_⟩)
  rw [Properties.Pouw.Commit.frameBytes_data]
  obtain ⟨a,b,rfl⟩ := List.append_of_mem field
  simp only [Properties.Pouw.Commit.framed, List.flatMap_append, List.flatMap_cons]
  exact ((List.infix_append_right.trans List.infix_append_left).trans
    List.infix_append_right).trans List.infix_append_right

/-- Follow the opened path from the root down to its leaf. -/
private theorem leaf_target (d : Domain) (hd : d.hash = .sha512) (r : Nat)
    (lf : ByteArray) (path : List ByteArray)
    (prior : ∀ m ∈ (pfold d path lf r).1, Target root Q (Flock.Sha512.hash m) → m ∈ Q)
    (top : Target root Q (vfold d path lf r).1) : Target root Q lf := by
  rcases List.eq_nil_or_concat path with rfl | ⟨p,s,hp⟩
  · exact top
  rw [hp, List.concat_eq_append, vfold_concat, ← run_nodeMsg, run_sha512 hd] at top
  rw [hp, List.concat_eq_append, pfold_concat, pstep_fst, pfold_snd] at prior
  have prev := prior _ (List.mem_append_right _ (.head _)) top
  apply leaf_target d hd r lf p (fun m h => prior m (List.mem_append_left _ h))
  unfold nodeMsg at prev
  split at prev <;> exact frame_target prev (by simp)
termination_by path.length
decreasing_by simp [hp]

/-- The masked leaf fixes the tile digest via two earlier messages.
The 192-byte salt belongs to the opening, distinct from the work salt. -/
private theorem tile_target {transcript : ByteArray} {d : RowsDomain} {o : LeafOpening}
    (hm : d.hm96 = true) (dg : d.digests = true) (hf : d.frame.hash = .sha512)
    (ok : opens (.ok d) transcript TILE_SCHEMA o = true)
    (fixed : Target root Q transcript)
    (prior : ∀ m ∈ rowsHashed d o, Target root Q (Flock.Sha512.hash m) → m ∈ Q) :
    Target root Q (openedValue o.value) := by
  obtain ⟨_,_,_,lf,hlf,hr⟩ := verify_true (opens_ok ok)
  obtain ⟨_,size,rfl⟩ := leaf_ok hm hlf
  rw [rowsHashed_eq] at prior
  have frame := leaf_target d.frame hf o.position _ o.path
    (fun m h => prior m (List.mem_append_right _ h)) (hr.symm ▸ fixed)
  rw [leaf_run, run_sha512 hf] at frame
  simp only [dg, ↓reduceIte, List.nil_append, List.mem_append, List.mem_cons,
    List.not_mem_nil, or_false] at prior
  have hashed := prior _ (.inl (.inr (.inr rfl))) frame
  have mask := prior _ (.inl (.inr (.inl rfl)))
    (frame_target hashed (by simp [Flock.Hm96.Default512.leaf, treeLeaf]))
  have salt := prior _ (.inl (.inl rfl)) (by
    refine .inr (.inl ⟨_, mask, ?_⟩)
    simp only [commitString, ByteArray.data_append, Array.toList_append]
    exact List.infix_append_right.trans List.infix_append_right)
  simp only [xOf, dg, ↓reduceIte] at mask
  have len : (saltPart o.value).size = HM96_SALT := by
    simp only [saltPart, ByteArray.size_extract, size dg, HM96_SALT]
    rfl
  exact .inr (.inr ⟨by rw [openedValue_size, size dg]; rfl, _, len, salt, mask⟩)

/-- The exact inputs to the separate segment hashes occurred by the
cutoff. The condition excludes only fresh hashes of checked messages
that hit a target fixed at the cutoff. -/
private theorem tile_segments (p : Pass) (o : LeafOpening) (b : ByteArray) (d : RowsDomain)
    (domain : transcriptDomain p.salt p.weightsRoot p.count HM96 = .ok d)
    (opened : opens (transcriptDomain p.salt p.weightsRoot p.count HM96)
      p.transcriptRoot TILE_SCHEMA o = true)
    (checked : digest b = openedValue o.value)
    (fixed : Target root Q p.transcriptRoot)
    (prior : ∀ m ∈ rowsHashed d o ++ segHashed b,
      Target root Q (Flock.Sha512.hash m) → m ∈ Q) :
    ∀ m ∈ segments b, m ∈ Q := by
  rw [domain] at opened
  unfold transcriptDomain at domain
  obtain ⟨hm,dg,hf⟩ := rowsDomain_hm96 domain
  have tile := tile_target hm dg hf opened fixed (fun m h => prior m (List.mem_append_left _ h))
  have hash : Flock.Sha512.hash (segOut (8*b.size) b) = openedValue o.value := by
    simpa only [digest, segments, segHashed_eq, List.dropLast_concat, List.foldl_map,
      segOut, segIn] using checked
  rw [← hash] at tile
  rw [segHashed_eq] at prior
  have outer := prior _ (List.mem_append_right _ (List.mem_append_right _ (.head _))) tile
  intro m h
  simp only [segments,segHashed_eq,List.dropLast_concat] at h
  apply prior m (List.mem_append_right _ (List.mem_append_left _ h))
  refine .inr (.inl ⟨_, outer, ?_⟩)
  obtain ⟨j,hj,rfl⟩ := List.mem_map.mp h
  obtain ⟨a,c,hs⟩ := List.append_of_mem hj
  rw [segOut_data,hs,List.flatMap_append,List.flatMap_cons]
  exact (List.infix_append_left.trans List.infix_append_right).trans List.infix_append_right

private def passParts (p : Pass) : List Part :=
  [.bytes p.transcriptRoot, .bytes p.recordsRoot, .bytes p.salt] ++
    p.yRoots.map fun y => .bytes (y.getD ByteArray.empty)

/-- The input hashed to form the run commitment. The identity
with the reference runCommitment is checked by reduction below. -/
def runMessage (passes : List Pass) : ByteArray :=
  (passes.flatMap passParts).foldl
    (fun acc x => acc ++ frame x) (RUN_TAG.toUTF8.push 0)

private theorem frames_data (ps : List Part) (a : ByteArray) :
    (ps.foldl (fun acc x => acc ++ frame x) a).data.toList =
      a.data.toList ++ ps.flatMap (fun x => (frame x).data.toList) := by
  induction ps generalizing a with
  | nil => simp
  | cons _ _ ih => simp [ih, List.append_assoc]

private theorem transcript_target {passes : List Pass} {p : Pass}
    (mem : p ∈ passes) (hashed : runMessage passes ∈ Q) : Target root Q p.transcriptRoot := by
  refine .inr (.inl ⟨_,hashed,?_⟩)
  unfold runMessage
  rw [frames_data]
  have field : (.bytes p.transcriptRoot : Part) ∈ passes.flatMap passParts :=
    List.mem_flatMap.mpr ⟨p,mem,List.mem_append_left _ (.head _)⟩
  obtain ⟨l,r,h⟩ := List.append_of_mem field
  rw [h,List.flatMap_append,List.flatMap_cons]
  apply List.IsInfix.trans _ List.infix_append_right
  apply List.IsInfix.trans _ List.infix_append_right
  apply List.IsInfix.trans _ List.infix_append_left
  simp only [frame, ByteArray.data_append, Array.toList_append]
  exact List.infix_append_right

/-- A checked message outside the history hashes to an earlier target.
Bound this event for the whole run, including hashes made during replay. -/
def LateHit (root : ByteArray) (Q replay : List ByteArray) : Prop :=
  ∃ m ∈ replay, m ∉ Q ∧ Target root Q (Flock.Sha512.hash m)

/-- For any proposed history Q, either the requested payload's segments
are in Q or there is a specific late hit. The caller must establish when
the run commitment was fixed and what Q records. -/
theorem requested_segments (i : Input) (opener : Nat → Nat → Except String TileOpening)
    (pl : Plan) (pi tid : Nat) (one : (check i opener).accept = true)
    (plan_ok : (check i opener).plan = some pl) (requested : (pi,tid) ∈ pl.todo)
    (Q : List ByteArray) :
    (∀ h, i.held = some h → h.commitment = pl.root ∧ h.source = pl.source) ∧
    ∃ p o pos rows cols ops ch d,
      pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧
      p.tile? tid = some (pos,rows,cols) ∧
      formed p (noiseOf p tid) rows cols p.records[pos]!.matmul o = .ok (ops,ch) ∧
      transcriptDomain p.salt p.weightsRoot p.count HM96 = .ok d ∧
      ((∀ m ∈ segments (payload ch), m ∈ Q) ∨
        LateHit pl.root Q (runMessage pl.passes :: (rowsHashed d o.leaf ++ segHashed (payload ch)))) := by
  obtain ⟨p,o,_,pos,rows,cols,ops,ch,hp,ho,_,_,tile,_,_,_,_,formed_ok,_,opened,checked,_⟩ :=
    requested_tile i opener pl pi tid one plan_ok requested
  obtain ⟨q,hplan,hq,_⟩ := acceptMeans i opener one
  cases Option.some.inj (hq.symm.trans plan_ok)
  obtain ⟨_,_,_,_,commitment,held,_⟩ := planMeans i pl hplan
  refine ⟨fun h hh => ⟨(held h hh).1,(held h hh).2.1.symm⟩,?_⟩
  have fixed : Flock.Sha512.hash (runMessage pl.passes) = pl.root := commitment.symm
  cases domain : transcriptDomain p.salt p.weightsRoot p.count HM96 with
  | error e => rw [domain] at opened; cases opened
  | ok d =>
    refine ⟨p,o,pos,rows,cols,ops,ch,d,hp,ho,tile,formed_ok,domain,?_⟩
    apply Classical.or_iff_not_imp_right.mpr
    intro safe
    have early : runMessage pl.passes ∈ Q :=
      Classical.byContradiction fun late => safe ⟨_,.head _,late,.inl fixed⟩
    apply tile_segments p o.leaf _ d domain opened checked
      (transcript_target (List.mem_of_getElem? hp) early (root := pl.root))
    exact fun m h t => Classical.byContradiction fun late => safe ⟨m,.tail _ h,late,t⟩

end Verity.PearlPlus
