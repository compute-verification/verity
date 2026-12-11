module

public import Properties.Remote.Work
public import Proofs.Properties.Remote.WorkMembers
public import Proofs.Properties.Pouw.PearlPlus.Verdict

/-!
# Pearl+'s check at the opener's level: the older check's files and the list's

Both Pearl+ verifiers decide by `check` on one plan; they differ in which bytes a tile's opening is read from. The older
check's acceptance is `check`'s at its opener on the passes' files (`checkBlobs_check`). The list's run after serving
sends the files once per matrix multiplication the sample touches, one run of the unit each (`RunSpec.members`); a run is
one (pass, position), and a tile's position is its pass's (`Pass.tile?`), so no two of those runs hold one tile. Where
the run is accepted, `check` on its plan accepts at the opener that reads each tile from the files of the unit's run
that holds it (`membersOpener` on `runFiles`), with the credit the run's statement states (`check_members`).
-/

@[expose] public section

namespace Properties.Remote.Work

open Core PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Lean (Json)

/-! ## The older check -/

/-- **The older check's acceptance is `check`'s at its opener**: where `checkBlobs` accepts with the credit `w`, its
evidence names one pass's files for each pass, `plan` gives a plan, and `check` on that plan, with each tile opened from
the blob the evidence names for its path (`Protocol.opener`), accepts and publishes `w`. -/
theorem checkBlobs_check {p : Protocol.Params} {c : Protocol.Commitment} {e : Protocol.Evidence} {bs : Blobs}
    {w : Credit} {prof : Protocol.Profile} (h : Protocol.checkBlobs p c e bs = .accept w prof) :
    ∃ pl, plan (Protocol.inputOf p c) = .ok pl ∧ e.files.length = c.manifests.length ∧
      (check (Protocol.inputOf p c) (Protocol.opener c e bs pl)).accept = true ∧
      (check (Protocol.inputOf p c) (Protocol.opener c e bs pl)).work = some w := by
  unfold Protocol.checkBlobs at h
  dsimp only at h
  split at h
  · cases h
  rename_i hlen
  cases hp : plan (Protocol.inputOf p c) with
  | error r => rw [hp] at h; cases h
  | ok pl =>
  rw [hp] at h
  dsimp only at h
  split at h
  · rename_i w' prof' ha hw
    cases h
    exact ⟨pl, rfl, by simpa using hlen, ha, hw⟩
  · cases h

/-! ## The list's runs of the unit -/

/-- The tiles the plan opens with their pass and position, as `RunSpec.members` reads them: none where the pass doesn't
number the tile. -/
def placedTiles (pl : Plan) : List (Nat × Nat × Nat) :=
  (RunSpec.placed pl).filterMap fun (i, tid, pos) => pos.map fun pos => (i, pos, tid)

/-- The (pass, position) of each run of `forEach(matmul)`, in `RunSpec.members`' order. -/
def memberKeys (pl : Plan) : List (Nat × Nat) :=
  ((placedTiles pl).map fun (i, pos, _) => (i, pos)).eraseDups

/-- The files the verifier holds of the `j`-th run of `forEach(matmul)` inside the run after serving, as the unit's check
splits them (`Core.Protocol.unframe`); none where it holds none, or they don't split. -/
def runFiles (run : Run) (j : Nat) : Array ByteArray :=
  match (((run.log.inside RunSpec.MATMULS).inside j).of .verifier).message 0 with
  | some e => (Core.Protocol.unframe e.bytes).toOption.getD #[]
  | none => #[]

/-- **The opener on the files of the runs of the unit**: tile `tid` of pass `i` opens, as the unit's check opens it,
from the files `gots j` of the run `j` of its pass and its position (`memberKeys`), each file found by its path among
that run's (`fileOf`). -/
def membersOpener (c : Protocol.Commitment) (pl : Plan) (claims : List (Nat × Nat)) (gots : Nat → Array ByteArray)
    (i tid : Nat) : Except String TileOpening :=
  match (pl.passes.getD i default).tile? tid with
  | none => throw "tile does not match the verifier's own enumeration"
  | some (pos, _, _) =>
    match (RunSpec.members c pl claims)[(memberKeys pl).idxOf (i, pos)]? with
    | none => throw s!"pass {i} tile {tid}: no matrix multiplication's run holds it"
    | some x => opening x.manifest x.pass (fileOf x (gots ((memberKeys pl).idxOf (i, pos)))) tid

theorem members_eq (c : Protocol.Commitment) (pl : Plan) (claims : List (Nat × Nat)) :
    RunSpec.members c pl claims = (memberKeys pl).map fun (i, pos) =>
      let ts := ((placedTiles pl).filterMap fun (j, q, tid) => if j == i && q == pos then some tid else none).eraseDups
      MatmulSpec.Statement.mk (c.manifests.getD i .null) (pl.passes.getD i default) pos ts
        (ts.filter fun tid => claims.contains (i, tid)) := rfl

theorem passes_getElem! (pl : Plan) (i : Nat) : pl.passes[i]! = pl.passes.getD i default := by
  rw [List.getElem!_eq_getElem?_getD, List.getD_eq_getElem?_getD]

/-- A tile the plan opens whose pass numbers it at `pos` is among `placedTiles`. -/
theorem mem_placedTiles {pl : Plan} {i tid pos : Nat} {rows cols : List Nat} (hm : (i, tid) ∈ pl.todo)
    (ht : (pl.passes.getD i default).tile? tid = some (pos, rows, cols)) : (i, pos, tid) ∈ placedTiles pl := by
  unfold placedTiles RunSpec.placed
  refine List.mem_filterMap.2 ⟨(i, tid, some pos), List.mem_map.2 ⟨(i, tid), hm, ?_⟩, rfl⟩
  show (i, tid, ((pl.passes.getD i default).tile? tid).map (·.1)) = _
  rw [ht]
  rfl

/-- **The run of the unit that holds a tile**: for a tile of `placedTiles` at pass `i` and position `pos`, the run at
`(i, pos)`'s place in `memberKeys` is the unit's statement of that pass and position, whose tiles hold the tile and
whose bound is the claim's. -/
theorem member_at {c : Protocol.Commitment} {pl : Plan} {claims : List (Nat × Nat)} {i pos tid : Nat}
    (hm : (i, pos, tid) ∈ placedTiles pl) :
    ∃ x, (RunSpec.members c pl claims)[(memberKeys pl).idxOf (i, pos)]? = some x ∧
      (memberKeys pl).idxOf (i, pos) < (RunSpec.members c pl claims).length ∧
      x.manifest = c.manifests.getD i .null ∧ x.pass = pl.passes.getD i default ∧ x.position = pos ∧
      tid ∈ x.tiles ∧ ∀ t ∈ x.tiles, (t ∈ x.over ↔ claims.contains (i, t) = true) := by
  have hk : (i, pos) ∈ memberKeys pl :=
    List.mem_eraseDups.2 (List.mem_map.2 ⟨(i, pos, tid), hm, rfl⟩)
  have hlt : (memberKeys pl).idxOf (i, pos) < (memberKeys pl).length := List.idxOf_lt_length_of_mem hk
  rw [members_eq]
  refine ⟨_, List.getElem?_eq_getElem (by simpa using hlt), by simpa using hlt, ?_⟩
  simp only [List.getElem_map, List.getElem_idxOf]
  refine ⟨by first | trivial | rfl, by first | trivial | rfl, by first | trivial | rfl, List.mem_eraseDups.2 (List.mem_filterMap.2 ⟨(i, pos, tid), hm, by simp⟩), fun t ht => ?_⟩
  rw [List.mem_filter]
  exact ⟨fun h => h.2, fun h => ⟨ht, h⟩⟩

/-- `claimsOf` names only tiles the plan opens. -/
theorem claimsOf_mem {pl : Plan} {bytes : ByteArray} {claims : List (Nat × Nat)}
    (h : RunSpec.claimsOf pl bytes = .ok claims) : ∀ y ∈ claims, y ∈ pl.todo := by
  have bind_ok : ∀ {α β : Type} {x : Flock.V α} {f : α → Flock.V β} {r : β}, (x >>= f) = .ok r →
      ∃ a, x = .ok a ∧ f a = .ok r := by
    intro α β x f r h
    cases x with
    | error e => cases h
    | ok a => exact ⟨a, rfl, h⟩
  unfold RunSpec.claimsOf at h
  obtain ⟨j, -, h⟩ := bind_ok h
  dsimp only at h
  split at h
  · split at h
    · obtain ⟨pairs, -, h⟩ := bind_ok h
      split at h
      · cases h
      · rename_i hf
        cases h
        intro y hy
        have := List.find?_eq_none.1 hf y hy
        simpa using this
    · cases h
  · obtain ⟨_, h', -⟩ := bind_ok h
    cases h'

/-- **Each tile the plan opens has its verdict on the units' files**: at the opener on the runs' files, where each run
of the unit holds the tiles it states as that run's check does, the tile's verdict passes where the claim doesn't name
it and is over its inert-work bound where the claim names it. -/
theorem verdict_members {c : Protocol.Commitment} {pl : Plan} {claims : List (Nat × Nat)}
    {gots : Nat → Array ByteArray}
    (hu : ∀ j (hj : j < (RunSpec.members c pl claims).length), ∀ tid ∈ (RunSpec.members c pl claims)[j].tiles,
      ∃ rows cols o, (RunSpec.members c pl claims)[j].pass.tile? tid =
          some ((RunSpec.members c pl claims)[j].position, rows, cols) ∧
        opening (RunSpec.members c pl claims)[j].manifest (RunSpec.members c pl claims)[j].pass
          (fileOf (RunSpec.members c pl claims)[j] (gots j)) tid = .ok o ∧
        (tid ∉ (RunSpec.members c pl claims)[j].over ∧
            checkTile (RunSpec.members c pl claims)[j].pass
              (noiseOf (RunSpec.members c pl claims)[j].pass tid) tid o = .pass ∨
          tid ∈ (RunSpec.members c pl claims)[j].over ∧ ∃ why, checkTile (RunSpec.members c pl claims)[j].pass
              (noiseOf (RunSpec.members c pl claims)[j].pass tid) tid o = .overInertBound why))
    {i tid : Nat} (hm : (i, tid) ∈ pl.todo) (hpl : ∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true) :
    (claims.contains (i, tid) = false ∧ (verdictOf pl (membersOpener c pl claims gots) (i, tid)).outcome = .pass) ∨
      (claims.contains (i, tid) = true ∧
        ∃ why, (verdictOf pl (membersOpener c pl claims gots) (i, tid)).outcome = .overInertBound why) := by
  have hs := hpl (i, tid, ((pl.passes.getD i default).tile? tid).map (·.1))
    (List.mem_map.2 ⟨(i, tid), hm, rfl⟩)
  obtain ⟨⟨pos, rows, cols⟩, ht⟩ : ∃ v, (pl.passes.getD i default).tile? tid = some v := by
    cases h : (pl.passes.getD i default).tile? tid with
    | none => rw [h] at hs; simp at hs
    | some v => exact ⟨v, rfl⟩
  obtain ⟨x, hx, hj, -, hxp, -, htid, hover⟩ := member_at (c := c) (claims := claims) (mem_placedTiles hm ht)
  have hxj : (RunSpec.members c pl claims)[(memberKeys pl).idxOf (i, pos)] = x :=
    Option.some.inj ((List.getElem?_eq_getElem hj).symm.trans hx)
  obtain ⟨-, -, o, -, ho, hc⟩ := hu _ hj tid (hxj ▸ htid)
  rw [hxj] at ho hc
  have hop : membersOpener c pl claims gots i tid = .ok o := by
    unfold membersOpener
    rw [ht]
    dsimp only
    rw [hx]
    exact ho
  have hv : verdictOf pl (membersOpener c pl claims gots) (i, tid) =
      ⟨i, tid, checkTile x.pass (noiseOf x.pass tid) tid o⟩ := by
    unfold verdictOf
    dsimp only
    rw [passes_getElem!, ht]
    dsimp only
    rw [hop, hxp]
  rw [hv]
  rcases hc with ⟨hn, hp⟩ | ⟨hi, why, hw⟩
  · refine .inl ⟨?_, hp⟩
    cases hcl : claims.contains (i, tid)
    · rfl
    · exact absurd ((hover tid htid).2 hcl) hn
  · exact .inr ⟨(hover tid htid).1 hi, why, hw⟩

/-- The verdict at a key of a list of keys, found among their verdicts by pass and tile: there where the key is among
them. -/
theorem find?_key {f : Nat × Nat → TileVerdict} (hf : ∀ z, (f z).pass = z.1 ∧ (f z).tile = z.2) (i tid : Nat) :
    ∀ l : List (Nat × Nat),
      (l.map f).find? (fun v => v.pass == i && v.tile == tid) = if (i, tid) ∈ l then some (f (i, tid)) else none
  | [] => by simp
  | a :: l => by
    rw [List.map_cons, List.find?_cons, find?_key hf i tid l]
    obtain ⟨h1, h2⟩ := hf a
    rw [h1, h2]
    by_cases ha : a = (i, tid)
    · subst ha
      simp
    · cases hb : (a.1 == i && a.2 == tid)
      · simp [hb, List.mem_cons, Ne.symm ha]
      · simp only [Bool.and_eq_true, beq_iff_eq] at hb
        exact absurd (Prod.ext hb.1 hb.2 : a = (i, tid)) ha

/-- **`check` accepts on the units' files**: where `plan` gives `pl`, the claim names only tiles it opens, it numbers
each tile it opens, and each run of the unit holds the tiles it states as that run's check does, `check` accepts at the
opener on the runs' files and publishes the credit at the claim, the one `RunSpec.outputs` publishes. -/
theorem check_units {p : Protocol.Params} {c : Protocol.Commitment} {pl : Plan} {claims : List (Nat × Nat)}
    {gots : Nat → Array ByteArray} (hp : plan (Protocol.inputOf p c) = .ok pl) (hcl : ∀ y ∈ claims, y ∈ pl.todo)
    (hpl : ∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true)
    (hu : ∀ j (hj : j < (RunSpec.members c pl claims).length), ∀ tid ∈ (RunSpec.members c pl claims)[j].tiles,
      ∃ rows cols o, (RunSpec.members c pl claims)[j].pass.tile? tid =
          some ((RunSpec.members c pl claims)[j].position, rows, cols) ∧
        opening (RunSpec.members c pl claims)[j].manifest (RunSpec.members c pl claims)[j].pass
          (fileOf (RunSpec.members c pl claims)[j] (gots j)) tid = .ok o ∧
        (tid ∉ (RunSpec.members c pl claims)[j].over ∧
            checkTile (RunSpec.members c pl claims)[j].pass
              (noiseOf (RunSpec.members c pl claims)[j].pass tid) tid o = .pass ∨
          tid ∈ (RunSpec.members c pl claims)[j].over ∧ ∃ why, checkTile (RunSpec.members c pl claims)[j].pass
              (noiseOf (RunSpec.members c pl claims)[j].pass tid) tid o = .overInertBound why)) :
    (check (Protocol.inputOf p c) (membersOpener c pl claims gots)).accept = true ∧
      (check (Protocol.inputOf p c) (membersOpener c pl claims gots)).work =
        some (creditAtAssumption pl.passes p.draws (pl.picks.countP claims.contains) DELTA) := by
  have hr := replay_eq pl (membersOpener c pl claims gots) (passes_kconsistent hp)
  have hv := fun (y : Nat × Nat) (hy : y ∈ pl.todo) => verdict_members hu hy hpl
  have hok : ∀ v ∈ replay pl (membersOpener c pl claims gots), v.ok (Protocol.inputOf p c).overInertBound = true := by
    intro v hvm
    rw [hr] at hvm
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hvm
    rcases hv y hy with ⟨-, ho⟩ | ⟨-, why, ho⟩
    · unfold TileVerdict.ok; rw [ho]
    · unfold TileVerdict.ok; rw [ho]; rfl
  have hacc : (check (Protocol.inputOf p c) (membersOpener c pl claims gots)).accept = true := by
    unfold check
    rw [hp]
    dsimp only
    rw [if_pos]
    simp only [List.isEmpty_iff, List.filterMap_eq_nil_iff]
    intro v hvm
    rw [if_pos (hok v hvm)]
  refine ⟨hacc, ?_⟩
  rw [(check_work _ hp).1 hacc]
  have hvs : (check (Protocol.inputOf p c) (membersOpener c pl claims gots)).verdicts =
      pl.todo.map (verdictOf pl (membersOpener c pl claims gots)) := by
    rw [← hr]
    unfold check
    rw [hp]
    dsimp only
    rw [if_pos]
    simp only [List.isEmpty_iff, List.filterMap_eq_nil_iff]
    intro v hvm
    rw [if_pos (hok v hvm)]
  rw [hvs]
  show some (testCredit false _) = _
  unfold testCredit
  simp only [Bool.false_eq_true, ↓reduceIte]
  congr 2
  unfold overInertBoundDraws
  refine List.countP_congr fun y _ => ?_
  obtain ⟨i, tid⟩ := y
  dsimp only
  rw [find?_key (fun z => by
    have := verdictOf_key pl (membersOpener c pl claims gots) z
    exact ⟨congrArg Prod.fst this, congrArg Prod.snd this⟩) i tid pl.todo]
  by_cases hm : (i, tid) ∈ pl.todo
  · rw [if_pos hm]
    rcases hv _ hm with ⟨hn, ho⟩ | ⟨hi, why, ho⟩
    · have hn' : claims.contains (i, tid) = false := hn
      have ho' : (verdictOf pl (membersOpener c pl claims gots) (i, tid)).outcome = .pass := ho
      rw [Option.any_some]
      rw [ho', hn']
    · have hi' : claims.contains (i, tid) = true := hi
      have ho' : (verdictOf pl (membersOpener c pl claims gots) (i, tid)).outcome = .overInertBound why := ho
      rw [Option.any_some]
      rw [ho', hi']
  · rw [if_neg hm]
    have : claims.contains (i, tid) = false := by
      cases hc : claims.contains (i, tid)
      · rfl
      · exact absurd (hcl _ (List.contains_iff_mem.1 hc)) hm
    rw [this]
    rfl

/-- What the run after serving opens, the check's params, commitment and plan, is one: two `PlanHeld` of one run give
the same. -/
theorem planHeld_unique {pp : RunSpec.After} {run : Run} {p p' : Protocol.Params} {c c' : Protocol.Commitment}
    {pl pl' : Plan} (h : PlanHeld pp run p c pl) (h' : PlanHeld pp run p' c' pl') : p' = p ∧ c' = c ∧ pl' = pl := by
  obtain ⟨k, s, co, o, hk, hs, hc, ho, salt, hsalt, hpl⟩ := h
  obtain ⟨k', s', co', o', hk', hs', hc', ho', salt', hsalt', hpl'⟩ := h'
  rw [hk] at hk'; rw [hs] at hs'; rw [hc] at hc'; rw [ho] at ho'
  cases hk'; cases hs'; cases hc'; cases ho'
  rw [hsalt] at hsalt'; cases hsalt'
  rw [hpl] at hpl'; cases hpl'
  exact ⟨rfl, rfl, rfl⟩

/-- The files a run of the unit holds under `UnitHeld` are the verifier's, as `runFiles` reads them. -/
theorem runFiles_of_unitHeld {x : MatmulSpec.Statement} {run : Run} {j : Nat}
    (h : UnitHeld x { log := (run.log.inside RunSpec.MATMULS).inside j }) :
    ∃ got, runFiles run j = got ∧ got.size = (MatmulSpec.entries x).length ∧ (∃ r, x.pass.records[x.position]? = some r) ∧
      ∀ tid ∈ x.tiles, ∃ rows cols o, x.pass.tile? tid = some (x.position, rows, cols) ∧
        opening x.manifest x.pass (fileOf x got) tid = .ok o ∧
        (tid ∉ x.over ∧ checkTile x.pass (noiseOf x.pass tid) tid o = .pass ∨
          tid ∈ x.over ∧ ∃ why, checkTile x.pass (noiseOf x.pass tid) tid o = .overInertBound why) := by
  obtain ⟨e, he, got, hu, hs, hr, hall⟩ := h
  refine ⟨got, ?_, hs, hr, hall⟩
  unfold runFiles
  rw [show (((run.log.inside RunSpec.MATMULS).inside j).of .verifier).message 0 = some e from he]
  dsimp only
  rw [hu]
  rfl

/-- **An accepted run after serving makes `check` accept on its units' files**: where the run establishes `RunHeld` and
`MembersHeld` (as `Work.holds` and `Work.membersHold` give of an accepted run), it opens the plan `pl` at the check's
params `p` and commitment `c`, and `check` on that input accepts at the opener that reads each tile from the files of the
unit's run that holds it (`membersOpener` on `runFiles`), publishing the credit at the prover's claim, which is the
credit the run's statement `x` states. -/
theorem check_members {pp : RunSpec.After} {x : Json} {run : Run} (hR : RunHeld pp x run)
    (hM : MembersHeld pp run) :
    ∃ p c pl claims, PlanHeld pp run p c pl ∧ plan (Protocol.inputOf p c) = .ok pl ∧
      (∃ claimed : Entry, (run.log.of .verifier).message RunSpec.CLAIMS = some claimed ∧
        RunSpec.claimsOf pl claimed.bytes = .ok claims) ∧
      (check (Protocol.inputOf p c) (membersOpener c pl claims (runFiles run))).accept = true ∧
      (check (Protocol.inputOf p c) (membersOpener c pl claims (runFiles run))).work =
        some (creditAtAssumption pl.passes p.draws (pl.picks.countP claims.contains) DELTA) ∧
      ∃ s, Flock.canon (RunSpec.outputs p pl claims) = .ok s ∧ Flock.canon x = .ok s := by
  obtain ⟨p, c, pl, hP, hp, claimed, claims, hcl, hcls, -, hplaced, hcanon⟩ := hR
  obtain ⟨p', c', pl', hP', claimed', claims', hcl', hcls', hunits⟩ := hM
  obtain ⟨-, e2, e3⟩ := planHeld_unique hP hP'
  rw [e3] at hcls'
  rw [e2, e3] at hunits
  rw [hcl] at hcl'
  cases hcl'
  rw [hcls] at hcls'
  cases hcls'
  obtain ⟨hacc, hwork⟩ := check_units (gots := runFiles run) hp (claimsOf_mem hcls) hplaced fun j hj => by
    obtain ⟨got, hg, -, -, hall⟩ := runFiles_of_unitHeld (hunits j hj)
    rw [hg]
    exact hall
  exact ⟨p, c, pl, claims, hP, hp, ⟨claimed, hcl, hcls⟩, hacc, hwork, hcanon⟩

end Properties.Remote.Work
