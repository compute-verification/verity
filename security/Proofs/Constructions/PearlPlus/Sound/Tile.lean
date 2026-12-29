module

public import Proofs.Constructions.PearlPlus.Relation

/-!
# PoUW, one accepted tile is good

A tile that carries a ticket and that the check accepts is good, or was found over its inert-work bound, or SHA-512
collides (`tile_good`). Two facts are derived here that the deployed bridge takes as hypotheses:

* the tile's openings are the committed values, or collide with the reference openings (`opening_binds`);
* every fixed-operand row of the tile passes the rules (`fixed_ok`). An excluded or voluntary row takes its whole
  64-column block out of the credit, so a tile that carries a ticket has none, and the check holds credited rows to the
  rules.
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample _root_.Pouw.Fp8Atom

variable {Q R S : Type}

theorem Accepted.means {p : Pass} {tid : ℕ} {o : TileOpening} (h : Accepted p tid o) :
    ∃ bound : Option String, checkTile p (noiseOf p tid) tid o =
      match bound with | none => .pass | some why => .overInertBound why :=
  Assembly.passOrOver_bound h

theorem tile_eq {p : Pass} {tid pos pos' : ℕ} {rows cols rows' cols' : List ℕ} (h : p.tile? tid = some (pos, rows, cols))
    (h' : p.tile? tid = some (pos', rows', cols')) : pos = pos' ∧ rows = rows' ∧ cols = cols' := by
  simpa using h.symm.trans h'

/-- The record a tile belongs to is one of the pass's. -/
theorem tile?_record {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} (h : p.tile? tid = some (pos, rows, cols)) :
    p.records[pos]? = some p.records[pos]! := by
  obtain ⟨hp, -⟩ := tile?_some h
  rw [List.getElem?_eq_getElem hp, getElem!_pos p.records pos hp]

/-! ## An accepted tile's rows bind -/

/-- The root a side's rows open against, for the pass's record `pos`. -/
def Side.root (p : Pass) (pos : ℕ) : Side → ByteArray
  | .a => p.rootsA[pos]!
  | .b => (p.weightRoots.lookup p.records[pos]!.matmul.weight).getD ByteArray.empty
  | .leaf => p.transcriptRoot

def Side.schema : Side → String
  | .leaf => TILE_SCHEMA
  | _ => ROW_SCHEMA

/-- The positions a tile opens on each side. -/
def Side.positions (tid : ℕ) (rows cols : List ℕ) : Side → List ℕ
  | .a => rows
  | .b => cols
  | .leaf => [tid]

/-- What accepting a tile gives of its openings: each side's are at the tile's positions and open against its root, and the
leaf is the digest of the words the check forms. -/
theorem Accepted.opened {p : Pass} {tid pos : ℕ} {o : TileOpening} {rows cols : List ℕ} (h : Accepted p tid o)
    (ht : p.tile? tid = some (pos, rows, cols)) :
    (∀ s : Side, (s.openings o).map (·.position) = s.positions tid rows cols ∧
      ∀ lo ∈ s.openings o, opens (s.tree p p.records[pos]!.matmul) (s.root p pos) s.schema lo = true) ∧
      ∃ ops ch, formed p (noiseOf p tid) rows cols p.records[pos]!.matmul o = .ok (ops, ch) ∧
        Words.leaf ch = openedValue o.leaf.value := by
  obtain ⟨_, h⟩ := h.means
  obtain ⟨pos', rows', cols', ops, ch, ht', ha, hb, hl, hoa, hob, hol, hf, hw, -⟩ := tileAcceptMeans p _ tid o _ h
  obtain ⟨rfl, rfl, rfl⟩ := tile_eq ht ht'
  refine ⟨fun s => ?_, ops, ch, hf, hw⟩
  cases s
  · exact ⟨ha, List.all_eq_true.1 hoa⟩
  · exact ⟨hb, List.all_eq_true.1 hob⟩
  · exact ⟨congrArg (fun x => [x]) hl, fun lo hlo => by rw [List.mem_singleton.1 hlo]; exact hol⟩

/-- The messages hashed in checking one row are among the tile's. -/
theorem treeHashed_sub {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} {o : TileOpening} {lo : LeafOpening} {s : Side}
    (ht : p.tile? tid = some (pos, rows, cols)) (hlo : lo ∈ s.openings o) :
    treeHashed (s.tree p p.records[pos]!.matmul) lo ⊆ tileHashed p tid o := fun x hx => by
  unfold tileHashed
  rw [ht]
  exact List.mem_append_left _ (List.mem_flatMap.2 ⟨s, by cases s <;> simp, List.mem_flatMap.2 ⟨lo, hlo, hx⟩⟩)

theorem leafHashed_sub {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} {o : TileOpening}
    (ht : p.tile? tid = some (pos, rows, cols)) : leafHashed p tid o ⊆ tileHashed p tid o := by
  unfold tileHashed
  rw [ht]
  exact List.subset_append_right _ _

/-- **Two accepted tiles open one value at one position of one tree**, or their messages collide. -/
theorem side_bind {s : Side} {p p' : Pass} {tid tid' pos pos' : ℕ} {o o' : TileOpening} {rows cols rows' cols' : List ℕ}
    (h : Accepted p tid o) (h' : Accepted p' tid' o') (ht : p.tile? tid = some (pos, rows, cols))
    (ht' : p'.tile? tid' = some (pos', rows', cols'))
    (tree : s.tree p p.records[pos]!.matmul = s.tree p' p'.records[pos']!.matmul) (root : s.root p pos = s.root p' pos')
    {lo lo' : LeafOpening} (hlo : lo ∈ s.openings o) (hlo' : lo' ∈ s.openings o') (hpos : lo.position = lo'.position) :
    lo.value = lo'.value ∨ Collides (· ∈ tileHashed p tid o) (· ∈ tileHashed p' tid' o') := by
  have ho := ((h.opened ht).1 s).2 lo hlo
  have ho' := ((h'.opened ht').1 s).2 lo' hlo'
  have sub := treeHashed_sub ht hlo
  have sub' := treeHashed_sub ht' hlo'
  rw [← tree, ← root] at ho'
  rw [← tree] at sub'
  obtain ⟨_, _, _, _, hdom⟩ : ∃ binding owner count digests, s.tree p p.records[pos]!.matmul =
      rowsDomain binding owner count HM96 digests := by cases s <;> exact ⟨_, _, _, _, rfl⟩
  rw [hdom] at ho ho' sub sub'
  generalize hd : rowsDomain _ _ _ HM96 _ = d at ho ho' sub sub'
  cases d with
  | error => cases ho
  | ok d =>
    exact (openingBinds _ _ _ _ d _ _ lo lo' hd hpos ho ho').imp_right fun ⟨x, hx, y, hy, hne, he⟩ =>
      ⟨x, y, sub hx, sub' hy, hne, he⟩

/-- **An accepted opening is the committed values**, or collides with the reference opening. -/
theorem opening_binds {p : Pass} {tid : ℕ} {o o' : TileOpening} {U : Workload} {u : ℕ} {c : Commit}
    (ho : Accepted p tid o) (ho' : Accepted p tid o') (hc : OpensCommitted p tid o' U u c) :
    OpensCommitted p tid o U u c ∨ Collides (· ∈ tileHashed p tid o) (· ∈ tileHashed p tid o') := by
  refine or_iff_not_imp_right.2 fun hcol pos rows cols ht => ?_
  have same : ∀ s : Side, (s.openings o).map (openedValue ·.value) = (s.openings o').map (openedValue ·.value) := fun s => by
    have hp := ((ho.opened ht).1 s).1.trans ((ho'.opened ht).1 s).1.symm
    refine List.ext_getElem (by simpa using congrArg List.length hp) fun i h h' => ?_
    simp only [List.length_map] at h h'
    have hi : (s.openings o)[i].position = (s.openings o')[i].position := by
      simpa [h, h'] using congrArg (·[i]?) hp
    simp only [List.getElem_map]
    rw [(side_bind ho ho' ht ht rfl rfl (List.getElem_mem h) (List.getElem_mem h') hi).resolve_right hcol]
  obtain ⟨h1, h2, h3, h4⟩ := hc _ _ _ ht
  exact ⟨(same .a).trans h1, (same .b).trans h2, (List.cons.inj (same .leaf)).1.trans h3, h4⟩

/-! ## Its fixed-operand rows pass the rules -/

local macro "loop_steps" : tactic => `(tactic| (
  intro a
  repeat' split
  all_goals first | exact Or.inl rfl | exact Or.inr ⟨_, rfl⟩))

/-- The check holds a credited fixed-operand row to the per-row rules (`rowsFailure_credited`'s other side). -/
theorem rowsFailure_fixed {r : UnitRecord} {rows cols : List ℕ} {ops : Words.Ops}
    (h : Rule.rowsFailure r rows cols ops = none) {z : ℕ} (hz : z < cols.length)
    (hex : r.excludedB.contains cols[z] = false) (hvol : r.voluntaryB.contains cols[z] = false) :
    Rule.rowPasses ops.b.rho[z]! ops.b.alpha[z]! ops.b.x[z]! = true := by
  have hm : ("B", cols[z], ops.b, z, Rule.Kind.credited) ∈ cols.zipIdx.map fun (j, p) =>
      ("B", j, ops.b, p, if r.excludedB.contains j then Rule.Kind.excluded else if r.voluntaryB.contains j then .voluntary
        else .credited) :=
    List.mem_map.2 ⟨(cols[z], z), List.mem_zipIdx_iff_getElem?.2 (by simp [hz]), by dsimp only; rw [hex, hvol]; rfl⟩
  unfold Rule.rowsFailure at h
  dsimp only [Id.run, bind, pure] at h
  split at h
  · rename_i heq
    obtain ⟨m, rfl⟩ := forIn_some (by loop_steps) heq
    cases h
  · rename_i heq
    have hc := forIn_none _ _ (by loop_steps) heq _ (List.mem_append_right _ hm)
    simp only [show (Rule.Kind.credited == Rule.Kind.filler) = false from rfl,
      show (Rule.Kind.credited == Rule.Kind.voluntary) = false from rfl,
      show (Rule.Kind.credited == Rule.Kind.credited) = true from rfl,
      show (Rule.Kind.credited == Rule.Kind.excluded) = false from rfl, Bool.false_eq_true, ↓reduceIte] at hc
    split at hc
    · cases hc
    split at hc
    · cases hc
    · rename_i hp; simpa using hp

/-- Formed rows are the parsed openings, and their ρ and α are `s5_stats`' of them. -/
theorem formed_rows {k : ℕ} {rows : List ByteArray} {xs es f : Array (Array ℕ)} {out : Words.Formed}
    (hx : rows.toArray.mapM (Words.parseRow · k) = .ok xs) (hf : Words.formV1 xs es f = .ok out) (hs : es.size = rows.length) :
    ∀ z < rows.length, Words.parseRow rows[z]! k = .ok out.x[z]! ∧
      ∃ s β, Words.s5Stats out.x[z]! = .ok (s, out.rho[z]!, out.alpha[z]!, β) := by
  intro z hz
  obtain ⟨hxs, hget⟩ := Assembly.array_mapM_ok _ _ _ hx
  simp only [List.size_toArray] at hxs hget
  have hz' : z < (xs.zip es).size := by simp only [Array.size_zip]; omega
  obtain ⟨h1, h2⟩ := formV1_rows hf z hz'
  refine ⟨?_, h2⟩
  rw [h1, getElem!_pos (xs.zip es) z hz', Array.getElem_zip, ← getElem!_pos xs z (by omega)]
  simpa using hget z hz

/-- `formed_rows` of the B rows `encode` forms. -/
theorem encode_rowB {salt rootB : ByteArray} {wn : Words.FixedNoise} {index k : ℕ} {rows : List ℕ}
    {aRows : List ByteArray} {cols : List ℕ} {bRows : List ByteArray} {ops : Words.Ops}
    (hb : bRows.length = cols.length) (h : Words.encode salt rootB wn index k rows aRows cols bRows = .ok ops) :
    ∀ z < cols.length, Words.parseRow bRows[z]! k = .ok ops.b.x[z]! ∧
      ∃ s β, Words.s5Stats ops.b.x[z]! = .ok (s, ops.b.rho[z]!, ops.b.alpha[z]!, β) := by
  unfold Words.encode at h
  iterate 3 obtain ⟨_, -, h⟩ := Assembly.bind_ok h
  obtain ⟨eb, heb, h⟩ := Assembly.bind_ok h
  obtain ⟨xb, hxb, h⟩ := Assembly.bind_ok h
  obtain ⟨b, hfb, h⟩ := Assembly.bind_ok h
  iterate 2 obtain ⟨_, -, h⟩ := Assembly.bind_ok h
  cases h
  exact hb ▸ formed_rows hxb hfb (by simpa [hb] using (Assembly.array_mapM_ok _ _ _ heb).1)

/-- **Every fixed-operand row of a tile that carries a ticket passes the rules**, once the check accepts the tile. -/
theorem fixed_ok (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) {coins : EpochCoins} {man : Lean.Json} {p : Pass}
    {tid : ℕ} {o : TileOpening} {U : Workload} {g : ℕ} {c : Commit} (hload : load coins man = .ok p)
    (hof : TileOf p tid U g) (hopen : OpensCommitted p tid o U ((auditTiling 64 64 U.layout).unit g) c)
    (hticket : CarriesATicket p tid) (hacc : Accepted p tid o) :
    ∀ j ∈ (auditTiling 64 64 U.layout).cols g, (semH3 saltOf rootOf : PearlCSem Q R S).RowOK
      (U.layout.shape ((auditTiling 64 64 U.layout).unit g)).n (U.layout.shape ((auditTiling 64 64 U.layout).unit g)).k
      (U.fixed (U.layout.fixedId ((auditTiling 64 64 U.layout).unit g))) j := by
  obtain ⟨pos, rows, cols, htile, -, -, -, hk, -, -, -, hcols⟩ := hof
  obtain ⟨_, hb⟩ := hacc.means
  obtain ⟨pos', rows', cols', ops, ch, htile', hrest⟩ := tileAcceptMeans p _ tid o _ hb
  simp only [htile, Option.some.injEq, Prod.mk.injEq] at htile'
  obtain ⟨rfl, rfl, rfl⟩ := htile'
  obtain ⟨-, -, -, -, -, -, hform, -, hchk, -, -⟩ := hrest
  have hrec := List.mem_of_getElem? (tile?_record htile)
  obtain ⟨-, -, hkept0, hkept⟩ := reason_none ((load_facts hload).1 _ hrec)
  have hK := Assembly.record_domain htile hacc
  rw [← hk] at hK hkept
  intro j hj
  have hjn := Assembly.cols_lt hj
  rw [hcols, List.mem_toFinset] at hj
  obtain ⟨z, hz, rfl⟩ := List.getElem_of_mem hj
  have hband : ∀ j ∈ cols, ∀ j' ∈ cols, j / 64 = j' / 64 := fun j hj j' hj' =>
    Cap.cols_band (L := U.layout) (g := g) (by rw [hcols]; exact List.mem_toFinset.2 hj)
      (by rw [hcols]; exact List.mem_toFinset.2 hj')
  have hin : cols[z] ∈ (p.records[pos]!.credited rows cols).2 := by
    rw [Cap.credited_cols hband (hticket _ _ _ htile).2]
    exact List.getElem_mem hz
  simp only [UnitRecord.credited, List.mem_filter, Bool.not_eq_true', List.any_eq_false, List.mem_append,
    beq_iff_eq] at hin
  have hno : ∀ L : List ℕ, (∀ a ∈ L, a ∈ p.records[pos]!.excludedB ∨ a ∈ p.records[pos]!.voluntaryB) →
      L.contains cols[z] = false := fun L hL => by
    rw [Bool.eq_false_iff]
    exact fun h => hin.2 _ (hL _ (List.contains_iff_mem.1 h)) rfl
  have hrp := rowsFailure_fixed hchk hz (hno _ fun _ => .inl) (hno _ fun _ => .inr)
  obtain ⟨wn', -, henc, -⟩ := Assembly.formed_ok hform
  obtain ⟨-, hob, -, -, hfix, -⟩ := hopen pos rows cols htile
  rw [hob] at henc
  obtain ⟨hparse, s, β, hst⟩ := encode_rowB (by simp) henc z hz
  rw [getElem!_pos _ z (by simpa using hz), List.getElem_map, rowBytesOf_eq, ← hk] at hparse
  obtain ⟨hsz, hwords⟩ := parseRow_wordBytes hparse
  refine (rowsAreTheRules statsAreTheRow statsRhoIsFinite saltOf rootOf _ _ _ cols[z] ops.b.x[z]! s _ _ β hjn (by omega)
    (by omega) (by omega) hsz (fun l hl => ?_) hst).1 hrp
  have h32 := hfix cols[z] (List.getElem_mem hz) l hl
  obtain ⟨hxl, hfin⟩ := hwords l hl
  rw [Nat.mod_eq_of_lt h32] at hxl
  refine ⟨hxl, h32, ?_⟩
  rw [hxl, word_and_ff] at hfin
  have hne : (U.fixed (U.layout.fixedId ((auditTiling 64 64 U.layout).unit g)) cols[z] l >>> 23) % 256 ≠ 255 := by
    simpa using hfin
  rw [PeelExactProofs.wordQ_fields hne]
  rfl

open Classical in
/-- **An accepted tile that carries a ticket is good**, or was found over its inert-work bound, or SHA-512 collides on the
messages of its opening and its reference's. -/
theorem tile_good (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {coins : EpochCoins} {man : Lean.Json}
    {p : Pass} {tid : ℕ} {o o' : TileOpening} {U : Workload} {τ : Trace} {g : ℕ} {c : Commit} {dec : ℕ → Decl}
    (hload : load coins man = .ok p) (hof : TileOf p tid U g) (hτ : τ ((auditTiling 64 64 U.layout).unit g) = some c)
    (hsalt : bytesNat p.salt = saltOf s)
    (hroot : bytesNat ((p.weightRoots.lookup (U.layout.fixedId ((auditTiling 64 64 U.layout).unit g))).getD
      ByteArray.empty) = rootOf (U.layout.fixedId ((auditTiling 64 64 U.layout).unit g)))
    (hdec : ∀ r ∈ p.records, dec r.matmul.index = declOf r) (hticket : CarriesATicket p tid) (hacc : Accepted p tid o)
    (hacc' : Accepted p tid o') (hopen' : OpensCommitted p tid o' U ((auditTiling 64 64 U.layout).unit g) c) :
    g ∈ goodDeclTiles (protocolH3 saltOf rootOf (1 / 400)) (tilesH3 saltOf rootOf (1 / 400)) U H s τ dec ∨
      (∃ why, checkTile p (noiseOf p tid) tid o = .overInertBound why) ∨
      Collides (· ∈ tileHashed p tid o) (· ∈ tileHashed p tid o' ++ commitHashed p tid c) := by
  rcases opening_binds hacc hacc' hopen' with hopen | hcol
  case inr => exact .inr (.inr (hcol.mono (fun _ => id) (List.subset_append_left _ _)))
  have hw := fixed_ok (Q := Q) (R := R) saltOf rootOf hload hof hopen hticket hacc
  rcases tilePassGivesTheWords tileAcceptMeans saltOf rootOf (1 / 400) H s coins man p tid o U g c hload hof hsalt hroot
    hw hopen hacc with hg | hcol
  case inr =>
    obtain ⟨pos, rows, cols, ht, -⟩ := hof
    obtain ⟨x, hx, y, hy, h⟩ := hcol
    exact .inr (.inr ⟨x, y, leafHashed_sub ht hx, List.mem_append_right _ hy, h⟩)
  rcases hacc with hpass | hover
  case inr => exact .inr (.inl hover)
  have hb := tilePassGivesTheInertBound tileAcceptMeans tileKeepsTheInertBound
    (rowsAreTheRules statsAreTheRow statsRhoIsFinite) saltOf rootOf H s coins man p tid o U g c hload hof hsalt hroot hw
    hopen hticket hpass
  have hd := tilePassGivesTheDecl tileAcceptMeans (rowsAreTheRules statsAreTheRow statsRhoIsFinite) saltOf rootOf
    (Q := Q) (R := R) (1 / 400) coins man p tid o U g τ c dec hload hof hτ hdec hopen (.inl hpass)
  have hNT : g < (auditTiling 64 64 U.layout).NT := by obtain ⟨_, _, _, -, h, -⟩ := hof; exact h
  exact .inl (Finset.mem_filter.2 ⟨Finset.mem_filter.2 ⟨Finset.mem_range.2 hNT, c, hτ, hb, hw, hg⟩, hd⟩)

end Verity.Constructions.PearlPlus
