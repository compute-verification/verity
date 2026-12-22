module

public import Proofs.Constructions.Pouw.Relation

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

namespace Verity.Constructions.Pouw

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample _root_.Pouw.Fp8Atom

variable {Q R S : Type}

theorem Collides.mono {L L' M M' : List ByteArray} (h : Collides L L') (hL : L ⊆ M) (hL' : L' ⊆ M') : Collides M M' := by
  obtain ⟨x, hx, y, hy, hne, he⟩ := h
  exact ⟨x, hL hx, y, hL' hy, hne, he⟩

theorem Accepted.means {p : Pass} {tid : ℕ} {o : TileOpening} (h : Accepted p tid o) :
    ∃ bound : Option String, checkTile p (noiseOf p tid) tid o =
      match bound with | none => .pass | some why => .overInertBound why :=
  Assembly.passOrOver_bound h

/-- Rows opened twice at the same positions under one root hold the same values, or collide. -/
theorem rows_bind {binding : ByteArray} {owner : ℤ} {count : ℕ} {digests : Bool} {root : ByteArray} {schema : String} :
    ∀ l l' : List LeafOpening, l.map (·.position) = l'.map (·.position) →
      l.all (opens (rowsDomain binding owner count HM96 digests) root schema) = true →
      l'.all (opens (rowsDomain binding owner count HM96 digests) root schema) = true →
      l.map (openedValue ·.value) = l'.map (openedValue ·.value) ∨
        Collides (l.flatMap (treeHashed (rowsDomain binding owner count HM96 digests)))
          (l'.flatMap (treeHashed (rowsDomain binding owner count HM96 digests)))
  | [], [], _, _, _ => .inl rfl
  | [], _ :: _, h, _, _ => by cases h
  | _ :: _, [], h, _, _ => by cases h
  | o :: l, o' :: l', h, ho, ho' => by
    simp only [List.map_cons, List.cons.injEq, List.all_cons, Bool.and_eq_true] at h ho ho'
    cases hd : rowsDomain binding owner count HM96 digests with
    | error e => rw [hd] at ho; cases ho.1
    | ok d =>
      have ih := rows_bind l l' h.2 ho.2 ho'.2
      rw [hd] at ho ho' ih
      rcases openingBinds binding owner count digests d root schema o o' hd h.1 ho.1 ho'.1 with hv | hv
      · rcases ih with ih | ih
        · exact .inl (by simp only [List.map_cons, hv, ih])
        · exact .inr (ih.mono (List.subset_append_right _ _) (List.subset_append_right _ _))
      · exact .inr (Collides.mono (L := rowsHashed d o) (L' := rowsHashed d o') hv (List.subset_append_left _ _)
          (List.subset_append_left _ _))

/-- **An accepted opening is the committed values**, or collides with the reference opening. -/
theorem opening_binds {p : Pass} {tid : ℕ} {o o' : TileOpening} {U : Workload} {u : ℕ} {c : Commit}
    (ho : Accepted p tid o) (ho' : Accepted p tid o') (hc : OpensCommitted p tid o' U u c) :
    OpensCommitted p tid o U u c ∨ Collides (tileHashed p tid o) (tileHashed p tid o') := by
  obtain ⟨_, h⟩ := ho.means
  obtain ⟨pos, rows, cols, _, _, ht, h⟩ := tileAcceptMeans p _ tid o _ h
  obtain ⟨_, h'⟩ := ho'.means
  obtain ⟨pos', rows', cols', _, _, ht', h'⟩ := tileAcceptMeans p _ tid o' _ h'
  simp only [ht, Option.some.injEq, Prod.mk.injEq] at ht'
  obtain ⟨rfl, rfl, rfl⟩ := ht'
  obtain ⟨ha, hb, hl, hoa, hob, hol, -⟩ := h
  obtain ⟨ha', hb', hl', hoa', hob', hol', -⟩ := h'
  have hmem : ∀ x : TileOpening, tileHashed p tid x = _ := fun x => by unfold tileHashed; rw [ht]
  rw [hmem o, hmem o']
  rcases rows_bind o.a o'.a (ha.trans ha'.symm) hoa hoa' with ea | hcol
  case inr => exact .inr (hcol.mono (fun _ hx => by simp only [List.mem_append]; tauto) fun _ hx => by
    simp only [List.mem_append]; tauto)
  rcases rows_bind o.b o'.b (hb.trans hb'.symm) hob hob' with eb | hcol
  case inr => exact .inr (hcol.mono (fun _ hx => by simp only [List.mem_append]; tauto) fun _ hx => by
    simp only [List.mem_append]; tauto)
  rcases rows_bind [o.leaf] [o'.leaf] (by simp [hl, hl']) (by simpa [transcriptDomain] using hol)
    (by simpa [transcriptDomain] using hol') with el | hcol
  case inr =>
    rw [List.flatMap_singleton, List.flatMap_singleton] at hcol
    exact .inr (hcol.mono (fun _ hx => List.mem_append_left _ (List.mem_append_right _ hx)) fun _ hx =>
      List.mem_append_left _ (List.mem_append_right _ hx))
  left
  intro pos' rows' cols' ht'
  rw [ht, Option.some.injEq, Prod.mk.injEq, Prod.mk.injEq] at ht'
  obtain ⟨rfl, rfl, rfl⟩ := ht'
  obtain ⟨h1, h2, h3, h4⟩ := hc _ _ _ ht
  exact ⟨ea.trans h1, eb.trans h2, (List.cons.inj el).1.trans h3, h4⟩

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
  obtain ⟨hp, -⟩ := tile?_some htile
  have hrec : p.records[pos]! ∈ p.records := by rw [getElem!_pos p.records pos hp]; exact List.getElem_mem hp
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
      Collides (tileHashed p tid o) (tileHashed p tid o' ++ commitHashed p tid c) := by
  rcases opening_binds hacc hacc' hopen' with hopen | hcol
  case inr => exact .inr (.inr (hcol.mono (List.Subset.refl _) (List.subset_append_left _ _)))
  have hw := fixed_ok (Q := Q) (R := R) saltOf rootOf hload hof hopen hticket hacc
  rcases tilePassGivesTheWords tileAcceptMeans saltOf rootOf (1 / 400) H s coins man p tid o U g c hload hof hsalt hroot
    hw hopen hacc with hg | hcol
  case inr =>
    obtain ⟨pos, rows, cols, ht, -⟩ := hof
    refine .inr (.inr (Collides.mono (L := leafHashed p tid o) (L' := commitHashed p tid c) hcol (fun x hx => ?_)
      (List.subset_append_right _ _)))
    unfold tileHashed
    rw [ht]
    exact List.mem_append_right _ hx
  rcases hacc with hpass | hover
  case inr => exact .inr (.inl hover)
  have hb := tilePassGivesTheInertBound tileAcceptMeans tileKeepsTheInertBound
    (rowsAreTheRules statsAreTheRow statsRhoIsFinite) saltOf rootOf H s coins man p tid o U g c hload hof hsalt hroot hw
    hopen hticket hpass
  have hd := tilePassGivesTheDecl tileAcceptMeans (rowsAreTheRules statsAreTheRow statsRhoIsFinite) saltOf rootOf
    (Q := Q) (R := R) (1 / 400) coins man p tid o U g τ c dec hload hof hτ hdec hopen (.inl hpass)
  have hNT : g < (auditTiling 64 64 U.layout).NT := by obtain ⟨_, _, _, -, h, -⟩ := hof; exact h
  exact .inl (Finset.mem_filter.2 ⟨Finset.mem_filter.2 ⟨Finset.mem_range.2 hNT, c, hτ, hb, hw, hg⟩, hd⟩)

end Verity.Constructions.Pouw
