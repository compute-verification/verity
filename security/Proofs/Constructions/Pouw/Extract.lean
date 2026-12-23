module

public import Proofs.Constructions.Pouw.Sound

/-!
# PoUW, extraction: the values behind a run's accepted openings

A run's openings pin values: an A row of a call, a B row of a fixed operand, a tile's checked words. Over a set of tiles
`T` and an opening of each (`op`), `workloadOf` and `traceOf` read those values back, and zero where nothing is shown.
Every shown tile then opens them (`extract_on`), or two shown openings collide (`BreakOn`): rows shared across tiles and
passes bind under one root (`openingBinds`), and a tile's words are the check's own.

* `opened_good`: `accept_good` with no `Committed`, on the prover's own openings. Each requested tile with a ticket is
  good at the values its openings show, or over its inert-work bound, or two of the prover's openings collide.
* `committed_or_unbound`: `Committed` for one opening of every tile that has an accepted one, or two of those openings
  collide. Those openings are chosen, not sent, and SHA-512 has collisions, so the second case is no event of the run:
  this says what `Committed` adds, one agreeing opening for every tile.

Both take `OneOperand`: the check doesn't hold a fixed operand to one root across passes or one `n` across calls, and
without them no `U.fixed` holds every tile's B rows.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample

variable {Q R S : Type}

/-! ## Words of a row -/

/-- Word `l` of a row's bytes, four little-endian bytes. -/
def w32 (v : ByteArray) (l : ℕ) : ℕ :=
  v[4 * l]!.toNat ||| v[4 * l + 1]!.toNat <<< 8 ||| v[4 * l + 2]!.toNat <<< 16 ||| v[4 * l + 3]!.toNat <<< 24

theorem or_shift {a i : ℕ} (b : ℕ) (ha : a < 2 ^ i) : (a ||| b <<< i) = a + b * 2 ^ i := by
  rw [Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt ha, Nat.shiftLeft_eq, Nat.add_comm]

theorem w32_eq (v : ByteArray) (l : ℕ) : w32 v l = v[4 * l]!.toNat + v[4 * l + 1]!.toNat * 256 +
    v[4 * l + 2]!.toNat * 65536 + v[4 * l + 3]!.toNat * 16777216 := by
  have h0 := (v[4 * l]!).toNat_lt
  have h1 := (v[4 * l + 1]!).toNat_lt
  have h2 := (v[4 * l + 2]!).toNat_lt
  unfold w32
  rw [or_shift _ (show _ < 2 ^ 8 by omega), or_shift _ (show _ < 2 ^ 16 by omega),
    or_shift _ (show _ < 2 ^ 24 by omega)]
  norm_num

theorem w32_lt (v : ByteArray) (l : ℕ) : w32 v l < 2 ^ 32 := by
  have := (v[4 * l]!).toNat_lt; have := (v[4 * l + 1]!).toNat_lt; have := (v[4 * l + 2]!).toNat_lt
  have := (v[4 * l + 3]!).toNat_lt
  rw [w32_eq]; omega

/-- **A row is the bytes of its words**: the converse of `parseRow_wordBytes`. -/
theorem wordBytes_w32 {v : ByteArray} {k : ℕ} (hv : v.size = 4 * k) : wordBytes (w32 v) k = v := by
  obtain ⟨hlen, hget⟩ := flatMap4 (fun l b => w32 v l / 256 ^ b % 256) k
  obtain ⟨data⟩ := v
  simp only [wordBytes, ByteArray.mk.injEq]
  apply Array.ext
  · simp only [List.size_toArray, List.length_map, hlen]; exact hv.symm
  intro n h1 h2
  simp only [List.getElem_toArray, List.getElem_map]
  have hn : n = 4 * (n / 4) + n % 4 := (Nat.div_add_mod n 4).symm
  have hl : n / 4 < k := by simp only [ByteArray.size] at hv; omega
  have hg := hget (n / 4) hl (n % 4) (Nat.mod_lt _ (by omega))
  rw [← hn] at hg
  rw [(List.getElem_eq_iff _).2 hg]
  have hb : ∀ b < 4, w32 ⟨data⟩ (n / 4) / 256 ^ b % 256 = (⟨data⟩ : ByteArray)[4 * (n / 4) + b]!.toNat := by
    intro b hb
    have := ((⟨data⟩ : ByteArray)[4 * (n / 4)]!).toNat_lt
    have := ((⟨data⟩ : ByteArray)[4 * (n / 4) + 1]!).toNat_lt
    have := ((⟨data⟩ : ByteArray)[4 * (n / 4) + 2]!).toNat_lt
    have := ((⟨data⟩ : ByteArray)[4 * (n / 4) + 3]!).toNat_lt
    rw [w32_eq]
    interval_cases b <;>
      simp only [pow_zero, pow_one, Nat.div_one, Nat.add_zero, show (256 : ℕ) ^ 2 = 65536 from rfl,
        show (256 : ℕ) ^ 3 = 16777216 from rfl] <;> omega
  rw [hb _ (Nat.mod_lt _ (by omega)), ← hn, getElem!_pos (⟨data⟩ : ByteArray) n (by exact h2)]
  simp [ByteArray.getElem_eq_getElem_data]

theorem parseRow_size {b : ByteArray} {k : ℕ} {x : Array ℕ} (h : Words.parseRow b k = .ok x) : b.size = 4 * k := by
  unfold Words.parseRow at h
  split at h
  · cases h
  · rename_i hs; simpa using hs

/-- The rows a formed tile parses all have `k` words. -/
theorem sizes_of {L : List LeafOpening} {k : ℕ} {xs : ℕ → Array ℕ}
    (h : ∀ x < L.length, Words.parseRow (L.map (openedValue ·.value))[x]! k = .ok (xs x)) :
    ∀ lo ∈ L, (openedValue lo.value).size = 4 * k := fun lo hlo => by
  obtain ⟨x, hx, rfl⟩ := List.getElem_of_mem hlo
  have := h x hx
  rw [getElem!_pos _ x (by simpa using hx), List.getElem_map] at this
  exact parseRow_size this

/-! ## The checked words, as the leaf binds them -/

/-- A tile's checked words below `2^32`: all the leaf reads of them. -/
def low (ch : Words.Checked) : Words.Checked := ⟨ch.c.map (·.map (· % 2 ^ 32)), ch.u.map (·.map (· % 2 ^ 32))⟩

theorem bytes4_low (x : ℕ) : Assembly.bytes4 (x % 2 ^ 32) = Assembly.bytes4 x := by
  simp only [Assembly.bytes4_eq, show List.range 4 = [0, 1, 2, 3] from rfl, List.map_cons, List.map_nil,
    List.cons.injEq]
  refine ⟨?_, ?_, ?_, ?_, trivial⟩ <;> congr 1 <;> norm_num <;> omega

theorem rowL_low (crow urow : Array ℕ) :
    Assembly.rowL (crow.map (· % 2 ^ 32)) (urow.map (· % 2 ^ 32)) = Assembly.rowL crow urow := by
  simp only [Assembly.rowL, Array.size_map]
  congr 1
  funext h
  simp only [Assembly.chunkL, ← Array.map_extract, Array.toList_map, List.flatMap_map, bytes4_low]

theorem leafBytes_low (ch : Words.Checked) : leafBytes (low ch) = leafBytes ch := by
  have h : (leafBytes (low ch)).data.toList = (leafBytes ch).data.toList := by
    rw [Assembly.leafBytes_data, Assembly.leafBytes_data, low, Array.zip_map, Array.toList_map, List.flatMap_map]
    simp only [Prod.map_fst, Prod.map_snd, rowL_low]
  generalize leafBytes (low ch) = A at h
  generalize leafBytes ch = B at h
  obtain ⟨d⟩ := A
  obtain ⟨d'⟩ := B
  exact congrArg ByteArray.mk (Array.toList_inj.1 h)

theorem leaf_low (ch : Words.Checked) : Words.leaf (low ch) = Words.leaf ch := by
  have h := leafBytes_low ch
  unfold leafBytes at h
  unfold Words.leaf
  rw [h]

theorem words_low {rows cols : List ℕ} {f : ℕ → ℕ → ℕ} {M : Array (Array ℕ)} (hM : M.size = rows.length)
    (hs : ∀ a < rows.length, M[a]!.size = cols.length)
    (hf : ∀ a < rows.length, ∀ b < cols.length, f rows[a]! cols[b]! = (M[a]!)[b]! % 2 ^ 32) :
    (rows.map fun i => (cols.map fun j => f i j).toArray).toArray = M.map (·.map (· % 2 ^ 32)) := by
  apply Array.ext
  · simp [hM]
  intro a h1 h2
  have ha : a < rows.length := by simpa using h1
  have hMa : a < M.size := by omega
  have hsa := hs a ha
  rw [getElem!_pos M a hMa] at hsa
  simp only [List.getElem_toArray, List.getElem_map, Array.getElem_map]
  apply Array.ext
  · simp [hsa]
  intro b h1' h2'
  have hb : b < cols.length := by simpa using h1'
  have := hf a ha b hb
  rw [getElem!_pos rows a ha, getElem!_pos cols b hb, getElem!_pos M a hMa, getElem!_pos _ b (by omega)] at this
  simpa using this

/-- A commitment whose words are a tile's checked words below `2^32`. -/
theorem commitWords_low {c : Commit} {rows cols : List ℕ} {ch : Words.Checked} (hc : ch.c.size = rows.length)
    (hu : ch.u.size = rows.length) (hs : ∀ a < rows.length, ch.c[a]!.size = cols.length ∧ ch.u[a]!.size = cols.length)
    (hw : ∀ a < rows.length, ∀ b < cols.length, c.ticket rows[a]! cols[b]! = (ch.c[a]!)[b]! % 2 ^ 32 ∧
      c.useful rows[a]! cols[b]! = (ch.u[a]!)[b]! % 2 ^ 32) : commitWords c rows cols = low ch := by
  unfold commitWords low
  congr 1
  · exact words_low hc (fun a ha => (hs a ha).1) fun a ha b hb => (hw a ha b hb).1
  · exact words_low hu (fun a ha => (hs a ha).2) fun a ha b hb => (hw a ha b hb).2

/-! ## The values a run shows -/

/-- Tile `tid` of pass `pi`, one of `T`, opened by `op` as `o`, accepted, and the pass's tile `pos, rows, cols`. -/
def Shown (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening) (pi tid : ℕ) (p : Pass)
    (o : TileOpening) (pos : ℕ) (rows cols : List ℕ) : Prop :=
  T (pi, tid) ∧ passes[pi]? = some p ∧ op pi tid = .ok o ∧ Accepted p tid o ∧ p.tile? tid = some (pos, rows, cols)

/-- A shown tile opens row `i` of the side `side` of record key `u` (its call or its fixed operand, by `key`) as `v`. -/
def ShowsRow (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening)
    (side : TileOpening → List LeafOpening) (key : UnitRecord → ℕ) (u i : ℕ) (v : ByteArray) : Prop :=
  ∃ pi tid p o pos rows cols lo, Shown passes T op pi tid p o pos rows cols ∧ key p.records[pos]! = u ∧
    lo ∈ side o ∧ lo.position = i ∧ v = openedValue lo.value

/-- A shown tile of call `u` checks the words `t` (C̃, U) at row `i` and column `j`. -/
def ShowsWords (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening) (u i j : ℕ)
    (t : ℕ × ℕ) : Prop :=
  ∃ (pi tid : ℕ) (p : Pass) (o : TileOpening) (pos : ℕ) (rows cols : List ℕ) (a b : ℕ) (ops : Words.Ops)
    (ch : Words.Checked), Shown passes T op pi tid p o pos rows cols ∧
    p.records[pos]!.matmul.index = u ∧ rows[a]? = some i ∧ cols[b]? = some j ∧
    formed p (noiseOf p tid) rows cols p.records[pos]!.matmul o = .ok (ops, ch) ∧ t = ((ch.c[a]!)[b]! % 2 ^ 32, (ch.u[a]!)[b]! % 2 ^ 32)

open Classical in
/-- The words of the rows a run shows, zero where it shows none. -/
noncomputable def rowsOf (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening)
    (side : TileOpening → List LeafOpening) (key : UnitRecord → ℕ) (u : ℕ) : Codes := fun i =>
  if h : ∃ v, ShowsRow passes T op side key u i v then w32 h.choose else fun _ => 0

open Classical in
/-- The checked words a run shows, zero where it shows none. -/
noncomputable def wordsOf (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening)
    (u i j : ℕ) : ℕ × ℕ :=
  if h : ∃ t, ShowsWords passes T op u i j t then h.choose else (0, 0)

open Classical in
theorem choose_of {α β : Type} {P : α → Prop} {f : α → β} {d : β} (h : ∃ x, P x) :
    (if h' : ∃ x, P x then f h'.choose else d) = f h.choose := by
  split
  · rfl
  · contradiction

open Classical in
theorem choose_eq {α : Type} {P : α → Prop} {d : α} (h : ∃ x, P x) :
    (if h' : ∃ x, P x then h'.choose else d) = h.choose := choose_of (f := id) h

/-- The record of call `u`. -/
def recOf (passes : List Pass) (u : ℕ) : Option UnitRecord := (passes.flatMap (·.records)).find? (·.matmul.index == u)

/-- **The workload a run shows**: its calls' shapes and fixed operands, and the B rows its tiles open. -/
noncomputable def workloadOf (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening) :
    Workload :=
  ⟨⟨((passes.flatMap (·.records)).map (·.matmul.index + 1)).sum,
    fun u => ((recOf passes u).map fun r => ⟨r.matmul.m, r.matmul.n, r.matmul.k⟩).getD ⟨0, 0, 0⟩,
    fun u => ((recOf passes u).map (·.matmul.weight)).getD 0⟩, rowsOf passes T op (·.b) (·.matmul.weight)⟩

/-- **The trace a run shows**: each call's A rows and checked words, as its tiles open them. -/
noncomputable def traceOf (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening) : Trace :=
  fun u => (recOf passes u).map fun _ => ⟨rowsOf passes T op (·.a) (·.matmul.index) u,
    fun i j => (wordsOf passes T op u i j).1, fun i j => (wordsOf passes T op u i j).2⟩

/-- The run's salt, and the root of fixed operand `w` in the first pass that calls it. -/
def runSalt (passes : List Pass) : List ℕ := bytesNat passes[0]!.salt

def runRoot (passes : List Pass) (w : ℕ) : List ℕ :=
  match (passes.flatMap fun p => p.records.map (p, ·)).find? (·.2.matmul.weight == w) with
  | some (p, _) => bytesNat ((p.weightRoots.lookup w).getD ByteArray.empty)
  | none => []

/-- Each fixed operand is one: the calls of one fixed operand have one `n`, and their passes one root for it. -/
def OneOperand (passes : List Pass) : Prop :=
  ∀ p ∈ passes, ∀ p' ∈ passes, ∀ r ∈ p.records, ∀ r' ∈ p'.records, r.matmul.weight = r'.matmul.weight →
    r.matmul.n = r'.matmul.n ∧ p.weightRoots.lookup r.matmul.weight = p'.weightRoots.lookup r.matmul.weight

/-- Two openings `op` gives of tiles of `T`, possibly one, collide: two different messages, one hashed in checking each,
with one SHA-512 digest. -/
def BreakOn (passes : List Pass) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening) : Prop :=
  ∃ pi tid pi' tid' p p' o o', T (pi, tid) ∧ T (pi', tid') ∧ passes[pi]? = some p ∧ passes[pi']? = some p' ∧
    op pi tid = .ok o ∧ op pi' tid' = .ok o' ∧ Collides (tileHashed p tid o) (tileHashed p' tid' o')

/-- **Two of the prover's openings collide**: an explicit SHA-512 collision on messages of the run's own openings. -/
abbrev SelfBreak (pl : Plan) (opener : ℕ → ℕ → Except String TileOpening) : Prop :=
  BreakOn pl.passes (· ∈ pl.todo) opener

theorem rowsOf_lt {passes : List Pass} {T : ℕ × ℕ → Prop} {op : ℕ → ℕ → Except String TileOpening}
    {side : TileOpening → List LeafOpening} {key : UnitRecord → ℕ} (u i l : ℕ) :
    rowsOf passes T op side key u i l < 2 ^ 32 := by
  unfold rowsOf
  split
  · exact w32_lt _ _
  · simp

theorem wordsOf_lt {passes : List Pass} {T : ℕ × ℕ → Prop} {op : ℕ → ℕ → Except String TileOpening} (u i j : ℕ) :
    (wordsOf passes T op u i j).1 < 2 ^ 32 ∧ (wordsOf passes T op u i j).2 < 2 ^ 32 := by
  unfold wordsOf
  split
  · rename_i h
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hv⟩ := h.choose_spec
    rw [hv]
    exact ⟨Nat.mod_lt _ (by norm_num), Nat.mod_lt _ (by norm_num)⟩
  · simp

/-! ## A run's layout -/

theorem recOf_eq {passes : List Pass} (hinj : ∀ {a a' pos pos' : ℕ} {p p' : Pass} {r r' : UnitRecord},
      passes[a]? = some p → p.records[pos]? = some r → passes[a']? = some p' → p'.records[pos']? = some r' →
      r.matmul.index = r'.matmul.index → a = a' ∧ pos = pos')
    {a pos : ℕ} {p : Pass} {r : UnitRecord} (hp : passes[a]? = some p) (hr : p.records[pos]? = some r) :
    recOf passes r.matmul.index = some r := by
  unfold recOf
  cases h : (passes.flatMap (·.records)).find? (·.matmul.index == r.matmul.index) with
  | none =>
    have := List.find?_eq_none.1 h r (List.mem_flatMap.2 ⟨p, List.mem_of_getElem? hp, List.mem_of_getElem? hr⟩)
    simp at this
  | some r' =>
    obtain ⟨p', hp', hr'⟩ := List.mem_flatMap.1 (List.mem_of_find?_eq_some h)
    obtain ⟨a', ha'⟩ := List.getElem?_of_mem hp'
    obtain ⟨pos', hpos'⟩ := List.getElem?_of_mem hr'
    obtain ⟨rfl, rfl⟩ := hinj hp hr ha' hpos' (by have := List.find?_some h; simp only [beq_iff_eq] at this; exact this.symm)
    rw [ha', Option.some.injEq] at hp
    subst hp
    rw [← hpos', hr]

/-- **A planned, served run lies over the workload and trace it shows** (`RunLayout`). -/
theorem layout_of {i : Input} {pl : Plan} (hpl : plan i = .ok pl) (ht : i.testInstance = false)
    (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening) :
    RunLayout pl.passes (workloadOf pl.passes T op) (traceOf pl.passes T op) := by
  have hinj := fun {a a' pos pos' p p' r r'} => @indicesPlaced i pl hpl a a' pos pos' p p' r r'
  refine ⟨served_tiles hpl ht, fun p hp r hr => ?_, hinj⟩
  obtain ⟨a, ha⟩ := List.getElem?_of_mem hp
  obtain ⟨pos, hpos⟩ := List.getElem?_of_mem hr
  have he := recOf_eq hinj ha hpos
  refine ⟨Nat.lt_of_succ_le (List.le_sum_of_mem (List.mem_map_of_mem (f := fun r : UnitRecord => r.matmul.index + 1)
    (List.mem_flatMap.2 ⟨p, hp, hr⟩))), ?_⟩
  simp only [workloadOf, traceOf, he, Option.map_some, Option.getD_some, Option.isSome_some, and_self]

/-! ## Binding -/

/-- The messages hashed in checking one row of an opening are among the tile's. -/
theorem hashed_a {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} {o : TileOpening} {lo : LeafOpening} {d : RowsDomain}
    (ht : p.tile? tid = some (pos, rows, cols)) (hlo : lo ∈ o.a)
    (hd : rowsDomain (activationBinding p.salt p.records[pos]!.matmul.index) p.records[pos]!.matmul.index
      p.records[pos]!.matmul.m HM96 false = .ok d) : rowsHashed d lo ⊆ tileHashed p tid o := fun x hx => by
  unfold tileHashed
  rw [ht]
  refine List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.2 ⟨lo, hlo, ?_⟩)))
  simp only [treeHashed]
  rw [hd]
  exact hx

theorem hashed_b {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} {o : TileOpening} {lo : LeafOpening} {d : RowsDomain}
    (ht : p.tile? tid = some (pos, rows, cols)) (hlo : lo ∈ o.b)
    (hd : rowsDomain (weightBinding p.records[pos]!.matmul.weight) (-2) p.records[pos]!.matmul.n HM96 false = .ok d) :
    rowsHashed d lo ⊆ tileHashed p tid o := fun x hx => by
  unfold tileHashed
  rw [ht]
  refine List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.2 ⟨lo, hlo, ?_⟩)))
  simp only [treeHashed]
  rw [hd]
  exact hx

theorem opens_ok {dom : Except String RowsDomain} {root : ByteArray} {s : String} {lo : LeafOpening}
    (h : opens dom root s lo = true) : ∃ d, dom = .ok d := by
  cases dom with
  | error => cases h
  | ok d => exact ⟨d, rfl⟩

/-- What a shown tile's check gives: its rows' positions and openings, and the words it forms. -/
theorem shown_means {passes : List Pass} {T : ℕ × ℕ → Prop} {op : ℕ → ℕ → Except String TileOpening}
    {pi tid pos : ℕ} {p : Pass} {o : TileOpening} {rows cols : List ℕ} (h : Shown passes T op pi tid p o pos rows cols) :
    ∃ ops ch, o.a.map (·.position) = rows ∧ o.b.map (·.position) = cols ∧
      o.a.all (opens (rowsDomain (activationBinding p.salt p.records[pos]!.matmul.index) p.records[pos]!.matmul.index
        p.records[pos]!.matmul.m HM96 false) p.rootsA[pos]! ROW_SCHEMA) ∧
      o.b.all (opens (rowsDomain (weightBinding p.records[pos]!.matmul.weight) (-2) p.records[pos]!.matmul.n HM96 false)
        ((p.weightRoots.lookup p.records[pos]!.matmul.weight).getD ByteArray.empty) ROW_SCHEMA) ∧
      formed p (noiseOf p tid) rows cols p.records[pos]!.matmul o = .ok (ops, ch) ∧
      Words.leaf ch = openedValue o.leaf.value := by
  obtain ⟨-, -, -, hacc, ht⟩ := h
  obtain ⟨_, hb⟩ := hacc.means
  obtain ⟨pos', rows', cols', ops, ch, ht', ha, hb, -, hoa, hob, -, hf, hl, -⟩ := tileAcceptMeans p _ tid o _ hb
  rw [ht, Option.some.injEq, Prod.mk.injEq, Prod.mk.injEq] at ht'
  obtain ⟨rfl, rfl, rfl⟩ := ht'
  exact ⟨ops, ch, ha, hb, hoa, hob, hf, hl⟩

/-- Two tiles of one record that share a cell are one tile. -/
theorem tile_unique {p : Pass} (h64 : p.scheme.tileM = 64 ∧ p.scheme.tileN = 64) {tid tid' pos i j : ℕ}
    {rows cols rows' cols' : List ℕ} (ht : p.tile? tid = some (pos, rows, cols))
    (ht' : p.tile? tid' = some (pos, rows', cols')) (hi : i ∈ rows) (hi' : i ∈ rows') (hj : j ∈ cols)
    (hj' : j ∈ cols') : tid = tid' := by
  have key : ∀ {tid : ℕ} {rows cols : List ℕ}, p.tile? tid = some (pos, rows, cols) → i ∈ rows → j ∈ cols →
      ∃ x, tid = p.offsets[pos]! + x ∧ x / nblocks p.records[pos]!.matmul.n 64 = i / 64 ∧
        x % nblocks p.records[pos]!.matmul.n 64 = j / 64 ∧ x < nblocks p.records[pos]!.matmul.m 64 *
          nblocks p.records[pos]!.matmul.n 64 := fun {tid rows cols} ht hi hj => by
    obtain ⟨hp, x, hx, rfl, hg⟩ := tile?_some ht
    have h1 : (grid p.scheme p.records[pos])[x]? = some (rows, cols) := by
      rw [List.getElem?_eq_getElem hx, ← getElem!_pos _ x hx, hg]
    rw [grid, tiles_getElem?, h64.1, h64.2] at h1
    rw [getElem!_pos p.records pos hp]
    split at h1
    · rename_i hlt
      simp only [Option.some.injEq, Prod.mk.injEq] at h1
      obtain ⟨rfl, rfl⟩ := h1
      rw [mem_block] at hi hj
      refine ⟨x, rfl, ?_, ?_, hlt⟩
      · generalize x / nblocks p.records[pos].matmul.n 64 = q at hi; omega
      · generalize x % nblocks p.records[pos].matmul.n 64 = q at hj; omega
    · cases h1
  obtain ⟨x, rfl, h1, h2, -⟩ := key ht hi hj
  obtain ⟨x', rfl, h1', h2', -⟩ := key ht' hi' hj'
  rw [← Nat.div_add_mod x (nblocks p.records[pos]!.matmul.n 64), ← Nat.div_add_mod x' (nblocks p.records[pos]!.matmul.n 64),
    h1, h2, h1', h2']

/-! ## Extraction -/

section
variable {passes : List Pass} {T : ℕ × ℕ → Prop} {op : ℕ → ℕ → Except String TileOpening}

/-- A shown row is the row `rowsOf` reads, if any two shown rows at one position of one key bind. -/
theorem rowsOf_eq {side : TileOpening → List LeafOpening} {key : UnitRecord → ℕ} (hb : ¬ BreakOn passes T op)
    (hbind : ∀ pi tid p o pos rows cols lo pi' tid' p' o' pos' rows' cols' lo',
      Shown passes T op pi tid p o pos rows cols → Shown passes T op pi' tid' p' o' pos' rows' cols' →
      key p.records[pos]! = key p'.records[pos']! → lo ∈ side o → lo' ∈ side o' → lo.position = lo'.position →
      lo.value = lo'.value ∨ Collides (tileHashed p tid o) (tileHashed p' tid' o'))
    {pi tid pos : ℕ} {p : Pass} {o : TileOpening} {rows cols : List ℕ} {lo : LeafOpening}
    (h : Shown passes T op pi tid p o pos rows cols) (hlo : lo ∈ side o) :
    rowsOf passes T op side key (key p.records[pos]!) lo.position = w32 (openedValue lo.value) := by
  have hex : ∃ v, ShowsRow passes T op side key (key p.records[pos]!) lo.position v :=
    ⟨_, pi, tid, p, o, pos, rows, cols, lo, h, rfl, hlo, rfl, rfl⟩
  unfold rowsOf
  rw [choose_of hex]
  obtain ⟨pi', tid', p', o', pos', rows', cols', lo', h', hk, hlo', hpos, hv⟩ := hex.choose_spec
  rw [hv]
  rcases hbind _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ h' h hk hlo' hlo hpos with he | hc
  · rw [he]
  · exact absurd ⟨pi', tid', pi, tid, p', p, o', o, h'.1, h.1, h'.2.1, h.2.1, h'.2.2.1, h.2.2.1, hc⟩ hb

theorem shown_record {pi tid pos : ℕ} {p : Pass} {o : TileOpening} {rows cols : List ℕ}
    (h : Shown passes T op pi tid p o pos rows cols) : p.records[pos]? = some p.records[pos]! := by
  obtain ⟨hp, -⟩ := tile?_some h.2.2.2.2
  rw [List.getElem?_eq_getElem hp, getElem!_pos p.records pos hp]

/-- **Every shown tile opens the values the run shows**, or two shown openings collide. -/
theorem extract_on {i : Input} {pl : Plan} (hpl : plan i = .ok pl) (ht : i.testInstance = false)
    (hone : OneOperand pl.passes) (T : ℕ × ℕ → Prop) (op : ℕ → ℕ → Except String TileOpening) :
    (∀ pi tid p o pos rows cols g, Shown pl.passes T op pi tid p o pos rows cols →
      TileOf p tid (workloadOf pl.passes T op) g →
      ∃ c, traceOf pl.passes T op ((auditTiling 64 64 (workloadOf pl.passes T op).layout).unit g) = some c ∧
        OpensCommitted p tid o (workloadOf pl.passes T op)
          ((auditTiling 64 64 (workloadOf pl.passes T op).layout).unit g) c ∧
        commitHashed p tid c = leafHashed p tid o) ∨ BreakOn pl.passes T op := by
  by_cases hb : BreakOn pl.passes T op
  · exact .inr hb
  left
  have hinj := fun {a a' pos pos' p p' r r'} => @indicesPlaced i pl hpl a a' pos pos' p p' r r'
  have h64 := served_tiles hpl ht
  -- two shown tiles of one call are of one pass and record
  have same : ∀ {pi tid p o pos rows cols pi' tid' p' o' pos' rows' cols'},
      Shown pl.passes T op pi tid p o pos rows cols → Shown pl.passes T op pi' tid' p' o' pos' rows' cols' →
      p.records[pos]!.matmul.index = p'.records[pos']!.matmul.index → pi = pi' ∧ p = p' ∧ pos = pos' :=
    fun {pi tid p o pos rows cols pi' tid' p' o' pos' rows' cols'} h h' he => by
      obtain ⟨rfl, rfl⟩ := hinj h.2.1 (shown_record h) h'.2.1 (shown_record h') he
      exact ⟨rfl, Option.some.inj (h.2.1.symm.trans h'.2.1), rfl⟩
  have hA := fun {pi tid p o pos rows cols lo} => @rowsOf_eq pl.passes T op (·.a) (·.matmul.index) hb
    (fun pi tid p o pos rows cols lo pi' tid' p' o' pos' rows' cols' lo' h h' hk hlo hlo' hpos => by
      obtain ⟨rfl, rfl, rfl⟩ := same h h' hk
      obtain ⟨-, -, -, -, hoa, -⟩ := shown_means h
      obtain ⟨-, -, -, -, hoa', -⟩ := shown_means h'
      have ho := List.all_eq_true.1 hoa lo hlo
      have ho' := List.all_eq_true.1 hoa' lo' hlo'
      obtain ⟨d, hd⟩ := opens_ok ho
      rw [hd] at ho ho'
      exact (openingBinds _ _ _ _ d _ _ lo lo' hd hpos ho ho').imp_right fun hc =>
        Collides.mono (L := rowsHashed d lo) (L' := rowsHashed d lo') hc (hashed_a h.2.2.2.2 hlo hd)
          (hashed_a h'.2.2.2.2 hlo' hd)) pi tid p o pos rows cols lo
  have hB := fun {pi tid p o pos rows cols lo} => @rowsOf_eq pl.passes T op (·.b) (·.matmul.weight) hb
    (fun pi tid p o pos rows cols lo pi' tid' p' o' pos' rows' cols' lo' h h' hk hlo hlo' hpos => by
      obtain ⟨hn, hr⟩ := hone p (List.mem_of_getElem? h.2.1) p' (List.mem_of_getElem? h'.2.1) _
        (List.mem_of_getElem? (shown_record h)) _ (List.mem_of_getElem? (shown_record h')) hk
      obtain ⟨-, -, -, -, -, hob, -⟩ := shown_means h
      obtain ⟨-, -, -, -, -, hob', -⟩ := shown_means h'
      have ho := List.all_eq_true.1 hob lo hlo
      have ho' := List.all_eq_true.1 hob' lo' hlo'
      rw [← hk, ← hn, ← hr] at ho'
      obtain ⟨d, hd⟩ := opens_ok ho
      rw [hd] at ho ho'
      have hd' : rowsDomain (weightBinding p'.records[pos']!.matmul.weight) (-2) p'.records[pos']!.matmul.n HM96 false =
          .ok d := by rw [← hk, ← hn]; exact hd
      exact (openingBinds _ _ _ _ d _ _ lo lo' hd hpos ho ho').imp_right fun hc =>
        Collides.mono (L := rowsHashed d lo) (L' := rowsHashed d lo') hc (hashed_b h.2.2.2.2 hlo hd)
          (hashed_b h'.2.2.2.2 hlo' hd')) pi tid p o pos rows cols lo
  intro pi tid p o pos rows cols g h hof
  obtain ⟨pos', rows', cols', ht', -, hunit, -, hk, -, hw, -⟩ := hof
  rw [h.2.2.2.2, Option.some.injEq, Prod.mk.injEq, Prod.mk.injEq] at ht'
  obtain ⟨rfl, rfl, rfl⟩ := ht'
  have hrec := recOf_eq hinj h.2.1 (shown_record h)
  rw [hunit] at hk hw ⊢
  simp only [traceOf, hrec, Option.map_some, Option.some.injEq, exists_eq_left']
  obtain ⟨ops, ch, ha, hbp, -, -, hf, hl⟩ := shown_means h
  obtain ⟨wn', -, henc, hch⟩ := Assembly.formed_ok hf
  have hsa := sizes_of (k := p.records[pos]!.matmul.k)
    (encode_rowA (by simp [← ha]) henc |> fun h x hx => (h x (by simpa [← ha] using hx)).1)
  have hsb := sizes_of (k := p.records[pos]!.matmul.k)
    (encode_rowB (by simp [← hbp]) henc |> fun h x hx => (h x (by simpa [← hbp] using hx)).1)
  -- the tile's words are the ones the run shows
  have hwords : ∀ a < rows.length, ∀ b < cols.length,
      wordsOf pl.passes T op p.records[pos]!.matmul.index rows[a]! cols[b]! = ((ch.c[a]!)[b]! % 2 ^ 32, (ch.u[a]!)[b]! % 2 ^ 32) := by
    intro a ha' b hb'
    have hra : rows[a]? = some rows[a]! := by rw [getElem!_pos rows a ha']; exact List.getElem?_eq_getElem ha'
    have hcb : cols[b]? = some cols[b]! := by rw [getElem!_pos cols b hb']; exact List.getElem?_eq_getElem hb'
    have hex : ∃ t, ShowsWords pl.passes T op p.records[pos]!.matmul.index rows[a]! cols[b]! t :=
      ⟨_, pi, tid, p, o, pos, rows, cols, a, b, ops, ch, h, rfl, hra, hcb, hf, rfl⟩
    unfold wordsOf
    rw [choose_eq hex]
    obtain ⟨pi', tid', p', o', pos', rows', cols', a', b', ops', ch', h', hu, hra', hcb', hf', hv⟩ := hex.choose_spec
    obtain ⟨rfl, rfl, rfl⟩ := same h h' hu.symm
    have hi := List.mem_of_getElem? hra'
    have hj := List.mem_of_getElem? hcb'
    obtain rfl := tile_unique (h64 p (List.mem_of_getElem? h.2.1)) h'.2.2.2.2 h.2.2.2.2 hi
      (by rw [getElem!_pos rows a ha']; exact List.getElem_mem ha') hj
      (by rw [getElem!_pos cols b hb']; exact List.getElem_mem hb')
    have e := h'.2.2.2.2
    rw [h.2.2.2.2, Option.some.injEq, Prod.mk.injEq, Prod.mk.injEq] at e
    obtain ⟨-, rfl, rfl⟩ := e
    obtain rfl := Except.ok.inj (h.2.2.1.symm.trans h'.2.2.1)
    rw [hf, Except.ok.injEq, Prod.mk.injEq] at hf'
    obtain ⟨rfl, rfl⟩ := hf'
    have hnd := Cap.tile_nodup h.2.2.2.2
    obtain rfl := (List.Nodup.getElem?_inj ha' hnd.1).1 (hra.trans hra'.symm)
    obtain rfl := (List.Nodup.getElem?_inj hb' hnd.2).1 (hcb.trans hcb'.symm)
    exact hv
  obtain ⟨hcs, hus, hsz⟩ := Assembly.checked_shape hch
  obtain ⟨e1, e2, e3⟩ := Assembly.encode_shape (by simp [← ha]) (by simp [← hbp]) henc
  have hcw := commitWords_low (c := ⟨rowsOf pl.passes T op (·.a) (·.matmul.index) p.records[pos]!.matmul.index,
      fun i j => (wordsOf pl.passes T op p.records[pos]!.matmul.index i j).1,
      fun i j => (wordsOf pl.passes T op p.records[pos]!.matmul.index i j).2⟩) (rows := rows) (cols := cols) (ch := ch)
    (by omega) (by omega) (fun a ha' => by rw [← e1] at ha'; rw [(hsz a ha').1, (hsz a ha').2]; omega)
    fun a ha' b hb' => by simp only [hwords a ha' b hb', and_self]
  refine ⟨fun pos' rows' cols' ht' => ?_, ?_⟩
  · rw [h.2.2.2.2, Option.some.injEq, Prod.mk.injEq, Prod.mk.injEq] at ht'
    obtain ⟨rfl, rfl, rfl⟩ := ht'
    rw [hk, hw]
    refine ⟨?_, ?_, by rw [← hl, hcw, leaf_low], fun _ _ l _ => rowsOf_lt _ _ l, fun _ _ l _ => rowsOf_lt _ _ l,
      fun _ _ _ _ => wordsOf_lt _ _ _⟩
    · rw [← ha, List.map_map]
      refine List.map_congr_left fun lo hlo => ?_
      simp only [Function.comp, rowBytesOf_eq]
      rw [hA h hlo, wordBytes_w32 (hsa lo hlo)]
    · show _ = cols.map (rowBytesOf (rowsOf pl.passes T op (·.b) (·.matmul.weight) p.records[pos]!.matmul.weight) _)
      rw [← hbp, List.map_map]
      refine List.map_congr_left fun lo hlo => ?_
      simp only [Function.comp, rowBytesOf_eq]
      rw [hB h hlo, wordBytes_w32 (hsb lo hlo)]
  · rw [Assembly.commitHashed_eq h.2.2.2.2, Assembly.leafHashed_eq h.2.2.2.2 hf, hcw, leafBytes_low]

end

/-! ## The run's salt and roots -/

theorem salt_of {i : Input} {pl : Plan} (hpl : plan i = .ok pl) : ∀ p ∈ pl.passes, bytesNat p.salt = runSalt pl.passes :=
  fun p hp => by rw [runSalt, (planMeans i pl hpl).2.2.1 p hp]

theorem root_of {passes : List Pass} (hone : OneOperand passes) : ∀ p ∈ passes, ∀ r ∈ p.records,
    bytesNat ((p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty) = runRoot passes r.matmul.weight := by
  intro p hp r hr
  unfold runRoot
  split
  · rename_i p' r' h
    have hw : r'.matmul.weight = r.matmul.weight := by simpa using List.find?_some h
    obtain ⟨p'', hp'', hm⟩ := List.mem_flatMap.1 (List.mem_of_find?_eq_some h)
    obtain ⟨r'', hr'', he⟩ := List.mem_map.1 hm
    simp only [Prod.mk.injEq] at he
    obtain ⟨h1, h2⟩ := he
    rw [← h2] at hw
    rw [← h1, (hone p hp p'' hp'' r hr r'' hr'' hw.symm).2]
  · rename_i h
    have := List.find?_eq_none.1 h (p, r) (List.mem_flatMap.2 ⟨p, hp, List.mem_map_of_mem hr⟩)
    simp at this

theorem leafHashed_sub {p : Pass} {tid pos : ℕ} {rows cols : List ℕ} {o : TileOpening}
    (ht : p.tile? tid = some (pos, rows, cols)) : leafHashed p tid o ⊆ tileHashed p tid o := by
  unfold tileHashed
  rw [ht]
  exact List.subset_append_right _ _

/-! ## The headlines -/

/-- **`accept_good` with no `Committed`.** Each tile an accepted, served run requested that carries a ticket is good at the
values the prover's own openings show (`workloadOf`, `traceOf` on the requested tiles), under the run's salt and roots,
or was found over its inert-work bound, or two of the prover's openings collide. Only the requested tiles' values are
pinned: every other position is zero. -/
theorem opened_good (H : Q → R) (s : S) {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan}
    (h : (check i opener).accept = true) (hpl : plan i = .ok pl) (ht : i.testInstance = false)
    (hone : OneOperand pl.passes) {c : _root_.Pouw.PearlPlus.Sample.Cell} (hc : c ∈ cells pl.passes) (hdo : c.weight.1 ∈ pl.todo)
    (hw : tileCells c ≠ 0) :
    GoodCell (fun _ : S => runSalt pl.passes) (runRoot pl.passes) H s pl.passes
        (workloadOf pl.passes (· ∈ pl.todo) opener) (traceOf pl.passes (· ∈ pl.todo) opener) c ∨
      (∃ o why, opener c.i c.weight.1.2 = .ok o ∧
        checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) ∨
      SelfBreak pl opener := by
  rcases extract_on hpl ht hone (· ∈ pl.todo) opener with hx | hb
  swap
  · exact .inr (.inr hb)
  have hL := layout_of hpl ht (· ∈ pl.todo) opener
  refine cell_good _ _ H s h hpl hL (salt_of hpl) (root_of hone) hc hdo hw fun o cm ho hacc hcm => ?_
  have hpi := (mem_cells.1 hc).1
  have hof := cell_tileOf hL hc
  obtain ⟨pos, rows, cols, ht', -⟩ := id hof
  obtain ⟨cm', hcm', hoc, hh⟩ := hx _ _ _ _ pos rows cols _ ⟨hdo, hpi, ho, hacc, ht'⟩ hof
  rw [hcm, Option.some.injEq] at hcm'
  subst hcm'
  refine ⟨o, hacc, hoc, fun hcol => ⟨_, _, _, _, c.p, c.p, o, o, hdo, hdo, hpi, hpi, ho, ho,
    hcol.mono (List.Subset.refl _) fun x hx => ?_⟩⟩
  rcases List.mem_append.1 hx with hx | hx
  · exact hx
  · exact leafHashed_sub ht' ((show commitHashed c.p c.weight.1.2 cm = leafHashed c.p c.weight.1.2 o from hh) ▸ hx)

open Classical in
/-- An accepted opening of tile `tid` of pass `pi`, where one exists. -/
noncomputable def opChoice (passes : List Pass) (pi tid : ℕ) : Except String TileOpening :=
  if h : ∃ o, Accepted passes[pi]! tid o then .ok h.choose else .error "no accepted opening"

/-- **Its second case is evidence of nothing**: it is about openings chosen, not sent, and SHA-512 has collisions, so it
can't be excluded. Over a planned, served run whose fixed operands are one each, `Committed` holds of the run's salt and
roots, the workload and trace one accepted opening of every tile shows, and those openings, unless two of them collide.
What it shows is what `Committed` adds to an accepted run: one agreeing opening for every tile that has any. -/
theorem committed_or_unbound (s : S) {i : Input} {pl : Plan} (hpl : plan i = .ok pl) (ht : i.testInstance = false)
    (hone : OneOperand pl.passes) :
    (∃ U τ ref, Committed (fun _ : S => runSalt pl.passes) (runRoot pl.passes) s pl.passes U τ ref) ∨
      BreakOn pl.passes (fun _ => True) (opChoice pl.passes) := by
  rcases extract_on hpl ht hone (fun _ => True) (opChoice pl.passes) with hx | hb
  swap
  · exact .inr hb
  refine .inl ⟨workloadOf pl.passes (fun _ => True) (opChoice pl.passes),
    traceOf pl.passes (fun _ => True) (opChoice pl.passes), fun pi tid => match opChoice pl.passes pi tid with | .ok o => o | .error _ => default,
    (layout_of hpl ht _ _).unit, salt_of hpl, root_of hone, fun pi p tid o g c hp ho hof hc => ?_⟩
  have hp! : pl.passes[pi]! = p := by rw [List.getElem!_eq_getElem?_getD, hp]; rfl
  subst hp!
  have hex : ∃ o, Accepted pl.passes[pi]! tid o := ⟨o, ho⟩
  have hop : opChoice pl.passes pi tid = .ok hex.choose := by unfold opChoice; exact choose_of hex
  obtain ⟨pos, rows, cols, ht', -⟩ := id hof
  obtain ⟨c', hc', hoc, -⟩ := hx pi tid _ _ pos rows cols g ⟨trivial, hp, hop, hex.choose_spec, ht'⟩ hof
  rw [hc, Option.some.injEq] at hc'
  subst hc'
  simp only [hop]
  exact ⟨hex.choose_spec, hoc⟩

/-- **Open: the roots bind before the coins.** Every planned, served run with one root and one `n` per fixed operand has
a workload, trace and reference openings fixed by its public data alone, its roots among them, behind which it is
`Committed`. It would close the gap between `opened_good`, which an accepted run gives, and `published_good`, which takes
`Committed`. `committed_or_unbound` gives it unless chosen openings collide, which SHA-512 can't exclude: it holds of
SHA-512 only computationally, as binding of every tree before the coins. And `check` doesn't force its premise
`OneOperand` (the umbrella's "For Core"). -/
def RootsBind (S : Type) (s : S) : Prop :=
  ∀ (i : Input) (pl : Plan), plan i = .ok pl → i.testInstance = false → OneOperand pl.passes →
    ∃ U τ ref, Committed (fun _ : S => runSalt pl.passes) (runRoot pl.passes) s pl.passes U τ ref

end Verity.Constructions.Pouw
