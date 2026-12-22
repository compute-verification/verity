import Proofs.Flock.Argument.Statement.Sample
import Proofs.Flock.Argument.Headline
import evidence.Constructions.Flock.Spot
import evidence.Constructions.Flock.Reading

/-!
# The table of a selected child, from the verifier's own setup

The fields of `Selects` for the statement the verifier sets up for a selected child (`Registered.setting`),
from the setup-level facts of `Statement/Sample.lean`. `Premises.selected`: the child's table has population
`2 * blocks`, claims instance `2i + k` alone, and its three digests are the commitments the registration
selects for the child from the two commitment messages. `Premises.same_circuit` and `rows_of_registered`:
it has the wiring and the three rows of a registered table of the same circuit file. `Premises.selects`
states every field for one child.

One hypothesis stays: `r.filler.size = 128`, the registration's filler is a 128-byte commitment. `Registered.file`
checks the size of the rows it is given and not the filler's, and the filler's size places an instance's rows in
the file's body (`file_slices`).
-/

set_option autoImplicit false

namespace FlockArgument

open Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open Verity.Flock.Argument (Table table)

/-- **`Selects.wiring` and `Selects.rows` between two runs of one circuit file**: the tables of two settings
with the same tags, circuit file and tables have the same wiring and rows. -/
theorem Premises.same_circuit {s s' : Verity.Flock.Argument.Setting} {t t' : Stmt} {tb tb' : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {l' : Verity.Security.Ports tb'.circuit.Gate 1024}
    {sch sch' : _root_.Flock.Schedule} {m k0 m' k0' : ℕ} {l₀ l₁ l₀' l₁' : Accounting.Level}
    {rest rest' : List Accounting.Level} {ext ext' : ℕ} (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)
    (P' : Premises s' t' tb' l' sch' m' k0' l₀' l₁' rest' ext')
    (tags : s.profile.files.tags = s'.profile.files.tags)
    (circuit : s.profile.files.circuitFile = s'.profile.files.circuitFile)
    (tables : s.profile.files.tables = s'.profile.files.tables) :
    tb.wiring = tb'.wiring ∧ tb.rows = tb'.rows := by
  have h := HiddenExec.setupHidden_parseC P.tags.flat
    (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count P.setup).1
  have h' := HiddenExec.setupHidden_parseC P'.tags.flat
    (setupHidden_of_plain P'.tags.hidden P'.tags.hm96 P'.count P'.setup).1
  rw [tags, circuit, tables] at h
  exact table_shape (Except.ok.inj (h'.symm.trans h)) P.table P'.table

/-- **`Selects.wiring` and `Selects.rows` at a registered table**: a table with the wiring and rows of a table
whose layout the verifier accepts has its chain's wiring, and its rows are the chain's three. -/
theorem rows_of_registered {t tb : Table} {L : Verity.Security.Sampled.PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    (registered : t.layout = .ok L) (wiring : tb.wiring = t.wiring) (rows : tb.rows = t.rows) :
    tb.wiring = t.chain.wiring ∧
      tb.rows.map (·.gates) =
        [(List.range t.chain.first).map (· + 1), (t.rows.map (·.gates)).getD 1 [], t.chain.out.toList] := by
  obtain ⟨-, -, -, r, hr, -⟩ := Verity.Flock.Argument.Table.layout_eq registered
  refine ⟨wiring, ?_⟩
  rw [rows, hr]
  rfl

/-- **The digests the chain's table gives a child are the commitments the registration selects for it**
from the two commitment messages, as bits. The two functions are `first` and `second` of
`evidence.Constructions.Flock.Binding` at the chain's layout, which this module cannot import. -/
theorem table_selected (c : Verity.Flock.Argument.Chain) (r₁ : List ℕ) {blocks : ℕ} (stageOne stageTwo : ByteArray)
    (i : Fin blocks) (k : Fin 2) :
    (c.table r₁ i k (fun j q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageOne (4 * j.val + q)))
        (fun q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageTwo q))).map (·.2) =
      ((Verity.Flock.Argument.pairs blocks).select (Verity.Flock.Argument.entry stageOne) (Verity.Flock.Argument.entry stageTwo) i k).map (Verity.Flock.Argument.rowBits 1024) := by
  fin_cases k <;>
    simp [Verity.Flock.Argument.Chain.table, Verity.Security.Sampled.PortShape.select, Verity.Security.Sampled.PortShape.read, Verity.Flock.Argument.pairs]

/-- `Rows.change` keeps the body it is given. -/
theorem change_body {x y : Verity.Flock.Argument.Rows} {names : Array String} {body : ByteArray}
    (h : Verity.Flock.Argument.Rows.change x names body = .ok y) : y.body = body := by
  unfold Verity.Flock.Argument.Rows.change at h
  dsimp only at h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  cases h
  rfl

theorem foldl_append (cs : List ByteArray) (b : ByteArray) :
    cs.foldl (· ++ ·) b = b ++ cs.foldl (· ++ ·) ByteArray.empty := by
  induction cs generalizing b with
  | nil => simp
  | cons c cs ih => rw [List.foldl_cons, ih, List.foldl_cons, ih (b := ByteArray.empty ++ c), ByteArray.empty_append,
      ByteArray.append_assoc]

theorem concat_size (w : ℕ) : ∀ (cs : List ByteArray), (∀ c ∈ cs, c.size = w) →
    (cs.foldl (· ++ ·) ByteArray.empty).size = w * cs.length
  | [], _ => by simp
  | c :: cs, hs => by
      rw [List.foldl_cons, foldl_append, ByteArray.empty_append, ByteArray.size_append, hs c (by simp),
        concat_size w cs (fun c hc => hs c (by simp [hc])), List.length_cons, Nat.mul_succ]
      omega

/-- Chunk `h` of a concatenation of chunks of one width. -/
theorem concat_extract (w : ℕ) : ∀ (cs : List ByteArray) (h : ℕ) (hh : h < cs.length), (∀ c ∈ cs, c.size = w) →
    (cs.foldl (· ++ ·) ByteArray.empty).extract (w * h) (w * h + w) = cs[h]
  | c :: cs, 0, _, hs => by
      have hc := hs c (by simp)
      rw [List.foldl_cons, foldl_append, ByteArray.empty_append, ByteArray.extract_append]
      simp [← hc]
  | c :: cs, h + 1, hh, hs => by
      have hc := hs c (by simp)
      rw [List.foldl_cons, foldl_append, ByteArray.empty_append, ByteArray.extract_append, hc,
        show w * (h + 1) - w = w * h by rw [Nat.mul_succ]; omega,
        show w * (h + 1) + w - w = w * h + w by rw [Nat.mul_succ]; omega,
        concat_extract w cs h (by simpa using hh) (fun c hc => hs c (by simp [hc]))]
      have : c.extract (w * (h + 1)) (w * (h + 1) + w) = ByteArray.empty := by
        rw [ByteArray.extract_eq_empty_iff, hc, Nat.mul_succ]; omega
      rw [this, ByteArray.empty_append]
      simp

/-- **The slices of the file the registration writes for an instance are the rows it was given**: when the
file's body, after byte `nl`, has the length of `2 * blocks` instances of three 128-byte rows. -/
theorem file_slices {r : Verity.Flock.Argument.Registered} {h : ℕ} {rows : List ByteArray} {pub : ByteArray}
    (hf : r.file h rows = .ok pub) (hh : h < 2 * r.blocks) (three : r.rows.size = 3)
    (filler : r.filler.size = 128) {nl : ℕ}
    (size : (pub.extract (nl + 1) pub.size).size = 384 * (2 * r.blocks)) (j : ℕ) (hj : j < 3) :
    (pub.extract (nl + 1) pub.size).extract (128 * (3 * h + j)) (128 * (3 * h + j) + 128) =
      rows.getD j ByteArray.empty := by
  unfold Verity.Flock.Argument.Registered.file at hf
  dsimp only at hf
  split at hf
  case isFalse => cases hf
  rename_i checked
  obtain ⟨y, hy, hf⟩ := except_bind_ok hf
  have hb := change_body hy
  obtain rfl : y.file = pub := Except.ok.inj hf
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at checked
  obtain ⟨len, sz⟩ := checked
  have sz' : ∀ c ∈ rows, c.size = 128 := fun c hc => sz c hc
  generalize hcat : rows.foldl (· ++ ·) ByteArray.empty = cat at hb
  generalize hoth : Array.foldl (fun b _ => b ++ r.filler) ByteArray.empty r.rows = other at hb
  have hbody : y.body =
      ((List.range (2 * r.blocks)).map fun g => if (g == h) = true then cat else other).foldl (· ++ ·)
        ByteArray.empty := by
    rw [hb, List.foldl_map]
  have hcat_size : cat.size = 384 := by rw [← hcat, concat_size 128 rows sz', len, three]
  have hother : other.size = 384 := by
    have : other = ((r.rows.toList.map fun _ => r.filler)).foldl (· ++ ·) ByteArray.empty := by
      rw [← hoth, ← Array.foldl_toList, List.foldl_map]
    rw [this, concat_size 128 _ (by simp [filler])]
    simp [three]
  have hchunks : ∀ c ∈ (List.range (2 * r.blocks)).map fun g => if (g == h) = true then cat else other,
      c.size = 384 := by
    intro c hc
    obtain ⟨g, -, rfl⟩ := List.mem_map.1 hc
    split <;> assumption
  have hbsize : y.body.size = 384 * (2 * r.blocks) := by
    rw [hbody, concat_size 384 _ hchunks]
    simp
  have hfile : y.file = (y.header ++ "\n").toUTF8 ++ y.body := rfl
  have hsuf : y.file.extract (nl + 1) y.file.size = y.body := by
    rw [hfile] at size ⊢
    have hk : nl + 1 = (y.header ++ "\n").toUTF8.size := by
      simp only [ByteArray.size_extract, ByteArray.size_append] at size
      omega
    exact ByteArray.extract_append_eq_right hk ByteArray.size_append
  rw [hsuf]
  have h1 : y.body.extract (128 * (3 * h + j)) (128 * (3 * h + j) + 128) =
      (y.body.extract (384 * h) (384 * h + 384)).extract (128 * j) (128 * j + 128) := by
    rw [extract_extract' (by omega) (by omega)]
    congr 1 <;> omega
  rw [h1, hbody, concat_extract 384 _ h (by simpa using hh) hchunks]
  simp only [List.getElem_map, List.getElem_range, beq_self_eq_true, ite_true]
  rw [← hcat, concat_extract 128 rows j (by omega) sz']
  simp [List.getD_eq_getElem?_getD, show j < rows.length by omega]

/-- **The table of a run's statement at a one-unit subset sample**: it claims that unit alone, of the sample's
population, and its commitments are that unit's 128-byte slices of the public file's body. -/
theorem Premises.child {s : Verity.Flock.Argument.Setting} {t : Stmt} {tb : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
    {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext n h : ℕ}
    (P : Premises s t tb l sch m k0 l₀ l₁ rest ext) (sample : s.sample = Verity.Flock.Plain.subset n #[h]) :
    tb.population = n ∧ tb.ids = [h] ∧
      ∃ nl, findByte s.profile.files.publicFile 10 = some nl ∧ h < n ∧
        (s.profile.files.publicFile.extract (nl + 1) s.profile.files.publicFile.size).size =
          128 * (n * t.c.ports.size) ∧
        tb.commitments = (((Array.range (n * t.c.ports.size)).map fun i =>
          (s.profile.files.publicFile.extract (nl + 1) s.profile.files.publicFile.size).extract (128 * i)
            (128 * i + 128)).extract (h * t.c.ports.size) (h * t.c.ports.size + t.c.ports.size)).toList := by
  have hs := P.setup
  rw [sample] at hs
  have hst := (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count hs).1
  obtain ⟨hp, hi, -⟩ := table_subset hst P.table
  exact ⟨hp, hi, table_rows hst P.table⟩

/-- **`Selects.population`, `Selects.ids` and `Selects.commitments` at a registered child**: the table of the
statement the verifier sets up for child `k` of block `i` has population `2 * blocks` and claims instance
`2i + k` alone; and when the table has three rows and the registration's filler is a 128-byte
commitment, its three digests are the commitments the registration selects for the child from the
two commitment messages, which as bits are the digests of the chain's table (`table_selected`). -/
theorem Premises.selected {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Verity.Flock.Argument.Setting} {t : Stmt} {tb : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
    {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
    (h : r.setting stageOne stageTwo i k = .ok s) (P : Premises s t tb l sch m k0 l₀ l₁ rest ext) :
    tb.population = 2 * r.blocks ∧ tb.ids = [2 * i.val + k.val] ∧
      (tb.rows.length = 3 → r.filler.size = 128 → ∀ j < 3,
        tb.commitments.getD j .empty = (r.commitments stageOne stageTwo i k).getD j .empty) := by
  obtain ⟨pub, written, hpub, -, sample⟩ := Verity.Flock.Argument.Registered.setting_eq r h
  obtain ⟨hp, hi, nl, -, hlt, hsize, hc⟩ := P.child sample
  refine ⟨hp, hi, fun rows filler j hj => ?_⟩
  have ports : t.c.ports.size = 3 := (table_ports P.table).symm.trans rows
  rw [hpub, ports] at hsize hc
  have three : r.rows.size = 3 := by
    have hf := written
    unfold Verity.Flock.Argument.Registered.file at hf
    dsimp only at hf
    split at hf
    case isFalse => cases hf
    rename_i checked
    simp only [Bool.and_eq_true, beq_iff_eq] at checked
    rw [← checked.1]
    fin_cases k <;> rfl
  rw [hc, slices_getD _ hlt hj]
  exact file_slices written hlt three filler (by rw [hsize]; omega) j hj

/-- **The fields of `Selects` at a registered child.** For the statement the verifier sets up for child `k`
of block `i`, and a registered table of the same tags, circuit file and tables whose layout the verifier
accepts: the child's table has the registered chain's wiring and three rows, population `2 * blocks`, claims
instance `2i + k` alone, its ports are the ones read from it, and, when the registration's filler is a
128-byte commitment, its three digests are the chain's table's at the two commitment messages. -/
theorem Premises.selects {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s s' : Verity.Flock.Argument.Setting} {t t' : Stmt}
    {tb tb' : Table} {l : Verity.Security.Ports tb.circuit.Gate 1024}
    {l' : Verity.Security.Ports tb'.circuit.Gate 1024} {sch sch' : _root_.Flock.Schedule} {m k0 m' k0' : ℕ}
    {l₀ l₁ l₀' l₁' : Accounting.Level} {rest rest' : List Accounting.Level} {ext ext' : ℕ}
    (h : r.setting stageOne stageTwo i k = .ok s) (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)
    (P' : Premises s' t' tb' l' sch' m' k0' l₀' l₁' rest' ext')
    (tags : s.profile.files.tags = s'.profile.files.tags)
    (circuit : s.profile.files.circuitFile = s'.profile.files.circuitFile)
    (tables : s.profile.files.tables = s'.profile.files.tables)
    {L : Verity.Security.Sampled.PortLayout (tb'.chain.circuit (2 * (tb'.population / 2)))}
    (registered : tb'.layout = .ok L) :
    tb.wiring = tb'.chain.wiring ∧ tb.population = 2 * r.blocks ∧ tb.ids = [2 * i.val + k.val] ∧
      tb.ports = .ok l ∧
      tb.rows.map (·.gates) =
        [(List.range tb'.chain.first).map (· + 1), (tb'.rows.map (·.gates)).getD 1 [], tb'.chain.out.toList] ∧
      (r.filler.size = 128 →
        [Verity.Flock.Argument.rowBits 1024 (tb.commitments.getD 0 .empty), Verity.Flock.Argument.rowBits 1024 (tb.commitments.getD 1 .empty),
            Verity.Flock.Argument.rowBits 1024 (tb.commitments.getD 2 .empty)] =
          (tb'.chain.table ((tb'.rows.map (·.gates)).getD 1 []) (blocks := r.blocks) i k
            (fun j q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageOne (4 * j.val + q)))
            (fun q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageTwo q))).map (·.2)) := by
  obtain ⟨hw, hr⟩ := P.same_circuit P' tags circuit tables
  obtain ⟨hw', hrows⟩ := rows_of_registered registered hw hr
  obtain ⟨hp, hi, hc⟩ := P.selected h
  refine ⟨hw', hp, hi, P.ports, hrows, fun filler => ?_⟩
  have three : tb.rows.length = 3 := by simpa using congrArg List.length hrows
  refine Eq.trans ?_ (table_selected tb'.chain _ (blocks := r.blocks) stageOne stageTwo i k).symm
  rw [hc three filler 0 (by omega), hc three filler 1 (by omega), hc three filler 2 (by omega)]
  have hk : k.val = 0 ∨ k.val = 1 := by have := k.isLt; change k.val < 2 at this; omega
  rcases hk with hk | hk <;>
    simp [Verity.Flock.Argument.Registered.commitments, Verity.Flock.Argument.Registered.shape,
      Verity.Security.Sampled.PortShape.select, Verity.Security.Sampled.PortShape.read,
      Verity.Flock.Argument.pairs, hk]

end FlockArgument
