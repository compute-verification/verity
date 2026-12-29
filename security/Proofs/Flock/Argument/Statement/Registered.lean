import Proofs.Flock.Argument.Statement.Sample
import Proofs.Flock.Argument.Statement.Premises
import Proofs.Flock.Argument.Bytes
import evidence.Constructions.Flock.Spot
import evidence.Constructions.Flock.Reading

/-!
# The table of a selected child, from the verifier's own setup

`Premises.selects`: the table of the statement the verifier sets up for child `k` of block `i` claims instance `2i + k`
alone, has the registered circuit's wiring and rows, and its three digests are the commitments the registration selects
for the child from the two commitment messages.
-/

set_option autoImplicit false

namespace FlockArgument

open Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open Verity.Flock.Argument (Table table Chain rowBits entry pairs)

/-- The second row of a table: the input of an instance that is not its first port. -/
def middle (t : Table) : List ℕ := (t.rows.map (·.gates)).getD 1 []

/-- **`tb`, with the ports `l`, is Flock's table for child `k` of block `i`** of the chain `c` of `blocks` pairs, whose
middle row is `r₁`, under the commitments `one` and `two`: it claims instance `2i + k` alone, with the chain's wiring and
three rows, and its digests are the child's. The executable's `sameStatement` checks each field. -/
structure Selected (c : Chain) (r₁ : List ℕ) {blocks : ℕ} (i : Fin blocks) (k : Fin 2)
    (one : Fin blocks → ℕ → Verity.Bits 1024) (two : ℕ → Verity.Bits 1024) (tb : Table)
    (l : Verity.Security.Ports tb.circuit.Gate 1024) : Prop where
  wiring : tb.wiring = c.wiring
  population : tb.population = 2 * blocks
  ids : tb.ids = [2 * i.val + k.val]
  ports : tb.ports = .ok l
  rows : tb.rows.map (·.gates) = [(List.range c.first).map (· + 1), r₁, c.out.toList]
  commitments : [rowBits 1024 (tb.commitments.getD 0 .empty), rowBits 1024 (tb.commitments.getD 1 .empty),
    rowBits 1024 (tb.commitments.getD 2 .empty)] = (c.table r₁ i k one two).map (·.2)

/-- The digests the chain's table gives a child are, as bits, the commitments the registration selects for it from the
two commitment messages. -/
theorem table_selected (c : Chain) (r₁ : List ℕ) {blocks : ℕ} (stageOne stageTwo : ByteArray)
    (i : Fin blocks) (k : Fin 2) :
    (c.table r₁ i k (fun j q => rowBits 1024 (entry stageOne (4 * j.val + q)))
        (fun q => rowBits 1024 (entry stageTwo q))).map (·.2) =
      ((pairs blocks).select (entry stageOne) (entry stageTwo) i k).map (rowBits 1024) := by
  fin_cases k <;>
    simp [Chain.table, Verity.Security.Sampled.PortShape.select, Verity.Security.Sampled.PortShape.read, pairs]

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

/-- The slices of the file the registration writes for an instance are the rows it was given, when the file's body,
after byte `nl`, has the length of `2 * blocks` instances of three 128-byte rows. -/
theorem file_slices {r : Verity.Flock.Argument.Registered} {h : ℕ} {rows : List ByteArray} {pub : ByteArray}
    (hf : r.file h rows = .ok pub) (hh : h < 2 * r.blocks) (three : r.rows.size = 3) {nl : ℕ}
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
  obtain ⟨⟨len, sz⟩, filler⟩ := checked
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

/-- The table the verifier sets up for child `k` of block `i` claims instance `2i + k` alone; when it has three rows,
its digests are the commitments the registration selects for the child. -/
theorem Premises.selected {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Verity.Flock.Argument.Setting} {t : Stmt} {tb : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
    {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
    (h : r.setting stageOne stageTwo i k = .ok s) (P : Premises s t tb l sch m k0 l₀ l₁ rest ext) :
    tb.population = 2 * r.blocks ∧ tb.ids = [2 * i.val + k.val] ∧
      (tb.rows.length = 3 → ∀ j < 3,
        tb.commitments.getD j .empty = (r.commitments stageOne stageTwo i k).getD j .empty) := by
  obtain ⟨pub, written, hpub, -, sample⟩ := Verity.Flock.Argument.Registered.setting_eq r h
  have accepted := tableAccepted_of_plain P.tags.hidden P.tags.hm96 P.count P.tags.untyped P.tags.flat P.setup P.table
  have setup := accepted.setup
  rw [sample] at setup
  obtain ⟨hp, hi, nl, hlt, hsize, hc⟩ := table_subset setup P.table
  refine ⟨hp, hi, fun rows j hj => ?_⟩
  have ports : t.c.ports.size = 3 := accepted.parsed.rows.1.symm.trans rows
  rw [hpub, ports] at hsize hc
  have three : r.rows.size = 3 := by
    have hf := written
    unfold Verity.Flock.Argument.Registered.file at hf
    dsimp only at hf
    split at hf
    case isFalse => cases hf
    rename_i checked
    simp only [Bool.and_eq_true, beq_iff_eq] at checked
    rw [← checked.1.1]
    fin_cases k <;> rfl
  rw [hc, slices_getD _ hlt hj]
  exact file_slices written hlt three (by rw [hsize]; omega) j hj

/-- **The table the verifier sets up for child `k` of block `i`** is the registered chain's for it, at the two
commitment messages. -/
theorem Premises.selects {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s s' : Verity.Flock.Argument.Setting} {t t' : Stmt}
    {tb tb' : Table} {l : Verity.Security.Ports tb.circuit.Gate 1024}
    {l' : Verity.Security.Ports tb'.circuit.Gate 1024} {sch sch' : _root_.Flock.Schedule} {m k0 m' k0' : ℕ}
    {l₀ l₁ l₀' l₁' : Accounting.Level} {rest rest' : List Accounting.Level} {ext ext' : ℕ}
    (h : r.setting stageOne stageTwo i k = .ok s) (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)
    (P' : Premises s' t' tb' l' sch' m' k0' l₀' l₁' rest' ext') (tags : s.profile.files.tags = s'.profile.files.tags)
    (circuit : s.profile.files.circuitFile = s'.profile.files.circuitFile)
    (tables : s.profile.files.tables = s'.profile.files.tables)
    {L : Verity.Security.Sampled.PortLayout (tb'.chain.circuit (2 * (tb'.population / 2)))}
    (registered : tb'.layout = .ok L) :
    Selected tb'.chain (middle tb') (blocks := r.blocks) i k (fun j q => rowBits 1024 (entry stageOne (4 * j.val + q)))
      (fun q => rowBits 1024 (entry stageTwo q)) tb l := by
  have parse := HiddenExec.setupHidden_parseC P.tags.flat
    (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count P.setup).1
  have parse' := HiddenExec.setupHidden_parseC P'.tags.flat
    (setupHidden_of_plain P'.tags.hidden P'.tags.hm96 P'.count P'.setup).1
  rw [tags, circuit, tables] at parse
  obtain ⟨wiring, same⟩ := table_shape (Except.ok.inj (parse'.symm.trans parse)) P.table P'.table
  obtain ⟨-, -, -, r₁, three, -⟩ := Table.layout_eq registered
  have rows : tb.rows.map (·.gates) =
      [(List.range tb'.chain.first).map (· + 1), middle tb', tb'.chain.out.toList] := by
    unfold middle
    rw [same, three]
    rfl
  obtain ⟨hp, hi, hc⟩ := P.selected h
  have count : tb.rows.length = 3 := by simpa using congrArg List.length rows
  refine ⟨wiring, hp, hi, P.ports, rows, Eq.trans ?_ (table_selected tb'.chain _ stageOne stageTwo i k).symm⟩
  rw [hc count 0 (by omega), hc count 1 (by omega), hc count 2 (by omega)]
  have hk : k.val = 0 ∨ k.val = 1 := by have := k.isLt; change k.val < 2 at this; omega
  rcases hk with hk | hk <;>
    simp [Verity.Flock.Argument.Registered.commitments, Verity.Flock.Argument.Registered.shape,
      Verity.Security.Sampled.PortShape.select, Verity.Security.Sampled.PortShape.read, pairs, hk]

end FlockArgument
