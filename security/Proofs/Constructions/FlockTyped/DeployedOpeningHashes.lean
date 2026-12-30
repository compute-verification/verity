import Proofs.Constructions.FlockTyped.DeployedOpeningQueries
import Proofs.Constructions.FlockTyped.DeployedRingSwitch

/-! The typed opening's words and hashes at the deployed scheme. A word of F128 is its 128 bits under the deployed
packing (`word`), which `pack` undoes (`pack_word`), so the queries' sum needs no hypothesis on them
(`enforced_packed`). A digest is its 64 bytes: the node of `hm96-sha512/v1` is the scheme's, and the leaf is the
scheme's on the bytes a salt's bits spell (`saltOf`), which undo `saltBits` (`saltOf_bits`); they are the scheme's
`Hashes` (`hm96_hashes`), and a level's paths verify exactly when the deployed Merkle check passes, on no hypothesis
(`merkleCheck_hm96`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 MerkleScheme)
open FlockSoundness.Refine (consE)

/-! ## The word map -/

/-- A word of F128 as its bits under the deployed packing. -/
def word (x : F128) : Word := packing.bit x

theorem pack_word (x : F128) : packing.pack (word x) = x := packing_facts.pack_bit x

/-- **The queries' sum is the deployed one**, at the deployed packing. -/
theorem enforced_packed (fold : List (Wide F128)) (alpha : List F128) (rows : Array (Array F128)) (q : ℕ)
    (hq : rows.size = q) (hrows : ∀ j < q, rows[j]!.size = 2 ^ fold.length) (halpha : q ≤ 2 ^ alpha.length) :
    wide (enforced packing.pack fold alpha (rows.toList.map (·.toList.map word))) =
      consE rows q alpha.toArray (fold.toArray.map wide) :=
  enforced_deployed packing.pack word pack_word fold alpha rows q hq hrows halpha

/-! ## Bytes from bits -/

/-- The number whose bits below 8 are b's. -/
def byteVal (b : ℕ → Bool) : ℕ := (List.range 8).foldl (fun acc k => acc + if b k then 2 ^ k else 0) 0

theorem byteVal_congr {b c : ℕ → Bool} (h : ∀ k < 8, b k = c k) : byteVal b = byteVal c := by
  unfold byteVal
  exact List.foldl_ext _ _ _ fun acc k hk => by rw [h k (List.mem_range.mp hk)]

theorem byteVal_testBit : ∀ n < 256, byteVal n.testBit = n := by decide +kernel

theorem byteVal_byte (u : UInt8) : (byteVal fun k => u.toNat.testBit k).toUInt8 = u := by
  rw [byteVal_testBit _ u.toNat_lt]
  exact UInt8.ofNat_toNat

/-- The bytes a salt's bits spell, byte i's bit k at 8i + k. -/
def saltOf (s : List Bool) : ByteArray :=
  let bits := s.toArray
  ⟨Array.ofFn (n := bits.size / 8) fun i => (byteVal fun k => bits.getD (8 * i.val + k) false).toUInt8⟩

theorem saltOf_bits (b : ByteArray) : saltOf (saltBits b) = b := by
  obtain ⟨b⟩ := b
  have hl := saltBits_length ⟨b⟩
  refine congrArg ByteArray.mk (Array.ext (by rw [Array.size_ofFn, List.size_toArray, hl]; change 8 * b.size / 8 = b.size; omega)
    fun i _ hi => ?_)
  rw [Array.getElem_ofFn, ← byteVal_byte b[i]]
  refine congrArg Nat.toUInt8 (byteVal_congr fun k hk => ?_)
  have hb : 8 * i + k < (saltBits ⟨b⟩).length := by rw [hl]; change _ < 8 * b.size; omega
  rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray]
  unfold saltBits
  rw [List.getElem?_map, List.getElem?_range (by rw [hl] at hb; exact hb),
    Option.map_some, Option.getD_some, show (8 * i + k) / 8 = i by omega, show (8 * i + k) % 8 = k by omega,
    getElem!_pos (ByteArray.mk b) i hi]
  rfl

/-! ## The deployed scheme's hashes -/

/-- `hm96-sha512/v1`'s node. -/
abbrev hmNode : ByteArray → ByteArray → ByteArray := MerkleScheme.hm96Sha512.node

/-- `hm96-sha512/v1`'s leaf on the row's packed words and the salt's bytes. -/
def hmLeaf (row : List Word) (salt : List Bool) : ByteArray :=
  MerkleScheme.hm96Sha512.leaf (row.map packing.pack).toArray (saltOf salt)

theorem sha512_size (m : ByteArray) : (_root_.Flock.Sha512.hash m).size = 64 := by
  unfold _root_.Flock.Sha512.hash
  exact Array.size_ofFn

/-- **The typed hashes are the deployed scheme's**, on no hypothesis. -/
theorem hm96_hashes : Hashes MerkleScheme.hm96Sha512 word hmLeaf where
  leaf_eq row salt := by
    rw [hmLeaf, saltOf_bits, List.map_map]
    congr 2
    simp [Function.comp_def, pack_word]
  node_size _ _ := sha512_size _
  leaf_size _ _ := sha512_size _
  width := rfl

/-- **A level's paths verify exactly when the deployed Merkle check passes** at `hm96-sha512/v1`, its salts of 192
bytes, less the two refusals the typed check does not make: the digests' width and siblings beyond the paths. -/
theorem merkleCheck_hm96 (lv : Level) (cap : Array ByteArray) (pos : Array ℕ) (rows : Array (Array F128))
    (sibs salts : Array ByteArray) :
    _root_.Flock.merkleCheck MerkleScheme.hm96Sha512 cap lv.cap lv.d pos rows sibs salts (2 ^ lv.lanes) = .ok () ↔
      ((∀ e ∈ cap, e.size = 64) ∧ (∀ s ∈ sibs, s.size = 64) ∧ sibs.size = pos.size * (lv.d - lv.cap)) ∧
        paths hmNode hmLeaf 1536 lv cap.toList pos.toList
          (queried word rows sibs salts (lv.d - lv.cap) pos.size) = true :=
  merkleCheck_iff hm96_hashes (by decide) lv cap pos rows sibs salts

end Constructions.FlockTyped.Deployed
