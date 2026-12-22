import Proofs.Flock.Chain.RefineSound
import Proofs.Flock.Claims.Complete.Json.Decode
import Proofs.Flock.Claims.Complete.Json.Stmt
import Proofs.Flock.Claims.Bridge.Custody
import Proofs.Flock.Soundness.Discharge.Exec.VerifyK

/-!
# The record reads back

`RecordReads` (`RefineSound.lean`) at the wire the record uses: whatever messages a session holds, the record
`record s` writes from their bytes decodes only to a session that holds them.

* **`wire`**: the bits of a coin as field elements. An element is sixteen bytes, least significant byte and bit
  first; the record writes its hexadecimal digits from the most significant one, and `Record.decode` reads those.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Flock.Argument FlockSoundness.Refine FlockLevel3
open FlockComplete.JsonRT (unhex_hexOf f128OfHex_toHex be8 toHex_toList hexOf_toList)
open _root_.Flock (hexOf unhex f128OfHex F128)
open Rounds (Message)

local notation "𝔽" => FlockLevel3.GF128

/-! ## The wire -/

/-- The element sixteen bytes write, most significant byte first: what `f128OfHex` reads of their hexadecimal. -/
def f128OfBytes (b : ByteArray) : F128 := (f128OfHex (hexOf b)).toOption.getD default

theorem f128OfHex_hexOf {b : ByteArray} (h : b.size = 16) : f128OfHex (hexOf b) = .ok (f128OfBytes b) := by
  obtain ⟨a, ha⟩ : ∃ a, f128OfHex (hexOf b) = .ok a := by
    unfold f128OfHex
    rw [unhex_hexOf]
    simp only [bind, Except.bind]
    rw [show (b.size != 16) = false by simp [h]]
    exact ⟨_, rfl⟩
  rw [f128OfBytes, ha]
  rfl

theorem f128OfBytes_be8 (a : F128) : f128OfBytes ⟨(be8 a.hi ++ be8 a.lo).toArray⟩ = a := by
  have e : a.toHex = hexOf ⟨(be8 a.hi ++ be8 a.lo).toArray⟩ := by
    apply String.toList_inj.1
    rw [toHex_toList, hexOf_toList]
  rw [f128OfBytes, ← e, f128OfHex_toHex]
  rfl

attribute [irreducible] f128OfBytes

/-- The field element 128 bits carry: sixteen bytes, least significant byte and bit first. -/
def elementOf (c : Fin 128 → Bool) : 𝔽 := GF128.of (f128OfBytes ⟨(bytesOfBits c).data.reverse⟩)

theorem bytesOfBits_cast {n n' : ℕ} (h : n = n') (b : Bits n') :
    bytesOfBits (fun i : Fin n => b (Fin.cast h i)) = bytesOfBits b := by
  subst h
  rfl

theorem elementOf_surjective : Function.Surjective elementOf := by
  intro a
  let le : ByteArray := ⟨(be8 (GF128.val a).hi ++ be8 (GF128.val a).lo).toArray.reverse⟩
  have hsz : 128 = 8 * le.size := by simp [le, be8, ByteArray.size]
  refine ⟨fun i => bitsOfBytes le (Fin.cast hsz i), ?_⟩
  unfold elementOf
  rw [bytesOfBits_cast hsz, bytesOfBits_bitsOfBytes]
  show GF128.of (f128OfBytes ⟨(be8 _ ++ be8 _).toArray.reverse.reverse⟩) = a
  rw [Array.reverse_reverse, f128OfBytes_be8]
  rfl

/-- 128 bits are one field element. -/
noncomputable def element : (Fin 128 → Bool) ≃ 𝔽 :=
  Equiv.ofBijective elementOf ((Fintype.bijective_iff_surjective_and_card _).2 ⟨elementOf_surjective, by
    rw [card_F]
    simp⟩)

theorem element_apply (c : Fin 128 → Bool) : element c = elementOf c := rfl

/-- Bit `128 i + j` of `128 n` bits is bit `j` of element `i`. -/
def blocks (n : ℕ) : (Fin (128 * n) → Bool) ≃ (Fin n → Fin 128 → Bool) :=
  (Equiv.arrowCongr ((finProdFinEquiv (m := n) (n := 128)).trans (finCongr (Nat.mul_comm n 128))).symm
    (Equiv.refl Bool)).trans (Equiv.curry (Fin n) (Fin 128) Bool)

theorem blocks_apply (n : ℕ) (c : Fin (128 * n) → Bool) (i : Fin n) (j : Fin 128) :
    blocks n c i j = c ⟨128 * i.val + j.val, by omega⟩ := by
  show c _ = c _
  congr 1
  apply Fin.ext
  simp [finProdFinEquiv, Nat.add_comm]

theorem point_bound {mPts k t j : ℕ} (hk : k < 2) (ht : t < mPts) (hj : j < 128) :
    128 * (mPts * k + t) + j < 128 * (2 * mPts) := by
  have : mPts * k + t < 2 * mPts := by interval_cases k <;> omega
  omega

/-- The elements of `128 n` bits: element `i` is bits `128 i` to `128 i + 127`. -/
noncomputable def elements (n : ℕ) : (Fin (128 * n) → Bool) ≃ (Fin n → 𝔽) :=
  (blocks n).trans (Equiv.arrowCongr (Equiv.refl (Fin n)) element)

theorem elements_apply (n : ℕ) (c : Fin (128 * n) → Bool) (i : Fin n) :
    elements n c i = elementOf fun j => c ⟨128 * i.val + j.val, by omega⟩ := by
  show elementOf (blocks n c i) = _
  congr 1
  funext j
  exact blocks_apply n c i j

/-- **The record's wire**: element `i` of a round's coins is bits `128 i` to `128 i + 127`, and coordinate `t` of
link point `k` is element `mPts k + t` of the link coin. -/
noncomputable def wire (mPts : ℕ) : Wire mPts where
  coins := elements
  point := (elements (2 * mPts)).trans
    ((Equiv.arrowCongr (finProdFinEquiv (m := 2) (n := mPts)).symm (Equiv.refl 𝔽)).trans
      (Equiv.curry (Fin 2) (Fin mPts) 𝔽))

theorem wire_coins (mPts n : ℕ) (c : Fin (128 * n) → Bool) (i : Fin n) :
    (wire mPts).coins n c i = elementOf fun j => c ⟨128 * i.val + j.val, by omega⟩ :=
  elements_apply n c i

theorem wire_point (mPts : ℕ) (c : Fin (128 * (2 * mPts)) → Bool) (k : Fin 2) (t : Fin mPts) :
    (wire mPts).point c k t =
      elementOf fun j => c ⟨128 * (mPts * k.val + t.val) + j.val, point_bound k.isLt t.isLt j.isLt⟩ := by
  show elements (2 * mPts) c (finProdFinEquiv (k, t)) = _
  rw [elements_apply]
  congr 1
  funext j
  congr 1
  apply Fin.ext
  simp [finProdFinEquiv, Nat.add_comm]

/-! ## The bytes of a message -/

/-- Bit `j` of byte `p` of a bit string's bytes is its bit `8 p + j`. -/
theorem bytesOfBits_bit {n : ℕ} (b : Bits n) {p : ℕ} (hp : p < (bytesOfBits b).size) {j : ℕ} (hj : j < 8) :
    (bytesOfBits b)[p].toBitVec.getLsbD j = if h : p * 8 + j < n then b ⟨_, h⟩ else false := by
  rw [ByteArray.getElem_eq_getElem_data]
  simp only [bytesOfBits, Array.getElem_ofFn, UInt8.toBitVec_ofBitVec]
  rw [BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE]
  simp only [List.getD, List.getElem?_ofFn, hj, ↓reduceDIte, Option.getD]

theorem toBytes_eq {msg : Message} {B : ByteArray} (h : toBytes msg = some B) :
    msg.length % 8 = 0 ∧ B = bytesOfBits (n := msg.length) fun i => msg[i] := by
  unfold toBytes at h
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hwhole
  exact ⟨hwhole, (Option.some.inj h).symm⟩

/-- **Sixteen bytes of a message carry the element its bits there carry.** -/
theorem elementOf_bits {msg : Message} {B : ByteArray} (hB : toBytes msg = some B) {i : ℕ}
    (hi : 16 * i + 16 ≤ B.size) :
    elementOf (fun j : Fin 128 => msg.getD (128 * i + j.val) false) =
      GF128.of (f128OfBytes ⟨(B.extract (16 * i) (16 * i + 16)).data.reverse⟩) := by
  obtain ⟨hwhole, rfl⟩ := toBytes_eq hB
  have hsize := bytesOfBits_size (n := msg.length) fun i => msg[i]
  have key : bytesOfBits (fun j : Fin 128 => msg.getD (128 * i + j.val) false) =
      (bytesOfBits (n := msg.length) fun i => msg[i]).extract (16 * i) (16 * i + 16) := by
    apply ByteArray.ext_getElem (by rw [bytesOfBits_size, ByteArray.size_extract]; omega)
    intro p h1 h2
    have hp : p < 16 := by rw [bytesOfBits_size] at h1; omega
    apply UInt8.toBitVec_inj.mp
    apply BitVec.eq_of_getLsbD_eq
    intro j hj
    have hin : (16 * i + p) * 8 + j < msg.length := by omega
    rw [bytesOfBits_bit _ h1 hj, ByteArray.getElem_extract, bytesOfBits_bit _ _ hj, dite_eq_left (by omega), dite_eq_left hin]
    show msg.getD (128 * i + (p * 8 + j)) false = msg[(16 * i + p) * 8 + j]
    rw [show 128 * i + (p * 8 + j) = (16 * i + p) * 8 + j by omega, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hin]
    rfl
  unfold elementOf
  rw [key]

/-! ## The record as a value -/

section Value

open Lean (Json)
open _root_.Flock (canon)
open _root_.Flock
open FlockComplete (hexJ)
open FlockComplete.JsonRT
open Claims.Json (Same Good)

variable (s : Setting) (m : Array ByteArray)

/-- Element `i` of a byte string as the record writes it: its sixteen bytes, most significant first. -/
def chunk (b : ByteArray) (i : ℕ) : ByteArray := ⟨(b.extract (16 * i) (16 * i + 16)).data.reverse⟩

theorem chunk_size {b : ByteArray} {i : ℕ} (h : i < b.size / 16) : (chunk b i).size = 16 := by
  show (b.extract (16 * i) (16 * i + 16)).data.reverse.size = 16
  rw [Array.size_reverse, ByteArray.size_data, ByteArray.size_extract]
  omega

/-- The elements of a byte string as the record writes them. -/
def elementsJ (b : ByteArray) : Json := .arr ((Array.range (b.size / 16)).map fun i => hexJ (chunk b i))

/-- Round `k` of repetition `r`, of `n` coins. -/
def roundL (r k n : ℕ) : List (String × Json) :=
  [("k", Lean.toJson k), ("n", Lean.toJson n), ("msg", hexJ (m.getD (s.schedule.place r k) .empty)),
    ("msg_len", Lean.toJson (m.getD (s.schedule.place r k) .empty).size),
    ("msg_sha512", hexJ (Sha512.hash (m.getD (s.schedule.place r k) .empty))),
    ("coins", elementsJ (m.getD (s.schedule.place r k + 1) .empty))]

/-- Repetition `r`'s stream. -/
def streamL (r : ℕ) : List (String × Json) :=
  [("stream", .str s!"{s.profile.files.tags.table}/rep{r}"), ("parent", .str ""),
    ("label", .str (s.spec.domain s.profile.files.tags.table r)), ("at", Lean.toJson 0),
    ("root_sha512", hexJ (Sha512.hash (m.getD 2 .empty))),
    ("rounds", .arr (s.schedule.plan.toArray.mapIdx fun k n => Json.mkObj (roundL s m r k n)))]

/-- The link: the root, the two link points and their values. -/
def linkL : List (String × Json) :=
  [("mode", .str "exchange"), ("sigma", hexJ s.spec.sigma),
    ("root_b", .mkObj [(s.profile.files.tags.table, hexJ (m.getD 2 .empty))]),
    ("root_b_sha512", .mkObj [(s.profile.files.tags.table, hexJ (Sha512.hash (m.getD 2 .empty)))]),
    ("root_f", hexJ s.spec.sigma), ("root_f_sha512", hexJ (Sha512.hash s.spec.sigma)),
    ("publics", .mkObj []), ("publics_sha512", .mkObj []),
    ("points", .arr #[elementsJ ((m.getD 3 .empty).extract 0 (16 * s.spec.mPts)),
      elementsJ ((m.getD 3 .empty).extract (16 * s.spec.mPts) (2 * (16 * s.spec.mPts)))]),
    ("y", elementsJ (m.getD 4 .empty))]

/-- The record `record s` writes, `hello` the verifier's Hello with the prover's nonce. -/
def recordL (proofs : Array ByteArray) (hello : String) : List (String × Json) :=
  [("kind", .str "flock-live-session/v1"), ("aborted", .null), ("hello", .str hello),
    ("coin_tree", .mkObj [("root", hexJ ((m.getD 1 .empty).extract 0 64)), ("key", hexJ ((m.getD 1 .empty).extract 64 320)),
      ("nonce", hexJ (m.getD 0 .empty)), ("spec", (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]).toJson)]),
    ("config", .mkObj [("require_link", .bool true)]), ("link_mode", .str "exchange"),
    ("link", .mkObj (linkL s m)),
    ("link_sha512", hexJ (Sha512.hash (s.spec.sigma ++ m.getD 2 .empty ++ m.getD 3 .empty ++ m.getD 4 .empty))),
    ("proof_sha512", .arr (proofs.mapIdx fun r b =>
      .mkObj [("stream", .str s!"{s.profile.files.tags.table}/rep{r}"), ("sha512", hexJ (Sha512.hash b))])),
    ("streams", .arr (#[0, 1].map fun r => Json.mkObj (streamL s m r))), ("unit_draw", s.sample)]

/-- `record s` is the canonical text of `recordL`. -/
theorem record_eq (proofs : Array ByteArray) :
    record s m proofs =
      canon (s.hello.setObjVal! "coins"
        (((s.hello.getObjVal? "coins").toOption.getD .null).setObjVal! "nonce" (hexJ (m.getD 0 .empty)))) >>=
        fun hello => canon (.mkObj (recordL s m proofs hello)) := rfl

theorem roundL_distinct (r k n : ℕ) : Distinct (roundL s m r k n) := by simp [roundL]

theorem streamL_distinct (r : ℕ) : Distinct (streamL s m r) := by simp [streamL]

theorem linkL_distinct : Distinct (linkL s m) := by simp [linkL]

theorem recordL_distinct (proofs : Array ByteArray) (hello : String) : Distinct (recordL s m proofs hello) := by
  simp [recordL]

theorem good_elementsJ (b : ByteArray) : Good (elementsJ b) :=
  .arr fun x hx => by
    obtain ⟨i, -, rfl⟩ := Array.mem_map.1 hx
    exact .str _

theorem plain_elementsJ (b : ByteArray) : Plain (elementsJ b) :=
  .arr fun x hx => by
    obtain ⟨i, -, rfl⟩ := Array.mem_map.1 hx
    exact .str _

theorem good_arr_mapIdx {α : Type} (a : Array α) (f : ℕ → α → Json) (h : ∀ k x, Good (f k x)) :
    Good (.arr (a.mapIdx f)) :=
  .arr fun x hx => by
    obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hx
    rw [Array.getElem_mapIdx]
    exact h _ _

theorem good_one (k : String) {v : Json} (h : Good v) : Good (.mkObj [(k, v)]) :=
  good_mkObj (by simp) (good_cons h good_nil)

theorem good_roundL (r k n : ℕ) : Good (.mkObj (roundL s m r k n)) :=
  good_mkObj (roundL_distinct s m r k n) (good_cons (good_toJson _) (good_cons (good_toJson _) (good_cons (.str _)
    (good_cons (good_toJson _) (good_cons (.str _) (good_cons (good_elementsJ _) good_nil))))))

theorem good_streamL (r : ℕ) : Good (.mkObj (streamL s m r)) :=
  good_mkObj (streamL_distinct s m r) (good_cons (.str _) (good_cons (.str _) (good_cons (.str _)
    (good_cons (good_toJson 0) (good_cons (.str _)
      (good_cons (good_arr_mapIdx _ _ fun k n => good_roundL s m r k n) good_nil))))))

theorem good_linkL : Good (.mkObj (linkL s m)) :=
  good_mkObj (linkL_distinct s m) (good_cons (.str _) (good_cons (.str _) (good_cons (good_one _ (.str _))
    (good_cons (good_one _ (.str _)) (good_cons (.str _) (good_cons (.str _) (good_cons (good_mkObj (by simp) good_nil)
      (good_cons (good_mkObj (by simp) good_nil) (good_cons (.arr (by simp [good_elementsJ]))
        (good_cons (good_elementsJ _) good_nil))))))))))

theorem good_coinSpec (c : _root_.Flock.CoinTree.Spec) : Good c.toJson :=
  good_mkObj (by simp) (good_cons (good_toJson _) (good_cons (good_toJson _) (good_cons (.str _)
    (good_cons (good_arr_strs _) good_nil))))

theorem good_recordL (proofs : Array ByteArray) (hello : String) (hgood : Good s.sample) :
    Good (.mkObj (recordL s m proofs hello)) :=
  good_mkObj (recordL_distinct s m proofs hello) (good_cons (.str _) (good_cons .null (good_cons (.str _)
    (good_cons (good_mkObj (by simp) (good_cons (.str _) (good_cons (.str _) (good_cons (.str _)
      (good_cons (good_coinSpec _) good_nil)))))
    (good_cons (good_one _ (.bool true)) (good_cons (.str _) (good_cons (good_linkL s m) (good_cons (.str _)
      (good_cons (good_arr_mapIdx _ _ fun r b => good_mkObj (by simp) (good_cons (.str _) (good_cons (.str _) good_nil)))
        (good_cons (.arr (by simp [good_streamL])) (good_cons hgood good_nil)))))))))))

/-- The decoder reads the record's elements back as the elements of their bytes. -/
theorem f128s_elementsJ (b : ByteArray) :
    Record.f128s ((Array.range (b.size / 16)).map fun i => hexJ (chunk b i)) =
      .ok ((Array.range (b.size / 16)).map fun i => f128OfBytes (chunk b i)) := by
  unfold Record.f128s
  rw [array_mapM_ok_of _ _ ((Array.range (b.size / 16)).map fun i => f128OfBytes (chunk b i)) (by simp)
    fun i h₁ h₂ => ?_]
  simp only [Array.getElem_map, Array.getElem_range, hexJ, Json.getStr?]
  exact f128OfHex_hexOf (chunk_size (by simpa using h₁))

end Value

end FlockChain
