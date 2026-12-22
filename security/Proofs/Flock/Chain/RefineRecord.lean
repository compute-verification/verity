import Proofs.Flock.Chain.RefineSound
import Proofs.Flock.Claims.Complete.Json.Decode
import Proofs.Flock.Claims.Complete.Json.Stmt
import Proofs.Flock.Claims.Bridge.Custody
import Proofs.Flock.Soundness.Discharge.Exec.VerifyK

/-!
# The record reads back

`recordReads`: `RecordReads` (`RefineSound.lean`) at the record's own wire and digest. Whatever messages a session
holds, the record `record s` writes from their bytes decodes only to a session that holds them. It is a fact of
the writer, the canonical JSON round trip and `Record.decode`, with no hash assumption, for a setting of one table
whose sample is a printable value (`Good`: every object a well-formed tree, every number an integer).

* **`wire`**: the bits of a coin as field elements. An element is sixteen bytes, least significant byte and bit
  first; the record writes its hexadecimal digits from the most significant one, and `Record.decode` reads those.
* **`recordL`**: the record as a value, with `record s` its canonical text (`record_eq`).
* **`read_fields`**, **`read_root`**, **`read_pts`**, **`read_stream`**: what `Record.decode` reads of that text
  (`decode_ok`, through `parse_canon`) is the root at position 2, the link points at 3 and each round's bytes and
  coins at its two positions.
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
    rw [bytesOfBits_bit _ h1 hj, ByteArray.getElem_extract, bytesOfBits_bit _ _ hj, dite_eq_left (by omega),
        dite_eq_left hin]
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
    ("coin_tree", .mkObj [("root", hexJ ((m.getD 1 .empty).extract 0 64)), ("key", hexJ ((m.getD 1 .empty).extract 64
        320)),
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
      (good_cons (good_arr_mapIdx _ _ fun r b => good_mkObj (by simp) (good_cons (.str _) (good_cons (.str _)
          good_nil)))
        (good_cons (.arr (by simp [good_streamL])) (good_cons hgood good_nil)))))))))))

/-- A subset sample, as `Plain.subset` writes it, is a printable value. -/
theorem good_plainSubset (n : ℕ) (ids : Array ℕ) : Good (Verity.Flock.Plain.subset n ids) :=
  good_mkObj (by simp) (good_cons (good_toJson _) (good_cons (.str _) (good_cons (good_toJson _)
    (good_cons (show Good (Json.arr (ids.map Lean.toJson)) from .arr fun x hx => by
      obtain ⟨i, -, rfl⟩ := Array.mem_map.1 hx
      exact good_toJson _) good_nil))))

/-- The elements a byte string holds, sixteen bytes each. -/
def elems (b : ByteArray) : Array F128 := (Array.range (b.size / 16)).map fun i => f128OfBytes (chunk b i)

theorem elems_size (b : ByteArray) : (elems b).size = b.size / 16 := by simp [elems]

theorem elems_getElem {b : ByteArray} {i : ℕ} (h : i < (elems b).size) : (elems b)[i] = f128OfBytes (chunk b i) := by
  simp [elems]

/-- The decoder reads the record's elements back as the elements of their bytes. -/
theorem f128s_elementsJ (b : ByteArray) :
    Record.f128s ((Array.range (b.size / 16)).map fun i => hexJ (chunk b i)) = .ok (elems b) := by
  unfold Record.f128s
  rw [array_mapM_ok_of _ _ (elems b) (by simp [elems]) fun i h₁ h₂ => ?_]
  rw [elems_getElem h₂]
  simp only [Array.getElem_map, Array.getElem_range, hexJ, Json.getStr?]
  exact f128OfHex_hexOf (chunk_size (by simpa using h₁))

end Value

/-! ## The record read back -/

section Read

open Lean (Json)
open _root_.Flock (canon)
open _root_.Flock
open FlockComplete (hexJ)
open FlockComplete.JsonRT
open Claims.Json (Same Good)
open Claims.Bridge.Custody (RootField PointField RoundFields DecStream decode_ok forall₂_getElem)
open FlockSoundness.Discharge.Exec (decodeWithK_points decodeWithK_roundsWF decodeWithK_id_std)
open Rounds (mapM_get)

variable {s : Setting}

theorem turns_len : s.schedule.turns.length = 7 + 4 * s.schedule.plan.length := by
  simp [Schedule.turns, List.length_flatMap]
  omega

/-- A message the session holds, with its bytes as `decision` reads them, at every position but the verifier's
first message. -/
theorem get_bytes {get : ℕ → Option Message} {n : ℕ} {messages : List Message} {m : List ByteArray}
    (arrived : (List.range n).mapM get = some messages) (whole : bytes messages = some m) {i : ℕ}
    (hi : i < n) (h1 : i ≠ 1) : ∃ msg, get i = some msg ∧ toBytes msg = some (m.toArray.getD i .empty) := by
  obtain ⟨y, hy, hm⟩ := mapM_get arrived i (by simpa using hi)
  obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hm
  obtain ⟨b, hb, hmb⟩ := mapM_get whole i (by simpa using hlt)
  rw [List.getElem_range] at hy
  have hb : toBytes messages[i] = some b := by simpa [List.getElem_modify, Ne.symm h1] using hb
  refine ⟨_, hy, ?_⟩
  rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, hmb]
  exact hb

theorem extract_extract' {B : ByteArray} {a e c d : ℕ} (he : e ≤ B.size) (h : a + d ≤ e) :
    (B.extract a e).extract c d = B.extract (a + c) (a + d) := by
  apply ByteArray.ext_getElem (by simp only [ByteArray.size_extract]; omega)
  intro p h1 h2
  simp only [ByteArray.getElem_extract, Nat.add_assoc]

theorem chunk_extract {B : ByteArray} {a e i : ℕ} (he : e ≤ B.size) (h : 16 * a + (16 * i + 16) ≤ e) :
    chunk (B.extract (16 * a) e) i = chunk B (a + i) := by
  unfold chunk
  rw [extract_extract' he h, Nat.mul_add, Nat.add_assoc]

/-! ### The rounds of one repetition -/

section Rounds

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (get : ℕ → Option Message)

/-- The rounds of one repetition read off the messages from position `p` on. -/
def repRounds : List ℕ → ℕ → List Flock.Round
  | [], _ => []
  | n :: L, p => roundOf dg (bytesOf (get p)) n (w.coins n (bitsOf (get (p + 1)))) :: repRounds L (p + 2)

theorem repRounds_length : ∀ (L : List ℕ) (p : ℕ), (repRounds dg w get L p).length = L.length
  | [], _ => rfl
  | _ :: L, p => by simp [repRounds, repRounds_length L (p + 2)]

theorem repRounds_getElem : ∀ (L : List ℕ) (p k : ℕ) (hk : k < L.length) (h : k < (repRounds dg w get L p).length),
    (repRounds dg w get L p)[k] =
      roundOf dg (bytesOf (get (p + 2 * k))) L[k] (w.coins L[k] (bitsOf (get (p + 2 * k + 1))))
  | _ :: _, _, 0, _, _ => rfl
  | _ :: L, p, k + 1, hk, h => by
      have ih := repRounds_getElem L (p + 2) k (by simpa using hk) (by simpa [repRounds] using h)
      simp only [repRounds, List.getElem_cons_succ, ih]
      rw [show p + 2 + 2 * k = p + 2 * (k + 1) by omega]

theorem readRounds_rep (r : Fin 2) : ∀ (L : List ℕ) (M : List (Fin 2 × ℕ)) (p : ℕ)
    (acc : List Flock.Round × List Flock.Round),
    readRounds dg w get (L.map (r, ·) ++ M) p acc =
      readRounds dg w get M (p + 2 * L.length)
        (if r = 0 then (acc.1 ++ repRounds dg w get L p, acc.2) else (acc.1, acc.2 ++ repRounds dg w get L p))
  | [], M, p, acc => by simp [repRounds]
  | n :: L, M, p, acc => by
      show readRounds dg w get (L.map (r, ·) ++ M) (p + 2) _ = _
      rw [readRounds_rep r L M (p + 2), show p + 2 + 2 * L.length = p + 2 * (n :: L).length by simp; omega]
      congr 1
      by_cases h : r = 0 <;> simp [addRound, repRounds, h]

theorem readRounds_session (s : Setting) (w : Wire s.spec.mPts) :
    readRounds dg w get (rounds s) 5 ([], []) =
      (repRounds dg w get s.schedule.plan 5, repRounds dg w get s.schedule.plan (5 + 2 * s.schedule.plan.length)) := by
  unfold rounds
  rw [readRounds_rep dg w get 0, ← List.append_nil (s.schedule.plan.map ((1 : Fin 2), ·)), readRounds_rep dg w get 1]
  simp [readRounds]

end Rounds

/-! ### What the decoder reads -/

/-- The record's link and streams as the decoder reads them. -/
theorem read_fields {m : Array ByteArray} {proofs : Array ByteArray} {text : String} {sess : RunRecord}
    (hgood : Good s.sample) (written : record s m proofs = .ok text)
    (decoded : Record.decode s.spec text = .ok sess) :
    ∃ (l : Json) (recs ps : Array Json), Same (.mkObj (linkL s m)) l ∧
      List.Forall₂ (RootField l) s.spec.tables.toList sess.rootB.toList ∧
      Record.arr l "points" = .ok ps ∧ List.Forall₂ PointField ps.toList sess.points.toList ∧
      recs.size = 2 ∧ (∀ (r : ℕ) (_ : r < 2) (h' : r < recs.size), Same (.mkObj (streamL s m r)) recs[r]) ∧
      List.Forall₂ (DecStream s.spec) recs.toList sess.streams.toList := by
  rw [record_eq] at written
  obtain ⟨hello, -, written⟩ := ebind_ok written
  obtain ⟨j', hparse, hsame⟩ := parse_canon _ _ (good_recordL s m proofs hello hgood) written
  obtain ⟨j, l, recs, hp, hl, hrecs, hroot, ⟨ps, hps, hpts⟩, hstr⟩ := decode_ok decoded
  rw [hparse] at hp
  cases hp
  have gR : ∀ {k v}, (k, v) ∈ recordL s m proofs hello →
      (Json.mkObj (recordL s m proofs hello)).getObjVal? k = .ok v :=
    fun hm => getObjVal?_mkObj (recordL_distinct s m proofs hello) hm
  obtain ⟨l', hl', hls⟩ := fld_same hsame (gR (k := "link") (v := .mkObj (linkL s m)) (by simp [recordL]))
  rw [hl] at hl'
  cases hl'
  obtain ⟨recs', hrecs', hsz, hse⟩ := arr_same hsame
    (gR (k := "streams") (v := .arr (#[0, 1].map fun r => Json.mkObj (streamL s m r))) (by simp [recordL]))
  rw [hrecs] at hrecs'
  cases hrecs'
  refine ⟨l, recs, ps, hls, hroot, hps, hpts, by simpa using hsz.symm, fun r h h' => ?_, hstr⟩
  have := hse r (by simpa using h) h'
  interval_cases r <;> simpa using this

theorem read_root {m : Array ByteArray} {l : Json} {sess : RunRecord}
    (htab : s.spec.tables = #[s.profile.files.tags.table]) (hls : Same (.mkObj (linkL s m)) l)
    (hroot : List.Forall₂ (RootField l) s.spec.tables.toList sess.rootB.toList) :
    sess.rootB[0]! = m.getD 2 .empty := by
  rw [htab] at hroot
  obtain ⟨rb, rest, ⟨v, sx, hv, hsx, hun⟩, -, hrb⟩ := List.forall₂_cons_left_iff.1 hroot
  obtain ⟨v', hv', hvs⟩ := fld_same hls (getObjVal?_mkObj (linkL_distinct s m) (k := "root_b")
    (v := .mkObj [(s.profile.files.tags.table, hexJ (m.getD 2 .empty))]) (by simp [linkL]))
  rw [hv] at hv'
  cases hv'
  have hstr := str_same hvs (getObjVal?_mkObj (l := [(s.profile.files.tags.table, hexJ (m.getD 2 .empty))])
    (by simp) (List.mem_singleton.2 rfl))
  rw [hsx] at hstr
  obtain rfl := Except.ok.inj hstr
  rw [unhex_hexOf] at hun
  obtain rfl := Except.ok.inj hun
  have e : sess.rootB = (m.getD 2 .empty :: rest).toArray := Array.ext' hrb
  rw [e]
  rfl

theorem pointField_elementsJ {b : ByteArray} {pt : Array F128} (h : PointField (elementsJ b) pt) : pt = elems b := by
  obtain ⟨a, ha, hf⟩ := h
  obtain rfl : (Array.range (b.size / 16)).map (fun i => hexJ (chunk b i)) = a := Except.ok.inj ha
  rw [f128s_elementsJ] at hf
  exact (Except.ok.inj hf).symm

theorem read_points {m : Array ByteArray} {l : Json} {ps : Array Json} {sess : RunRecord}
    (hls : Same (.mkObj (linkL s m)) l) (hps : Record.arr l "points" = .ok ps)
    (hpts : List.Forall₂ PointField ps.toList sess.points.toList) :
    sess.points = #[elems ((m.getD 3 .empty).extract 0 (16 * s.spec.mPts)),
      elems ((m.getD 3 .empty).extract (16 * s.spec.mPts) (2 * (16 * s.spec.mPts)))] := by
  have hp := arr_plain hls (getObjVal?_mkObj (linkL_distinct s m) (k := "points")
    (v := .arr #[elementsJ ((m.getD 3 .empty).extract 0 (16 * s.spec.mPts)),
      elementsJ ((m.getD 3 .empty).extract (16 * s.spec.mPts) (2 * (16 * s.spec.mPts)))]) (by simp [linkL]))
    (.arr (by simp [plain_elementsJ]))
  rw [hps] at hp
  obtain rfl := Except.ok.inj hp
  obtain ⟨p0, r0, h0, hr0, e0⟩ := List.forall₂_cons_left_iff.1 hpts
  obtain ⟨p1, r1, h1, hr1, rfl⟩ := List.forall₂_cons_left_iff.1 hr0
  obtain rfl := List.forall₂_nil_left_iff.1 hr1
  obtain rfl := pointField_elementsJ h0
  obtain rfl := pointField_elementsJ h1
  exact Array.ext' e0

/-- The decoded link points are the link coin's, read through the wire. -/
theorem read_pts {get : ℕ → Option Message} {msg : Message} {B : ByteArray} {sess : RunRecord}
    (hg : get 3 = some msg) (hB : toBytes msg = some B) (hsz : ∀ p ∈ sess.points.toList, p.size = s.spec.mPts)
    (hpoints : sess.points = #[elems (B.extract 0 (16 * s.spec.mPts)),
      elems (B.extract (16 * s.spec.mPts) (2 * (16 * s.spec.mPts)))]) :
    ptsOf s.spec.mPts sess.points = (wire s.spec.mPts).point (bitsOf (get 3)) := by
  have h0 := hsz (elems (B.extract 0 (16 * s.spec.mPts))) (by rw [hpoints]; simp)
  have h1 := hsz (elems (B.extract (16 * s.spec.mPts) (2 * (16 * s.spec.mPts)))) (by rw [hpoints]; simp)
  rw [elems_size, ByteArray.size_extract] at h0 h1
  funext k t
  have ht := t.isLt
  rw [wire_point]
  have hbits : (fun j : Fin 128 => bitsOf (get 3) ⟨128 * (s.spec.mPts * k.val + t.val) + j.val,
      point_bound k.isLt t.isLt j.isLt⟩) =
      fun j : Fin 128 => msg.getD (128 * (s.spec.mPts * k.val + t.val) + j.val) false := by
    funext j
    simp [bitsOf, hg]
  rw [hbits, elementOf_bits hB (by
    obtain ⟨k, hk⟩ := k
    interval_cases k <;> simp <;> omega)]
  show fOf (sess.points[k.val]!)[t.val]! = _
  rw [hpoints]
  obtain ⟨k, hk⟩ := k
  interval_cases k
  · show fOf (elems (B.extract 0 (16 * s.spec.mPts)))[t.val]! = _
    have e := chunk_extract (B := B) (a := 0) (e := 16 * s.spec.mPts) (i := t.val) (by omega) (by omega)
    rw [Nat.mul_zero] at e
    rw [getElem!_pos _ _ (by rw [elems_size, ByteArray.size_extract]; omega), elems_getElem, e]
    simp [chunk]
  · show fOf (elems (B.extract (16 * s.spec.mPts) (2 * (16 * s.spec.mPts))))[t.val]! = _
    rw [getElem!_pos _ _ (by rw [elems_size, ByteArray.size_extract]; omega), elems_getElem,
      chunk_extract (by omega) (by omega)]
    simp [chunk]

/-- A decoded round is the round the session holds at its positions. -/
theorem read_round {get : ℕ → Option Message} {messages : List Message} {m : List ByteArray}
    (arrived : (List.range s.schedule.turns.length).mapM get = some messages) (whole : bytes messages = some m)
    {q k n : ℕ} (hpos : s.schedule.place q k + 1 < s.schedule.turns.length) {r : Json} {rd : Flock.Round}
    (hr : Same (.mkObj (roundL s m.toArray q k n)) r) (hf : RoundFields r rd.n rd.coins rd.bytes)
    (hsha : ∀ b, rd.bytes = some b → rd.sha = s.spec.dg b) (hwf : rd.coins.size = rd.n) :
    rd = roundOf s.spec.dg (bytesOf (get (s.schedule.place q k))) n
      ((wire s.spec.mPts).coins n (bitsOf (get (s.schedule.place q k + 1)))) := by
  obtain ⟨hn, ⟨cs, hcs, hcoins⟩, -, hmsg⟩ := hf
  have gK : ∀ {key v}, (key, v) ∈ roundL s m.toArray q k n →
      (Json.mkObj (roundL s m.toArray q k n)).getObjVal? key = .ok v :=
    fun hm => getObjVal?_mkObj (roundL_distinct s m.toArray q k n) hm
  have hn' := nat_same hr (gK (key := "n") (v := Lean.toJson n) (by simp [roundL]))
  rw [hn] at hn'
  have hnn : rd.n = n := Except.ok.inj hn'
  have hck : (Json.mkObj (roundL s m.toArray q k n)).getObjVal? "coins" =
      .ok (.arr ((Array.range ((m.toArray.getD (s.schedule.place q k + 1) .empty).size / 16)).map fun i =>
        hexJ (chunk (m.toArray.getD (s.schedule.place q k + 1) .empty) i))) :=
    gK (key := "coins") (v := elementsJ (m.toArray.getD (s.schedule.place q k + 1) .empty)) (by simp [roundL])
  have hc := arr_plain hr hck (plain_elementsJ _)
  rw [hcs] at hc
  obtain rfl := Except.ok.inj hc
  rw [f128s_elementsJ] at hcoins
  have hco : rd.coins = elems (m.toArray.getD (s.schedule.place q k + 1) .empty) := (Except.ok.inj hcoins).symm
  have hmk : (Json.mkObj (roundL s m.toArray q k n)).getObjVal? "msg" =
      .ok (.str (hexOf (m.toArray.getD (s.schedule.place q k) .empty))) :=
    gK (key := "msg") (v := hexJ (m.toArray.getD (s.schedule.place q k) .empty)) (by simp [roundL])
  obtain ⟨sx, b, hsx, hun, hb⟩ := hmsg (isNull_str hr hmk)
  have hs' := str_same hr hmk
  rw [hsx] at hs'
  obtain rfl := Except.ok.inj hs'
  rw [unhex_hexOf] at hun
  obtain rfl := Except.ok.inj hun
  have hshaeq := hsha _ hb
  have hBm := bytesOf_get arrived whole (i := s.schedule.place q k) (by omega)
    (by simp only [Schedule.place]; omega)
  obtain ⟨msg, hg, hB⟩ := get_bytes arrived whole (i := s.schedule.place q k + 1) hpos (by simp [Schedule.place])
  rw [hco, elems_size] at hwf
  obtain ⟨rn, rsha, rcoins, rbytes⟩ := rd
  simp only at hnn hco hb hshaeq hwf
  subst hnn hb hshaeq hco
  simp only [roundOf, Flock.Round.mk.injEq, true_and]
  refine ⟨by rw [hBm], ?_, by rw [hBm]⟩
  apply Array.ext (by rw [elems_size, Array.size_ofFn]; exact hwf)
  intro i h1 h2
  have hi : i < rn := by simpa using h2
  rw [elems_getElem h1, Array.getElem_ofFn, wire_coins]
  have hbits : (fun j : Fin 128 => bitsOf (get (s.schedule.place q k + 1))
      (⟨128 * i + j.val, by omega⟩ : Fin (128 * rn))) =
      fun j : Fin 128 => msg.getD (128 * i + j.val) false := by
    funext j
    simp [bitsOf, hg]
  rw [hbits, elementOf_bits hB (by omega)]
  rfl

theorem rep_name_inj {t : String} {a b : ℕ} (ha : a < 2) (hb : b < 2)
    (h : toString t ++ toString "/rep" ++ toString a = toString t ++ toString "/rep" ++ toString b) : a = b := by
  have := congrArg String.toList h
  interval_cases a <;> interval_cases b <;> first | rfl | (simp at this; exact absurd this (by decide))

/-- A decoded stream is the repetition's rounds as the session holds them. -/
theorem read_stream {get : ℕ → Option Message} {messages : List Message} {m : List ByteArray}
    (arrived : (List.range s.schedule.turns.length).mapM get = some messages) (whole : bytes messages = some m)
    {q : ℕ} (hq : q < 2) {x : Json} {y : StreamRec} (hx : Same (.mkObj (streamL s m.toArray q)) x)
    (hd : DecStream s.spec x y) (hwf : RoundsWF y.rounds) :
    y.name = toString s.profile.files.tags.table ++ toString "/rep" ++ toString q ∧
      y.rounds.toList = repRounds s.spec.dg (wire s.spec.mPts) get s.schedule.plan
        (5 + 2 * (q * s.schedule.plan.length)) := by
  obtain ⟨hname, rs, hrs, hrd⟩ := hd
  have gS : ∀ {key v}, (key, v) ∈ streamL s m.toArray q →
      (Json.mkObj (streamL s m.toArray q)).getObjVal? key = .ok v :=
    fun hm => getObjVal?_mkObj (streamL_distinct s m.toArray q) hm
  have hn := str_same hx (gS (key := "stream")
    (v := .str (toString s.profile.files.tags.table ++ toString "/rep" ++ toString q)) (by simp [streamL]))
  rw [hname] at hn
  refine ⟨Except.ok.inj hn, ?_⟩
  obtain ⟨rs', hrs', hsz, hse⟩ := arr_same hx (gS (key := "rounds")
    (v := .arr (s.schedule.plan.toArray.mapIdx fun k n => Json.mkObj (roundL s m.toArray q k n)))
    (by simp [streamL]))
  rw [hrs] at hrs'
  obtain rfl := Except.ok.inj hrs'
  have hlen := hrd.length_eq
  simp only [Array.size_mapIdx, List.size_toArray, Array.length_toList] at hsz hlen
  apply List.ext_getElem (by rw [repRounds_length, Array.length_toList]; omega)
  intro k h1 h2
  have hk : k < s.schedule.plan.length := by rwa [repRounds_length] at h2
  have hkr : k < rs.size := by omega
  obtain ⟨hf, hsha⟩ := (List.forall₂_iff_get.1 hrd).2 k (by simpa using hkr) h1
  have hsk := hse k (by simpa using hk) hkr
  rw [Array.getElem_mapIdx] at hsk
  have hlenT := turns_len (s := s)
  have hpl : q * s.schedule.plan.length + k < 2 * s.schedule.plan.length := by
    interval_cases q <;> omega
  have hrk := read_round (get := get) arrived whole (q := q) (k := k) (rd := y.rounds.toList[k])
    (by simp only [Schedule.place]; omega) hsk hf hsha (by
      have := hwf k (by simpa using h1)
      rwa [getElem!_pos y.rounds k (by simpa using h1)] at this)
  rw [repRounds_getElem _ _ _ _ _ _ hk, show 5 + 2 * (q * s.schedule.plan.length) + 2 * k = s.schedule.place q k by
    simp only [Schedule.place]; omega]
  exact hrk

/-- **The record reads back** at the record's wire and digest: `RecordReads`, for a setting of one table whose
sample is a printable value. -/
theorem recordReads (hgood : Good s.sample) (htab : s.spec.tables = #[s.profile.files.tags.table]) :
    RecordReads s.spec.dg s (wire s.spec.mPts) := by
  intro get messages m proofs text sess arrived whole written decoded
  obtain ⟨l, recs, ps, hls, hroot, hps, hpts, hrsz, hrs, hstr⟩ := read_fields hgood written decoded
  have hlenT := turns_len (s := s)
  have hdK : Record.decodeWithK id With.std s.spec text = .ok sess := by rw [decodeWithK_id_std]; exact decoded
  have hshape := decodeWithK_points id With.std hdK
  have hwf := decodeWithK_roundsWF id With.std hdK
  have hpoints := read_points hls hps hpts
  obtain ⟨msg, hg, hB⟩ := get_bytes arrived whole (i := 3) (by omega) (by decide)
  have hslen := hstr.length_eq
  simp only [Array.length_toList] at hslen
  have hst : ∀ q (hq : q < 2), sess.streams[q]!.name =
      toString s.profile.files.tags.table ++ toString "/rep" ++ toString q ∧
      sess.streams[q]!.rounds.toList = repRounds s.spec.dg (wire s.spec.mPts) get s.schedule.plan
        (5 + 2 * (q * s.schedule.plan.length)) := fun q hq =>
    read_stream arrived whole hq (hrs q hq (by omega)) (forall₂_getElem hstr (by omega))
      (hwf _ (by
        rw [getElem!_pos sess.streams q (by omega)]
        simp))
  refine ⟨?_, by rw [hpoints]; rfl, hshape.2, read_pts hg hB hshape.2 hpoints, fun r st hfind => ?_⟩
  · rw [read_root htab hls hroot, bytesOf_get arrived whole (by omega) (by decide)]
    rfl
  · obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 (Array.mem_of_find?_eq_some hfind)
    have hp := Array.find?_some hfind
    simp only [beq_iff_eq, htab] at hp
    have hname := (hst i (by omega)).1
    rw [getElem!_pos sess.streams i hi] at hname
    have hir : i = r.val := rep_name_inj (by omega) r.isLt (hname.symm.trans (by simpa using hp))
    have hrounds := (hst i (by omega)).2
    rw [getElem!_pos sess.streams i hi] at hrounds
    rw [hrounds]
    show _ = pick ((readRounds s.spec.dg (wire s.spec.mPts) get (rounds s) 5 ([], [])).1,
      (readRounds s.spec.dg (wire s.spec.mPts) get (rounds s) 5 ([], [])).2) r
    rw [readRounds_session]
    obtain ⟨r, hr⟩ := r
    subst hir
    interval_cases i <;> simp [pick]

end Read

end FlockChain
