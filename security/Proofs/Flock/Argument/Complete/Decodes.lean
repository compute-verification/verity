import Proofs.Flock.Argument.Complete.Rounds
import Proofs.Flock.Argument.Complete.Text
import Proofs.Flock.Claims.Complete.Zk.Json.Decode

/-!
# The honest record decodes

`record_decodes`: `Record.decode` reads Core's record of the honest run as the session its messages' bytes hold
(`honestSess`). The record Core's verifier writes is, field by field and up to the order of
keys, a deployed session's record (`JsonRT.recordList`) beside a coin tree (`record_same`), and on printable ASCII both
are one text, so the deployed reader's proof (`JsonRT.decodeZk_ofFields`) reads it. What is new is the `Hello` with the
run's nonce (`checkHello_at`) and the coin tree's root and key as the first message carries them (`checkRecord_at`), at
which the masked record holds zeros.

* `elementsJ_eq`: the record writes a message's elements as the honest prover reads them.
* `pushed_eq`: the bytes the link digest covers are the messages' own.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open FlockComplete (Tape coinOf hexJ f128J printJ)
open FlockComplete.JsonRT
open _root_.Flock (canon hexOf F128 V Hashes)
open Claims.Json (Same)
open Lean (Json)
open Rounds (Message)
open private chunk roundL linkL from Proofs.Flock.Argument.Run.Record

/-! ## Alike objects -/

/-- Two objects of distinct keys with alike values at the same keys are alike, whatever the order they list them in. -/
theorem same_mkObj {l₁ l₂ : List (String × Json)} (h₁ : Distinct l₁) (h₂ : Distinct l₂)
    (h : ∀ p ∈ l₁, ∃ v, (p.1, v) ∈ l₂ ∧ Same p.2 v) (h' : ∀ p ∈ l₂, ∃ v, (p.1, v) ∈ l₁) :
    Same (.mkObj l₁) (.mkObj l₂) := by
  refine .obj Std.TreeMap.Raw.WF.ofList Std.TreeMap.Raw.WF.ofList (fun k => ?_) fun k a b ha hb => ?_
  · rw [isSome_get?_mkObj h₁, isSome_get?_mkObj h₂, Bool.eq_iff_iff, List.contains_iff_mem, List.contains_iff_mem]
    constructor
    · intro hk
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hk
      obtain ⟨v, hv, -⟩ := h p hp
      exact List.mem_map.2 ⟨_, hv, rfl⟩
    · intro hk
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hk
      obtain ⟨v, hv⟩ := h' p hp
      exact List.mem_map.2 ⟨_, hv, rfl⟩
  · obtain ⟨v, hv, hs⟩ := h _ (mem_of_get?_mkObj h₁ ha)
    have e := get?_mkObj h₂ hv
    dsimp only at e
    rw [e] at hb
    obtain rfl := Option.some.inj hb
    exact hs

/-! ## Elements and bytes -/

/-- An element's record text is its sixteen bytes', most significant first. -/
theorem hexJ_chunk {B : ByteArray} {i : ℕ} (hi : 16 * i + 16 ≤ B.size) :
    hexJ (chunk B i) = f128J (coinOf (Claims.toMsg B) i) := by
  unfold hexJ f128J chunk
  rw [reverse_be8 B i hi]
  refine congrArg Json.str ?_
  apply String.toList_inj.1
  rw [toHex_toList, hexOf_toList]

/-- **The record writes a message's elements as the honest prover reads them.** -/
theorem elementsJ_eq {B : ByteArray} {n : ℕ} (hB : B.size = 16 * n) :
    elementsJ B = .arr (((Array.range n).map (coinOf (Claims.toMsg B))).map f128J) := by
  unfold elementsJ
  rw [hB, Nat.mul_div_cancel_left _ (by omega)]
  congr 1
  apply Array.ext (by simp)
  intro i h1 h2
  have hi : i < n := by simpa using h1
  simp only [Array.getElem_map, Array.getElem_range]
  exact hexJ_chunk (by omega)

theorem elementsJ_slice {B : ByteArray} {a n : ℕ} (hB : 16 * (a + n) ≤ B.size) :
    elementsJ (B.extract (16 * a) (16 * (a + n))) =
      .arr (((Array.range n).map fun j => coinOf (Claims.toMsg B) (a + j)).map f128J) := by
  unfold elementsJ
  rw [show (B.extract (16 * a) (16 * (a + n))).size / 16 = n by rw [ByteArray.size_extract]; omega]
  congr 1
  apply Array.ext (by simp)
  intro i h1 h2
  have hi : i < n := by simpa using h1
  simp only [Array.getElem_map, Array.getElem_range]
  rw [chunk_extract (by omega) (by omega)]
  exact hexJ_chunk (by omega)

theorem le64_u64OfLE {B : ByteArray} {o : ℕ} (h : o + 8 ≤ B.size) :
    _root_.Flock.le64 (_root_.Flock.u64OfLE B o) = B.extract o (o + 8) := by
  have hs := FlockSoundness.Discharge.ZkView.le64_size (_root_.Flock.u64OfLE B o)
  apply ByteArray.ext_getElem (by rw [hs, ByteArray.size_extract]; omega)
  intro i h1 h2
  have hi : i < 8 := by omega
  have e := FlockSoundness.Discharge.ZkView.le64_get! (_root_.Flock.u64OfLE B o) i hi
  rw [Claims.ZKServer.u64OfLE_byte B o i hi] at e
  rw [ByteArray.getElem_extract]
  simp only [ByteArray.get!] at e
  rw [getElem!_pos _ i (by simpa using h1), getElem!_pos _ (o + i) (by simpa using (by omega : o + i < B.size))] at e
  exact e

theorem toBytes_coinOf {B : ByteArray} {i : ℕ} (hi : 16 * i + 16 ≤ B.size) :
    (coinOf (Claims.toMsg B) i).toBytes = B.extract (16 * i) (16 * i + 16) := by
  rw [FlockSoundness.Discharge.ZkView.toBytes_split]
  show _root_.Flock.le64 (_root_.Flock.u64OfLE B (16 * i)) ++ _root_.Flock.le64 (_root_.Flock.u64OfLE B (16 * i + 8)) = _
  rw [le64_u64OfLE (by omega), le64_u64OfLE (by omega), ByteArray.extract_append_extract]
  congr 1 <;> omega

/-- **Elements pushed are the bytes they were read from.** -/
theorem pushed_eq (B : ByteArray) (a : ℕ) (acc : ByteArray) : ∀ n, 16 * (a + n) ≤ B.size →
    ((Array.range n).map fun j => coinOf (Claims.toMsg B) (a + j)).foldl _root_.Flock.F128.pushBytes acc =
      acc ++ B.extract (16 * a) (16 * (a + n))
  | 0, _ => by
    rw [show Array.range 0 = #[] from rfl]
    simp
  | n + 1, h => by
    rw [Array.range_succ, Array.map_append, Array.foldl_append, pushed_eq B a acc n (by omega)]
    simp only [List.map_toArray, List.map_cons, List.map_nil, List.foldl_toArray, List.foldl_cons, List.foldl_nil]
    show _ ++ (coinOf (Claims.toMsg B) (a + n)).toBytes = _
    rw [toBytes_coinOf (by omega), ByteArray.append_assoc, ByteArray.extract_append_extract]
    congr 2 <;> omega

/-! ## The `Hello` with the run's nonce -/

theorem hd_hex : ∀ n < 16, ((hd n).isDigit || (decide ('a' ≤ hd n) && decide (hd n ≤ 'f'))) = true := by decide

/-- The hexadecimal of `n` bytes is `2 n` lowercase digits. -/
theorem isHex_hexOf {b : ByteArray} {n : ℕ} (h : 2 * b.size = n) : _root_.Flock.CoinTree.isHex n (hexOf b) = true := by
  unfold _root_.Flock.CoinTree.isHex
  rw [Bool.and_eq_true, String.all_bool_eq, List.all_eq_true]
  constructor
  · rw [beq_iff_eq, ← String.length_toList, hexOf_toList, List.length_flatMap]
    simp only [List.length_cons, List.length_nil, List.map_const', List.sum_replicate, smul_eq_mul, Array.length_toList]
    have h' : 2 * b.data.size = n := h
    omega
  · intro c hc
    rw [hexOf_toList] at hc
    obtain ⟨x, -, hx⟩ := List.mem_flatMap.1 hc
    have h256 := x.toNat_lt
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl
    · exact hd_hex _ (by omega)
    · exact hd_hex _ (by omega)

/-- The verifier's `Hello` with the nonce `x` in `coins`. -/
def helloAt (own : Json) (x : String) : Json :=
  own.setObjVal! "coins" (((own.getObjVal? "coins").toOption.getD Json.null).setObjVal! "nonce" (Json.str x))

section Hello

variable {m kvs : Std.TreeMap.Raw String Json compare} (hm : m.WF) (hkv : kvs.WF)
  (hco : m.get? "coins" = some (.obj kvs))
include hm hkv hco

omit hm hkv in
theorem helloAt_eq (x : String) :
    helloAt (.obj m) x = .obj (m.insert "coins" (.obj (kvs.insert "nonce" (.str x)))) := by
  simp only [helloAt, Json.getObjVal?, hco]
  rfl

/-- `Hello` is printable with one nonce where it is with another. -/
theorem good_helloAt {x : String} (y : String) (h : Claims.Json.Good (helloAt (.obj m) x)) :
    Claims.Json.Good (helloAt (.obj m) y) := by
  rw [helloAt_eq hco] at h ⊢
  cases h with
  | obj _ hg =>
  have hc : Claims.Json.Good (.obj (kvs.insert "nonce" (.str x))) := hg "coins" _ (by
    rw [Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.getElem?_insert_self hm])
  cases hc with
  | obj _ hk =>
  refine .obj hm.insert fun k v hv => ?_
  rw [Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.getElem?_insert hm] at hv
  split at hv
  · obtain rfl := Option.some.inj hv
    refine .obj hkv.insert fun k' v' hv' => ?_
    rw [Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.getElem?_insert hkv] at hv'
    split at hv'
    · obtain rfl := Option.some.inj hv'
      exact .str _
    · rename_i hne
      exact hk k' v' (by rw [Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.getElem?_insert hkv, ite_eq_right hne]; exact hv')
  · rename_i hne
    exact hg k v (by rw [Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.getElem?_insert hm, ite_eq_right hne]; exact hv)

/-- **The verifier's check of the `Hello` returns the nonce put in it**, for a nonce of 64 hexadecimal digits. -/
theorem checkHello_at {x hello : String} (hx : _root_.Flock.CoinTree.isHex 64 x = true)
    (hg : Claims.Json.Good (helloAt (.obj m) x)) (hc : canon (helloAt (.obj m) x) = .ok hello) :
    _root_.Flock.CoinTree.checkHello (.obj m) hello = .ok x := by
  obtain ⟨j, hp, hs⟩ := parse_canon _ _ hg hc
  have hcoins : (helloAt (.obj m) x).getObjVal? "coins" = .ok (.obj (kvs.insert "nonce" (.str x))) := by
    rw [helloAt_eq hco]
    simp only [Json.getObjVal?, Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.getElem?_insert_self hm]
    rfl
  obtain ⟨cv, hcv, hcvs⟩ := hs.getObjVal hcoins
  have hn : cv.getObjValAs? String "nonce" = .ok x := strAs_same hcvs (by
    simp only [Json.getObjVal?, Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.getElem?_insert_self hkv]
    rfl)
  have hh : ((Json.obj m).setObjVal! "coins" ((((Json.obj m).getObjVal? "coins").toOption.getD Json.null).setObjVal!
      "nonce" (Json.str x))) = helloAt (.obj m) x := rfl
  unfold _root_.Flock.CoinTree.checkHello
  simp only [hp, Except.toOption, hcv, Option.bind, hn, Option.getD_some, hx, Bool.not_true, Bool.false_eq_true,
    ite_false]
  simp only [Except.toOption] at hh
  rw [hh, hc]
  simp only [FlockComplete.ok_bind, bne_self_eq_false, Bool.false_eq_true, ite_false]
  rfl

end Hello

/-! ## The coin tree as the first message carries it -/

/-- The record's coin tree, at the bytes of the first message and the nonce. -/
def treeL (s : Setting) (root key nonce : ByteArray) : List (String × Json) :=
  [("root", hexJ root), ("key", hexJ key), ("nonce", hexJ nonce),
    ("spec", (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]).toJson)]

theorem treeL_distinct (s : Setting) (root key nonce : ByteArray) : Distinct (treeL s root key nonce) := by simp [treeL]

theorem hexOf_get (b : ByteArray) (i : ℕ) (hi : i < b.size) (d : Char) :
    (hexOf b).toList.getD (2 * i) d = hd (b[i].toNat / 16) := by
  have key : ∀ (l : List UInt8) (i : ℕ) (h : i < l.length),
      (l.flatMap fun x => [hd (x.toNat / 16), hd (x.toNat % 16)])[2 * i]? = some (hd (l[i].toNat / 16)) := by
    intro l
    induction l with
    | nil => intro i h; simp at h
    | cons x l ih =>
      intro i h
      cases i with
      | zero => rfl
      | succ i =>
        rw [List.flatMap_cons, show 2 * (i + 1) = 2 * i + 2 by ring]
        simpa using ih i (by simpa using h)
  rw [hexOf_toList, List.getD_eq_getElem?_getD, key _ i (by simpa using hi)]
  rfl

/-- **The verifier's check of the record's coin tree returns**, at a 32-byte nonce, a 64-byte root and a 256-byte key
whose last bit is clear. -/
theorem checkRecord_at (s : Setting) {root key nonce : ByteArray} (hr : root.size = 64) (hk : key.size = 256)
    (hbit : ∀ h : 255 < key.size, key[255].toNat < 128) {cj : Json}
    (hs : Same (.mkObj (treeL s root key nonce)) cj) :
    ∃ x, _root_.Flock.CoinTree.checkRecord (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]) (hexOf nonce) cj =
      .ok x := by
  have hd' := treeL_distinct s root key nonce
  have gC : ∀ {k v}, (k, v) ∈ treeL s root key nonce → (Json.mkObj (treeL s root key nonce)).getObjVal? k = .ok v :=
    fun hm => getObjVal?_mkObj hd' hm
  have hkey := strAs_same hs (gC (k := "key") (v := Json.str (hexOf key)) (by simp [treeL, hexJ]))
  have hnon := strAs_same hs (gC (k := "nonce") (v := Json.str (hexOf nonce)) (by simp [treeL, hexJ]))
  have hroot := strAs_same hs (gC (k := "root") (v := Json.str (hexOf root)) (by simp [treeL, hexJ]))
  obtain ⟨sv, hsv, hsvs⟩ := hs.getObjVal (gC (k := "spec")
    (v := (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]).toJson) (by simp [treeL]))
  obtain ⟨cs, hcs, -⟩ := canon_ok _ (good_specJson (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]))
  have hcs' : canon sv = .ok cs := by rw [← canon_same _ _ hsvs, hcs]
  obtain ⟨n, rfl, hn, hkk⟩ := same_obj_wf hs
  have hkeys : n.keys = ["key", "nonce", "root", "spec"] := keys_of hn (by decide) fun k => by
    rw [← hkk, isSome_get?_mkObj hd', Bool.eq_iff_iff, List.contains_iff_mem, List.contains_iff_mem]
    simp only [treeL, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false]
    tauto
  have hq : (n.toArray.map fun (kv : String × Json) => kv.1).qsort (· < ·) = #["key", "nonce", "root", "spec"] := by
    rw [show (n.toArray.map fun (kv : String × Json) => kv.1) = #["key", "nonce", "root", "spec"] by
      rw [show (fun (kv : String × Json) => kv.1) = Prod.fst from rfl, Std.TreeMap.Raw.map_fst_toArray_eq_keysArray,
        ← Std.TreeMap.Raw.toArray_keys, hkeys]]
    exact qsort_coinTree
  have ok' : ∀ {k x : String}, (Json.obj n).getObjValAs? String k = .ok x →
      ((Json.obj n).getObjValAs? String k).toOption = some x := fun h => by rw [h]; rfl
  have hsv' : ((Json.obj n).getObjVal? "spec").toOption = some sv := by rw [hsv]; rfl
  have hb : "01234567".contains ((hexOf key).toList.getD 510 'f') = true := by
    rw [hexOf_get key 255 (by omega) 'f', String.contains_char_eq]
    have h8 : ∀ n < 8, ("01234567".toList.contains (hd n)) = true := by decide
    simpa using h8 _ (by have := hbit (by omega); omega)
  unfold _root_.Flock.CoinTree.checkRecord
  simp only [hq, bne_self_eq_false, Bool.false_eq_true, ite_false, ok' hkey, ok' hnon, ok' hroot, Option.getD_some,
    isHex_hexOf (b := key) (n := 512) (by omega), isHex_hexOf (b := root) (n := 128) (by omega), Bool.not_true, hsv', hcs,
    hcs', FlockComplete.ok_bind]
  have hu : ((Json.obj n).getObjValAs? String "key").toOption.getD "" = hexOf key := by rw [hkey]; rfl
  beta_reduce
  generalize ((Json.obj n).getObjValAs? String "key").toOption.getD "" = u at hu ⊢
  subst hu
  simp only [hb, Bool.not_true, Bool.false_eq_true, ite_false]
  exact ⟨_, rfl⟩

/-! ## Core's record is a deployed session's, beside the coin tree -/

section Record

variable {s : Setting} {t : _root_.Flock.Stmt} {tg : _root_.Flock.Tags} (B : Stated tg s t)

/-- The session's shape once the `Hello` and the coin tree passed: the `Hello` as the record holds it, no coin tree. -/
abbrev plainSpec (s : Setting) (hello : String) : _root_.Flock.SessionSpec := specZ s.spec hello

include B

theorem digests : s.spec.sha512Digests = true := by
  rw [B.spec_eq]
  show t.tags.hm96Rows = true
  rw [B.tags_eq]
  exact B.tags.hm96

theorem dk_eq (hello : String) : (plainSpec s hello).dk = "sha512" := by
  unfold _root_.Flock.SessionSpec.dk
  rw [show (plainSpec s hello).sha512Digests = true from digests B]
  rfl

theorem dg_eq (hello : String) (h : ByteArray → ByteArray) (b : ByteArray) :
    FlockComplete.dgOf (plainSpec s hello) h b = h b := by
  unfold FlockComplete.dgOf
  rw [show (plainSpec s hello).sha512Digests = true from digests B]
  rfl

/-- What a record's bytes need for its elements to be whole: the messages' sizes, as their turns give them. -/
structure Whole (s : Setting) (m : Array ByteArray) : Prop where
  points : (m.getD 3 .empty).size = 16 * (2 * s.spec.mPts)
  values : m.getD 4 .empty = ⟨Array.replicate 32 0⟩
  coins : ∀ r < 2, ∀ (k : ℕ) (h : k < s.schedule.plan.length),
    (m.getD (s.schedule.place r k + 1) .empty).size = 16 * s.schedule.plan[k]

variable {m : Array ByteArray} (W : Whole s m) (hello : String)
include W

/-- A round of the record is the deployed record's, with its keys in another order. -/
theorem round_same {r : ℕ} (hr : r < 2) {k : ℕ} (hk : k < s.schedule.plan.length) (hk' : k < (recordRounds s m r).size) :
    Same (.mkObj (roundL s m r k s.schedule.plan[k]))
      (roundObj (plainSpec s hello) _root_.Flock.Sha512.hash k (recordRounds s m r)[k]) := by
  have e : roundList (plainSpec s hello) _root_.Flock.Sha512.hash k (recordRounds s m r)[k] =
      [("k", Lean.toJson k), ("n", Lean.toJson s.schedule.plan[k]),
        ("msg_sha512", hexJ (_root_.Flock.Sha512.hash (m.getD (s.schedule.place r k) .empty))),
        ("coins", elementsJ (m.getD (s.schedule.place r k + 1) .empty)),
        ("msg", hexJ (m.getD (s.schedule.place r k) .empty)),
        ("msg_len", Lean.toJson (m.getD (s.schedule.place r k) .empty).size)] := by
    unfold roundList
    rw [dk_eq B, dg_eq B, elementsJ_eq (W.coins r hr k hk)]
    simp [recordRounds]
    rfl
  have hd := roundList_distinct (plainSpec s hello) _root_.Flock.Sha512.hash k (recordRounds s m r)[k]
  unfold roundObj
  rw [e] at hd ⊢
  have hg := good_roundL s m r k s.schedule.plan[k]
  refine same_mkObj (roundL_distinct s m r k _) hd (fun p hp => ⟨p.2, ?_, same_of_good ?_⟩) fun p hp => ⟨p.2, ?_⟩
  · simp only [roundL, List.mem_cons, List.not_mem_nil, or_false] at hp ⊢
    tauto
  · simp only [roundL, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl
    exacts [good_toJson _, good_toJson _, .str _, good_toJson _, .str _, good_elementsJ _]
  · simp only [roundL, List.mem_cons, List.not_mem_nil, or_false] at hp ⊢
    tauto

theorem stream_same {r : ℕ} (hr : r < 2) :
    Same (.mkObj (streamL s m r)) (streamObj (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
      ((0, r, s!"{s.profile.files.tags.table}/rep{r}"), recordRounds s m r)) := by
  have hsz : (recordRounds s m r).size = s.schedule.plan.length := by simp [recordRounds]
  have e : streamList (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
      ((0, r, s!"{s.profile.files.tags.table}/rep{r}"), recordRounds s m r) =
      [("stream", .str s!"{s.profile.files.tags.table}/rep{r}"), ("parent", .str ""),
        ("label", .str (s.spec.domain s.profile.files.tags.table r)), ("at", Lean.toJson 0),
        ("root_sha512", hexJ (_root_.Flock.Sha512.hash (m.getD 2 .empty))),
        ("rounds", .arr ((Array.range (recordRounds s m r).size).map fun k =>
          roundObj (plainSpec s hello) _root_.Flock.Sha512.hash k (recordRounds s m r)[k]!))] := by
    unfold streamList
    rw [dk_eq B, dg_eq B, show (plainSpec s hello).tables = _ from B.tables]
    rfl
  have hd := streamList_distinct (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
    ((0, r, s!"{s.profile.files.tags.table}/rep{r}"), recordRounds s m r)
  unfold streamObj
  rw [e] at hd ⊢
  refine same_mkObj (streamL_distinct s m r) hd (fun p hp => ?_) fun p hp => ?_
  · simp only [streamL, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨_, List.mem_cons_self, .str _⟩
    · exact ⟨.str "", by simp, .str _⟩
    · exact ⟨.str (s.spec.domain s.profile.files.tags.table r), by simp, .str _⟩
    · exact ⟨Lean.toJson 0, by simp, .num _⟩
    · exact ⟨hexJ (_root_.Flock.Sha512.hash (m.getD 2 .empty)), by simp, .str _⟩
    · refine ⟨_, by simp only [List.mem_cons, Prod.mk.injEq, true_and, String.reduceEq, false_and, false_or]; exact .inl rfl,
        .arr (by simp [recordRounds]) fun k h₁ h₂ => ?_⟩
      have hk : k < s.schedule.plan.length := by simpa using h₁
      simp only [Array.getElem_mapIdx, Array.getElem_map, Array.getElem_range, List.getElem_toArray]
      rw [getElem!_pos _ k (by omega)]
      exact round_same B W hello hr hk (by omega)
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl <;> simp [streamL]

/-- The points the record holds are the deployed record's, at the elements of the message. -/
theorem points_eq : (#[elementsJ ((m.getD 3 .empty).extract 0 (16 * s.spec.mPts)),
      elementsJ ((m.getD 3 .empty).extract (16 * s.spec.mPts) (2 * (16 * s.spec.mPts)))] : Array Json) =
    (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))).map fun p => .arr (p.map f128J) := by
  have hp := W.points
  have h0 := elementsJ_slice (B := m.getD 3 .empty) (a := 0) (n := s.spec.mPts) (by omega)
  have h1 := elementsJ_slice (B := m.getD 3 .empty) (a := s.spec.mPts) (n := s.spec.mPts) (by omega)
  rw [Nat.mul_zero, Nat.zero_add] at h0
  rw [show 2 * (16 * s.spec.mPts) = 16 * (s.spec.mPts + s.spec.mPts) by ring, h0, h1]
  unfold ptsOf
  rw [B.points, show Array.range 2 = #[0, 1] from rfl]
  simp

theorem values_eq : elementsJ (m.getD 4 .empty) = .arr ((yOf (plainSpec s hello)).map f128J) := by
  rw [W.values]
  unfold yOf
  rw [show (plainSpec s hello).points = 2 from B.points, show (plainSpec s hello).tables = _ from B.tables]
  rw [elementsJ_eq (n := 2) rfl]
  congr 1
  simp only [List.size_toArray, List.length_cons, List.length_nil, Nat.zero_add, Nat.mul_one]
  rw [show (Array.range 2).map (coinOf (Claims.toMsg ⟨Array.replicate 32 0⟩)) = Array.replicate 2 0 by decide +kernel]

theorem link_eq : linkL s m = linkList (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
    (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) := by
  unfold linkL linkList
  rw [rootBList_one (show (plainSpec s hello).tables = _ from B.tables),
    rootBList_one (show (plainSpec s hello).tables = _ from B.tables), dk_eq B, points_eq B W, values_eq B W hello]
  simp only [dg_eq B]
  rfl

/-- The bytes the link digest covers are the messages' own. -/
theorem linked_eq : lbOf (plainSpec s hello) #[m.getD 2 .empty] (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) =
    s.spec.sigma ++ m.getD 2 .empty ++ m.getD 3 .empty ++ m.getD 4 .empty := by
  have hp := W.points
  unfold lbOf
  rw [show (plainSpec s hello).tables = _ from B.tables]
  rw [show ((#[s.profile.files.tags.table].zip #[m.getD 2 .empty]).qsort (·.1 < ·.1)) =
    #[(s.profile.files.tags.table, m.getD 2 .empty)] from
      Array.toList_inj.1 (List.perm_singleton.1 ((FlockComplete.JsonRT.ReadBack.qsort_perm _ _).toList.trans (by simp)))]
  unfold ptsOf
  rw [B.points, show Array.range 2 = #[0, 1] from rfl]
  simp only [List.map_toArray, List.map_cons, List.map_nil, List.foldl_toArray, List.foldl_cons, List.foldl_nil,
    Nat.zero_mul, Nat.one_mul]
  have h0 := pushed_eq (m.getD 3 .empty) 0 ((plainSpec s hello).sigma ++ m.getD 2 .empty) s.spec.mPts (by omega)
  have h1 := pushed_eq (m.getD 3 .empty) s.spec.mPts
    ((plainSpec s hello).sigma ++ m.getD 2 .empty ++ (m.getD 3 .empty).extract (16 * 0) (16 * (0 + s.spec.mPts)))
    s.spec.mPts (by omega)
  rw [h0, h1]
  have hy : ∀ acc, (yOf (plainSpec s hello)).foldl _root_.Flock.F128.pushBytes acc = acc ++ m.getD 4 .empty := by
    intro acc
    rw [W.values]
    unfold yOf
    rw [show (plainSpec s hello).points = 2 from B.points, show (plainSpec s hello).tables = _ from B.tables]
    show acc ++ (0 : F128).toBytes ++ (0 : F128).toBytes = _
    rw [ByteArray.append_assoc]
    congr 1
  have hx : (m.getD 3 .empty).extract (16 * 0) (16 * (0 + s.spec.mPts)) ++
      (m.getD 3 .empty).extract (16 * s.spec.mPts) (16 * (s.spec.mPts + s.spec.mPts)) = m.getD 3 .empty := by
    rw [show 16 * (0 + s.spec.mPts) = 16 * s.spec.mPts by ring, ByteArray.extract_append_extract, show min (16 * 0) (16 * s.spec.mPts) = 0 by omega,
    show max (16 * s.spec.mPts) (16 * (s.spec.mPts + s.spec.mPts)) = (m.getD 3 .empty).size by omega]
    exact ByteArray.extract_zero_size
  rw [hy, ByteArray.append_assoc (a := (plainSpec s hello).sigma ++ m.getD 2 .empty), hx]
  rfl

/-- **Core's record is a deployed session's record beside the coin tree**, up to the order of keys and the sample's. -/
theorem record_same (hu : s.spec.unitSample = some (_root_.Flock.norm s.sample)) (p0 p1 : ByteArray) :
    Same (.mkObj (recordL s m #[p0, p1] hello))
      (.mkObj (recordList (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
        (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) #[recordRounds s m 0, recordRounds s m 1] #[p0, p1] ++
          [("coin_tree", .mkObj (treeL s ((m.getD 1 .empty).extract 0 64) ((m.getD 1 .empty).extract 64 320)
            (m.getD 0 .empty)))])) := by
  have hst : ∀ r, r < 2 → Same (.mkObj (streamL s m r)) _ := fun r hr => stream_same B W hello hr
  have e : recordList (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
        (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) #[recordRounds s m 0, recordRounds s m 1] #[p0, p1] =
      [("kind", .str "flock-live-session/v1"), ("aborted", .null), ("hello", .str hello),
        ("config", .mkObj [("require_link", .bool true)]), ("link_mode", .str "exchange"),
        ("link", .mkObj (linkL s m)), ("unit_draw", _root_.Flock.norm s.sample),
        ("streams", .arr #[streamObj (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
            ((0, 0, s!"{s.profile.files.tags.table}/rep{0}"), recordRounds s m 0),
          streamObj (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
            ((0, 1, s!"{s.profile.files.tags.table}/rep{1}"), recordRounds s m 1)]),
        ("link_sha512", hexJ (_root_.Flock.Sha512.hash
          (s.spec.sigma ++ m.getD 2 .empty ++ m.getD 3 .empty ++ m.getD 4 .empty))),
        ("proof_sha512", .arr (#[p0, p1].mapIdx fun r b =>
          .mkObj [("stream", .str s!"{s.profile.files.tags.table}/rep{r}"),
            ("sha512", hexJ (_root_.Flock.Sha512.hash b))]))] := by
    unfold recordList linkObj proofObj proofList
    rw [← link_eq B W hello, repStreams_one (show (plainSpec s hello).tables = _ from B.tables), dk_eq B,
      linked_eq B W hello, show (plainSpec s hello).unitSample = _ from hu]
    simp only [dg_eq B, List.zip_toArray, List.zip_cons_cons, List.zip_nil_right, List.map_toArray, List.map_cons,
      List.map_nil, List.mapIdx_toArray, Option.getD_some]
    rfl
  have hd : Distinct (recordList (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
      (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) #[recordRounds s m 0, recordRounds s m 1] #[p0, p1] ++
        [("coin_tree", .mkObj (treeL s ((m.getD 1 .empty).extract 0 64) ((m.getD 1 .empty).extract 64 320)
          (m.getD 0 .empty)))]) := by
    rw [e]
    simp
  rw [e] at hd ⊢
  have hgl := good_linkL s m
  have hgt : Claims.Json.Good (.mkObj (treeL s ((m.getD 1 .empty).extract 0 64) ((m.getD 1 .empty).extract 64 320)
      (m.getD 0 .empty))) := good_mkObj (treeL_distinct ..) (good_cons (.str _) (good_cons (.str _) (good_cons (.str _)
        (good_cons (good_coinSpec _) good_nil))))
  refine same_mkObj (recordL_distinct s m #[p0, p1] hello) hd (fun p hp => ?_) fun p hp => ?_
  · simp only [recordL, List.mem_cons, List.not_mem_nil, or_false] at hp
    simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false]
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨_, .inl rfl, .str _⟩
    · exact ⟨_, .inr (.inl rfl), .null⟩
    · exact ⟨_, .inr (.inr (.inl rfl)), .str _⟩
    · exact ⟨_, .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr rfl))))))))), same_of_good hgt⟩
    · exact ⟨_, .inr (.inr (.inr (.inl rfl))), same_of_good (good_one _ (.bool true))⟩
    · exact ⟨_, .inr (.inr (.inr (.inr (.inl rfl)))), .str _⟩
    · exact ⟨_, .inr (.inr (.inr (.inr (.inr (.inl rfl))))), same_of_good hgl⟩
    · exact ⟨_, .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))), .str _⟩
    · exact ⟨_, .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))), same_of_good
        (good_arr_mapIdx _ _ fun r b => good_mkObj (by simp) (good_cons (.str _) (good_cons (.str _) good_nil)))⟩
    · refine ⟨_, .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))), .arr (by simp) fun i h₁ h₂ => ?_⟩
      rcases (show i = 0 ∨ i = 1 by simp at h₂; omega) with rfl | rfl
      all_goals
        simp only [Array.getElem_map, List.getElem_toArray, List.getElem_cons_zero, List.getElem_cons_succ]
      · exact hst 0 (by omega)
      · exact hst 1 (by omega)
    · exact ⟨_, .inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))), same_norm B.good⟩
  · simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [recordL]

end Record

/-! ## The honest run's messages -/

section Honest

variable {s : Setting} {t : _root_.Flock.Stmt} {tg : _root_.Flock.Tags} (B : Stated tg s t) {n : ByteArray} {run : Session}
  {first : Message} (hfirst : first.length = 8 * 320 - 1) (ω : Live s)

theorem bytesOf_size {msg : Message} {n : ℕ} (h : msg.length = 8 * n) : (bytesOf (some msg)).size = n := by
  obtain ⟨b, hb⟩ := toBytes_some (m := msg) (by omega)
  obtain ⟨-, rfl⟩ := toBytes_eq hb
  rw [bytesOf_some hb, bytesOfBits_size]
  omega

theorem run_nonce : (runBytes s first ω n run).getD 0 .empty = n := by
  rw [runBytes_getD (by rw [turns_length]; omega)]
  unfold runByte honestAt
  exact bytesOf_some (toBytes_ofBytes _)

theorem run_first : (runBytes s first ω n run).getD 1 .empty = bytesOf (some (first ++ [false])) := by
  rw [runBytes_getD (by rw [turns_length]; omega)]
  rfl

include hfirst in
/-- **The first message's bytes are a 64-byte root and a 256-byte key whose last bit is clear.** -/
theorem first_key : (bytesOf (some (first ++ [false]))).size = 320 ∧
    ∀ h : 319 < (bytesOf (some (first ++ [false]))).size, (bytesOf (some (first ++ [false])))[319].toNat < 128 := by
  have hl : (first ++ [false]).length = 8 * 320 := by rw [List.length_append, hfirst]; rfl
  refine ⟨bytesOf_size hl, fun h => ?_⟩
  obtain ⟨b, hb⟩ := toBytes_some (m := first ++ [false]) (by omega)
  have hbit : ∀ (b' : ByteArray) (e : b' = b) (h : 319 < b'.size), b'[319].toBitVec.getLsbD 7 = false := by
    rintro b' rfl h
    obtain ⟨-, rfl⟩ := toBytes_eq hb
    rw [bytesOfBits_bit _ h (by omega), dite_eq_left (by omega)]
    simp only [Fin.getElem_fin]
    rw [List.getElem_append_right (by omega)]
    simp
  have := hbit _ (bytesOf_some hb) h
  generalize (bytesOf (some (first ++ [false])))[319] = x at this ⊢
  have key : ∀ y : BitVec 8, y.getLsbD 7 = false → y.toNat < 128 := by decide
  exact key _ this

include B in
/-- **A run's messages are whole**, of their turns' sizes. -/
theorem run_whole : Whole s (runBytes s first ω n run) := by
  have hturn := turns_length (s := s)
  refine ⟨?_, ?_, fun r hr k hk => ?_⟩
  · rw [runBytes_getD (by omega)]
    show (bytesOf (some (List.ofFn ω.1))).size = _
    exact bytesOf_size (by rw [List.length_ofFn]; ring)
  · rw [runBytes_getD (by omega)]
    show bytesOf (some (ofBytes ⟨Array.replicate (16 * s.spec.points) 0⟩)) = _
    rw [bytesOf_some (toBytes_ofBytes _), B.points]
  · have hj : r * s.schedule.plan.length + k < (rounds s).length := by
      rw [rounds_length]
      rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl <;> omega
    have hget : ((rounds s)[r * s.schedule.plan.length + k]).2 = s.schedule.plan[k] := by
      rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl <;>
        simp [rounds, hk]
    obtain ⟨c, hc⟩ := message_ofFn (rounds s) ω.2 _ hj
    simp only [Schedule.place]
    rw [runBytes_getD (by omega),
      show 5 + 2 * (r * s.schedule.plan.length + k) + 1 = 6 + 2 * (r * s.schedule.plan.length + k) by omega,
      (runByte_round ω hj).2, hc, bytesOf_size (n := 16 * ((rounds s)[r * s.schedule.plan.length + k]).2)
        (by rw [List.length_ofFn]; ring), hget]

/-- **A recorded repetition has a round, each of 1 to 65,536 coins**, where the plan has one and its counts are. -/
theorem recorded_ok {m : Array ByteArray} (h0 : 0 < s.schedule.plan.length)
    (hn : ∀ c ∈ s.schedule.plan, 1 ≤ c ∧ c ≤ 65536) (r : ℕ) :
    0 < (recordRounds s m r).size ∧ ∀ x ∈ recordRounds s m r, 1 ≤ x.n ∧ x.n ≤ 65536 ∧ x.coins.size = x.n := by
  constructor
  · simpa [recordRounds] using h0
  · intro x hx
    obtain ⟨k, hk, rfl⟩ := Array.mem_iff_getElem.1 hx
    have hk' : k < s.schedule.plan.length := by simpa [recordRounds] using hk
    have := hn _ (List.getElem_mem hk')
    simp only [recordRounds, Array.getElem_mapIdx, List.getElem_toArray, Array.size_map, Array.size_range, and_true]
    omega

include B hfirst in
/-- **The record of a session's run decodes** as the session its messages hold (`recordSess`), in either mode: for a
setting whose names and sample are printable ASCII, a 32-byte nonce, a non-empty root in the session's link message and
a plan of rounds of 1 to 65,536 coins. -/
theorem record_decodes_run (V : Written tg s) (hsize : n.size = 32) {b : ByteArray} (hb : run.root = some b)
    (hpos : 0 < b.size) (hp0 : 0 < s.schedule.plan.length) (hpn : ∀ c ∈ s.schedule.plan, 1 ≤ c ∧ c ≤ 65536)
    (p0 p1 : ByteArray) :
    (record s (runBytes s first ω n run) #[p0, p1] >>= _root_.Flock.Record.decode s.spec) =
      .ok (recordSess s (runBytes s first ω n run) #[p0, p1]) := by
  unfold recordSess
  have W := run_whole B ω (first := first) (n := n) (run := run)
  have h0 := run_nonce ω (first := first) (n := n) (run := run)
  have h1 := run_first ω (first := first) (n := n) (run := run)
  have hroot : 0 < ((runBytes s first ω n run).getD 2 .empty).size := by
    rw [runBytes_root hb]
    exact hpos
  have hrec := recorded_ok (m := runBytes s first ω n run) hp0 hpn
  generalize runBytes s first ω n run = m at *
  obtain ⟨own, kvs, hown, hm, hkv, hco, hg⟩ := B.hello_obj
  obtain ⟨hU, hsample⟩ := B.sample_ok
  -- the `Hello`
  have hg' := good_helloAt hm hkv hco (hexOf (m.getD 0 .empty)) hg
  obtain ⟨hello, hc, -⟩ := canon_ok _ hg'
  have hnonce : _root_.Flock.CoinTree.isHex 64 (hexOf (m.getD 0 .empty)) = true := isHex_hexOf (by
    rw [h0, hsize])
  -- the text
  have hp := printable_recordL B V m #[p0, p1] (canon_printable hc)
  have hs := record_same B W hello hU p0 p1
  have hgR := hs.good (good_recordL s m #[p0, p1] hello B.good)
  have hwrite : record s m #[p0, p1] = .ok (printJ (.mkObj (recordL s m #[p0, p1] hello))) := by
    rw [record_eq, hown]
    show (canon (helloAt (.obj own) (hexOf (m.getD 0 .empty))) >>= _) = _
    rw [hc]
    exact canon_print hp
  rw [hwrite, FlockComplete.printJ_same hs]
  show _root_.Flock.Record.decode s.spec _ = _
  rw [← _root_.Flock.With.decodeWith_std]
  -- the coin tree
  obtain ⟨j, hj, hjs⟩ := parse_print _ hgR
  have hdist : Distinct (recordList (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
      (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) #[recordRounds s m 0, recordRounds s m 1] #[p0, p1] ++
        [("coin_tree", .mkObj (treeL s ((m.getD 1 .empty).extract 0 64) ((m.getD 1 .empty).extract 64 320)
          (m.getD 0 .empty)))]) := by
    simp [recordList, dk_eq B]
    decide +kernel
  have gR : ∀ {k v}, (k, v) ∈ recordList (plainSpec s hello) _root_.Flock.Sha512.hash #[m.getD 2 .empty]
      (ptsOf s.spec (coinOf (Claims.toMsg (m.getD 3 .empty)))) #[recordRounds s m 0, recordRounds s m 1] #[p0, p1] ++
        [("coin_tree", .mkObj (treeL s ((m.getD 1 .empty).extract 0 64) ((m.getD 1 .empty).extract 64 320)
          (m.getD 0 .empty)))] → _ := fun h => getObjVal?_mkObj hdist h
  have hh : _root_.Flock.Record.str j "hello" = .ok hello :=
    str_same hjs (gR (k := "hello") (v := .str hello) (by simp [recordList, plainSpec, specZ]))
  obtain ⟨cj, hcj, hcjs⟩ := fld_same hjs (gR (k := "coin_tree") (List.mem_append_right _ (List.mem_singleton.2 rfl)))
  have h1s : (m.getD 1 .empty).size = 320 := by rw [h1]; exact (first_key hfirst).1
  obtain ⟨key, hk⟩ := checkRecord_at s (by rw [ByteArray.size_extract]; omega) (by rw [ByteArray.size_extract]; omega)
    (fun h => by
      rw [ByteArray.getElem_extract]
      have : ∀ (b : ByteArray) (e : m.getD 1 .empty = b) (hb : 319 < b.size) (h' : 64 + 255 < (m.getD 1 .empty).size),
          (m.getD 1 .empty)[64 + 255].toNat = b[319].toNat := by rintro b rfl hb h'; rfl
      rw [this _ h1 (by rw [(first_key hfirst).1]; omega) (by omega)]
      exact (first_key hfirst).2 _) hcjs
  rw [decodeWith_specZ _ B.coinTree hj (B.hello.trans (congrArg Except.ok hown)) hh
    (checkHello_at hm hkv hco hnonce hg' hc) hcj hk]
  refine decodeZk_ofFields _root_.Flock.Sha512.hash_size (spec := plainSpec s hello) B.tables rfl hsample B.sigma_pos
    hroot (by simp [ptsOf]; rfl) (fun p hp => ?_) (by rw [repStreams_one (show (plainSpec s hello).tables = _ from B.tables)]; rfl)
    (fun rs hrs => ?_) #[p0, p1] hgR fun hm => gR (List.mem_append_left _ hm)
  · obtain ⟨i, -, rfl⟩ := Array.mem_map.1 hp
    simp
    rfl
  · simp only [List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false] at hrs
    rcases hrs with rfl | rfl
    · exact hrec 0
    · exact hrec 1

/-- A nonce is 32 bytes. -/
theorem fitBytes_size (b : ByteArray) : (FlockComplete.fitBytes 32 b).size = 32 := by
  unfold FlockComplete.fitBytes
  rw [ByteArray.size_append, ByteArray.size_extract]
  simp only [ByteArray.size, Array.size_replicate]
  omega

/-- **The plain plan has a round, each of 1 to 65,536 coins.** -/
theorem plan_ok (B : Built s t) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s) :
    0 < s.schedule.plan.length ∧ ∀ c ∈ s.schedule.plan, 1 ≤ c ∧ c ≤ 65536 := by
  obtain ⟨t', h, hrr⟩ := honestRep_ok B w ρ ω 0
  have hx : (honestExtras s t ω).size + 2 ≤ 65536 := by
    rw [extraClaims_size (honestExtras_ok B ω)]
    have := B.stated.regions_le
    simp [linkPoints, ptsOf, B.stated.points]
    omega
  have hok := (repP_rounds (liveAnswers s ω) _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ _ _
    (FlockComplete.Replay.repP_repOk (liveAnswers s ω) _ _ _ _ _ _ _ _ _
      (by have := B.size.1; show 14 ≤ t.m; omega) B.levels hx _) h).1
  rw [hrr] at hok
  have hc := rep_counts B w ρ ω 0
  constructor
  · have := congrArg List.length hc
    simp only [List.length_map, Array.length_toList] at this
    omega
  · intro c hmem
    rw [← hc] at hmem
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hmem
    have := hok.2 y (Array.mem_toList_iff.1 hy)
    omega

/-- **The honest record decodes** as the session its messages hold, for a setting whose
names and sample are printable ASCII. -/
theorem record_decodes (B : Built s t) (V : Served s) :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ ω : Live s,
      (honestRecord s t w ρ ω first >>= _root_.Flock.Record.decode s.spec) = .ok (honestSess s t w ρ ω first) :=
  fun w _ ρ _ hfirst ω => record_decodes_run B.stated hfirst ω V.written (fitBytes_size ρ.1) (session_root_eq B w ρ ω)
    (root_size B w ρ).1 (plan_ok B w ρ ω).1 (plan_ok B w ρ ω).2 _ _

end Honest

end FlockArgument
