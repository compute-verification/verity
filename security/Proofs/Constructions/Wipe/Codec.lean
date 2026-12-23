import Batteries.Tactic.OpenPrivate
import MemoryAttester.WipeSpec
import Proofs.Core.CanonicalJson
import Proofs.Flock.Claims.Complete.Json.Decode
import Proofs.Properties.Pous.Wipe

/-!
# The wipe's texts decode to what they encode

`Decodes f enc a`: on every JSON value alike `enc a`, the decoder `f` returns `a`. With the deployed tree's round trip
(`CanonicalJson.canonicalJson_of_canon`) the check's decoders read back the texts of a case (`text_decodes`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open Lean (Json)
open Flock (V)
open Flock
open MemoryAttester
open Claims.Json (Same Good)
open FlockComplete.JsonRT (Distinct good_mkObj getObjVal?_mkObj same_str same_num same_null same_arr canon_ok_some canon_same)
open private intField from MemoryAttester.WipeJudge

variable {α : Type}

/-- `enc a` is printable, and `f` reads `a` from every value alike it. -/
def Decodes (f : Json → V α) (enc : α → Json) (a : α) : Prop :=
  Good (enc a) ∧ ∀ j, Same (enc a) j → f j = .ok a

/-! ## An object's fields -/

section
variable {l : List (String × Json)} {j : Json} {k : String}

theorem mem_of_lookup {v : Json} : ∀ {l : List (String × Json)}, l.lookup k = some v → (k, v) ∈ l
  | [], h => nomatch h
  | (k', v') :: l, h => by
    rw [List.lookup_cons] at h
    split at h
    · rename_i e
      cases h; cases eq_of_beq e; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (mem_of_lookup h)

theorem get_of (hs : Same (Json.mkObj l) j) (hd : Distinct l) (ctx : String) {v : Json} (hl : l.lookup k = some v) :
    ∃ v', J.get j k ctx = .ok v' ∧ Same v v' := by
  obtain ⟨v', e, h⟩ := hs.getObjVal (getObjVal?_mkObj hd (mem_of_lookup hl))
  exact ⟨v', by simp only [J.get, e], h⟩

theorem str_of (hs : Same (Json.mkObj l) j) (hd : Distinct l) (ctx : String) {s : String}
    (hl : l.lookup k = some (.str s)) : J.str j k ctx = .ok s := by
  obtain ⟨_, e, h⟩ := get_of hs hd ctx hl
  cases same_str h
  simp only [J.str, e, bind, Except.bind]; rfl

theorem hex_of (hs : Same (Json.mkObj l) j) (hd : Distinct l) (ctx : String) {b : ByteArray}
    (hl : l.lookup k = some (.str (Flock.hexOf b))) : hexField j k ctx = .ok b := by
  simp only [hexField, str_of hs hd ctx hl, Flock.Hex.unhex_hexOf, bind, Except.bind]; rfl

theorem nat_of (hs : Same (Json.mkObj l) j) (hd : Distinct l) (ctx : String) {n : ℕ}
    (hl : l.lookup k = some (Lean.toJson n)) : J.nat j k ctx = .ok n := by
  obtain ⟨_, e, h⟩ := get_of hs hd ctx hl
  cases same_num h
  simp only [J.nat, e, bind, Except.bind]; rfl

theorem int_of (hs : Same (Json.mkObj l) j) (hd : Distinct l) (ctx : String) {n : ℤ}
    (hl : l.lookup k = some (Lean.toJson n)) : intField j k ctx = .ok n := by
  obtain ⟨_, e, h⟩ := get_of hs hd ctx hl
  cases same_num h
  simp only [intField, e, bind, Except.bind]; rfl

/-- An array of encodings is read back element by element. -/
theorem mapM_of {f : Json → V α} {enc : α → Json} {as : Array α} (h : ∀ a ∈ as, ∀ j, Same (enc a) j → f j = .ok a)
    {b : Array Json} (size : (as.map enc).size = b.size)
    (alike : ∀ i (h₁ : i < (as.map enc).size) (h₂ : i < b.size), Same (as.map enc)[i] b[i]) : b.mapM f = .ok as := by
  rw [Array.mapM_eq_mapM_toList, FlockComplete.JsonRT.list_mapM_ok_of f b.toList as.toList (by simpa using size.symm)]
  · rfl
  · intro i h₁ h₂
    have := alike i (by simpa using h₂) (by simpa using h₁)
    simp only [Array.getElem_map] at this
    simpa using h _ (Array.getElem_mem _) _ this

theorem arr_of (hs : Same (Json.mkObj l) j) (hd : Distinct l) (ctx : String) {f : Json → V α} {enc : α → Json}
    {as : Array α} (h : ∀ a ∈ as, ∀ j, Same (enc a) j → f j = .ok a) (hl : l.lookup k = some (.arr (as.map enc))) :
    ∃ b, J.arr j k ctx = .ok b ∧ b.mapM f = .ok as := by
  obtain ⟨_, e, h'⟩ := get_of hs hd ctx hl
  obtain ⟨b, rfl, size, alike⟩ := same_arr h'
  exact ⟨b, by simp only [J.arr, e, bind, Except.bind]; rfl, mapM_of h size alike⟩

end

theorem good_arr {enc : α → Json} {as : Array α} (h : ∀ a ∈ as, Good (enc a)) : Good (.arr (as.map enc)) :=
  .arr fun x hx => by obtain ⟨a, ha, rfl⟩ := Array.mem_map.1 hx; exact h a ha

theorem distinct_of {l : List (String × Json)} (h : (l.map (·.1)).Nodup) : Distinct l :=
  (List.pairwise_map.1 h).imp fun ne eq => ne (Std.LawfulEqCmp.compare_eq_iff_eq.1 eq)

/-- The keys of a literal object are distinct. -/
macro "distinct" : tactic =>
  `(tactic| (refine distinct_of ?_; simp only [List.map_cons, List.map_nil]; decide))

/-! ## The case's parts -/

theorem hexArr_of {l : List (String × Json)} {j : Json} {k : String} (hs : Same (Json.mkObj l) j) (hd : Distinct l)
    (ctx : String) {bs : Array ByteArray} (hl : l.lookup k = some (.arr (bs.map fun b => .str (Flock.hexOf b)))) :
    hexArr j k ctx = .ok bs := by
  obtain ⟨b, e, h⟩ := arr_of hs hd ctx (f := fun x => do
    match Flock.unhex (← J.asStr x s!"{ctx}.{k}") with
    | .ok b => pure b
    | .error e => throw s!"{ctx}.{k}: {e}") (fun a _ j h => by
      cases same_str h
      change (match Flock.unhex (Flock.hexOf _) with | .ok b => pure b | .error e => throw _) = _
      rw [Flock.Hex.unhex_hexOf]; rfl) hl
  simp only [hexArr, e, bind, Except.bind]
  exact h

/-- A commitment's fields, as `Commitment.toJson` writes them. -/
def commitmentFields (c : StreamedWipe.Commitment) : List (String × Json) :=
  [("protocol", .str StreamedWipe.PROTOCOL), ("records_tree", .str StreamedWipe.RECORDS_TREE),
    ("server", .str (hexOf c.server)), ("session", .str (hexOf c.session)), ("labels", Lean.toJson c.params.labels),
    ("label_bytes", Lean.toJson StreamedWipe.LABEL_BYTES), ("k", Lean.toJson c.params.k),
    ("batch", Lean.toJson c.params.batch), ("limit_ns", Lean.toJson c.params.limitNs),
    ("tiers", .arr (c.params.tiers.map fun x => .arr #[.str x.1, Lean.toJson x.2])), ("clock", .str StreamedWipe.CLOCK)]

theorem commitmentFields_distinct (c : StreamedWipe.Commitment) : Distinct (commitmentFields c) := by
  unfold commitmentFields
  distinct

/-- What `Commitment.ofJson` returns on a commitment's encoding: the commitment, if its parameters are valid. -/
theorem commitment_ofJson (c : StreamedWipe.Commitment) {j : Json} (hs : Same c.toJson j) :
    StreamedWipe.Commitment.ofJson j = .ok c ∨
      c.params.check ≠ .ok () ∧ ∃ e, StreamedWipe.Commitment.ofJson j = .error e := by
  have hs : Same (Json.mkObj (commitmentFields c)) j := hs
  have hd := commitmentFields_distinct c
  obtain ⟨b, e, h⟩ := arr_of hs hd "commitment" (k := "tiers") (as := c.params.tiers)
    (enc := fun x : String × ℕ => .arr #[.str x.1, Lean.toJson x.2])
    (f := fun t => do
      let a ← J.asArr t s!"{"commitment"}.tiers"
      if a.size != 2 then throw s!"{"commitment"}.tiers: a tier is [name, bytes]"
      pure (← J.asStr a[0]! s!"{"commitment"}.tiers", ← J.asNat a[1]! s!"{"commitment"}.tiers"))
    (fun x _ j h => by
      obtain ⟨b, rfl, size, alike⟩ := same_arr h
      match b, size with
      | ⟨[b₀, b₁]⟩, _ =>
        cases same_str (alike 0 (by simp) (by simp))
        cases same_num (alike 1 (by simp) (by simp))
        rfl) rfl
  have h₁ := nat_of hs hd "commitment" (k := "labels") (n := c.params.labels) rfl
  have h₂ := nat_of hs hd "commitment" (k := "k") (n := c.params.k) rfl
  have h₃ := nat_of hs hd "commitment" (k := "batch") (n := c.params.batch) rfl
  have h₄ := nat_of hs hd "commitment" (k := "limit_ns") (n := c.params.limitNs) rfl
  have h₅ := hex_of hs hd "commitment" (k := "server") (b := c.server) rfl
  have h₆ := hex_of hs hd "commitment" (k := "session") (b := c.session) rfl
  have e' : StreamedWipe.Commitment.ofJson j = match c.params.check with
      | .ok () => .ok c
      | .error e => .error s!"commitment: {e}" := by
    unfold StreamedWipe.Commitment.ofJson
    simp only [bind, Except.bind] at h ⊢
    simp only [e, h, h₁, h₂, h₃, h₄, h₅, h₆]
    cases c.params.check <;> rfl
  rw [e']
  cases hc : c.params.check with
  | ok u => exact .inl rfl
  | error m => exact .inr ⟨by simp, _, rfl⟩

theorem good_commitment (c : StreamedWipe.Commitment) : Good c.toJson := by
  refine good_mkObj (commitmentFields_distinct c) ?_
  simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
  exact ⟨.str _, .str _, .str _, .str _, .num _, .num _, .num _, .num _, .num _,
    good_arr (enc := fun x : String × ℕ => .arr #[.str x.1, Lean.toJson x.2]) fun x _ => .arr (by
      simp only [List.mem_toArray, List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
      exact ⟨.str _, .num _⟩), .str _⟩

theorem decodes_params (p : WipeProtocol.Params) : Decodes (fun j => do
    pure ⟨← hexField j "server" "params", ← hexField j "session" "params", ← hexArr j "trusted" "params"⟩)
    WipeProtocol.Params.toJson p := by
  have hd : Distinct [("server", Json.str (Flock.hexOf p.server)), ("session", .str (Flock.hexOf p.session)),
    ("trusted", .arr (p.trusted.map fun b => .str (Flock.hexOf b)))] := by distinct
  refine ⟨good_mkObj hd ?_, fun j hs => ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    exact ⟨.str _, .str _, good_arr fun _ _ => .str _⟩
  · have hs : Same (Json.mkObj _) j := hs
    simp only [hex_of hs hd "params" (k := "server") rfl, hex_of hs hd "params" (k := "session") rfl,
      hexArr_of hs hd "params" (k := "trusted") rfl, bind, Except.bind]
    rfl

theorem decodes_batch (r : StreamedWipe.Batch) : Decodes StreamedWipe.Batch.ofJson StreamedWipe.Batch.toJson r := by
  have hd : Distinct [("b", Lean.toJson r.b), ("first", Lean.toJson r.first), ("count", Lean.toJson r.count),
    ("send_ns", Lean.toJson r.sendNs), ("receipt_ns", Lean.toJson r.receiptNs), ("wrong", Lean.toJson r.wrong),
    ("digest", Json.str (Flock.hexOf r.digest))] := by distinct
  refine ⟨good_mkObj hd ?_, fun j hs => ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    exact ⟨.num _, .num _, .num _, .num _, .num _, .num _, .str _⟩
  · have hs : Same (Json.mkObj _) j := hs
    simp only [StreamedWipe.Batch.ofJson, int_of hs hd "batch" (k := "b") rfl, int_of hs hd "batch" (k := "first") rfl,
      int_of hs hd "batch" (k := "count") rfl, int_of hs hd "batch" (k := "send_ns") rfl,
      int_of hs hd "batch" (k := "receipt_ns") rfl, int_of hs hd "batch" (k := "wrong") rfl,
      hex_of hs hd "batch" (k := "digest") rfl, bind, Except.bind]
    rfl

theorem decodes_signed (s : StreamedWipe.Signed) (valid : s.commitment.params.check = .ok ())
    (mark : s.startMark.size = 0 ∨ s.startMark.size = StreamedWipe.MARK_BYTES) :
    Decodes StreamedWipe.Signed.ofJson StreamedWipe.Signed.toJson s := by
  have hd : Distinct [("commitment", s.commitment.toJson), ("salt", Json.str (Flock.hexOf s.salt)),
    ("ended", .str s.ended), ("start_mark", .str (Flock.hexOf s.startMark)),
    ("fill_start_ns", Lean.toJson s.fillStartNs), ("fill_end_ns", Lean.toJson s.fillEndNs),
    ("batches", .arr (s.batches.map StreamedWipe.Batch.toJson)), ("scheme", .str s.scheme),
    ("public_key", .str (Flock.hexOf s.publicKey)), ("signature", .str (Flock.hexOf s.signature))] := by distinct
  refine ⟨good_mkObj hd ?_, fun j hs => ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    exact ⟨good_commitment _, .str _, .str _, .str _, .num _, .num _, good_arr fun r _ => (decodes_batch r).1, .str _,
      .str _, .str _⟩
  · have hs : Same (Json.mkObj _) j := hs
    obtain ⟨b, e, h⟩ := arr_of hs hd "signed" (k := "batches") (fun r _ => (decodes_batch r).2) rfl
    obtain ⟨jc, ec, hc⟩ := get_of hs hd "signed" (k := "commitment") rfl
    have hc := (commitment_ofJson s.commitment hc).resolve_right fun h => h.1 valid
    have hm : (s.startMark.size != 0 && s.startMark.size != StreamedWipe.MARK_BYTES) = false := by
      rcases mark with h | h <;> simp [h]
    simp only [StreamedWipe.Signed.ofJson, objs, e, h, ec, hc, hex_of hs hd "signed" (k := "start_mark") rfl, hm,
      hex_of hs hd "signed" (k := "salt") rfl, str_of hs hd "signed" (k := "ended") rfl,
      int_of hs hd "signed" (k := "fill_start_ns") rfl, int_of hs hd "signed" (k := "fill_end_ns") rfl,
      str_of hs hd "signed" (k := "scheme") rfl, hex_of hs hd "signed" (k := "public_key") rfl,
      hex_of hs hd "signed" (k := "signature") rfl, bind, Except.bind]
    rfl

theorem decodes_coins (c : CoinCommitment) : Decodes (fun j => do
    let ctx := "coins"
    pure ⟨← hexField j "session" ctx, ← hexField j "coin_root" ctx, ← hexField j "coin_key" ctx,
      ← J.nat j "blocks" ctx, ← J.nat j "k" ctx⟩) CoinCommitment.toJson c := by
  have hd : Distinct [("blocks", Lean.toJson c.blocks), ("coin_key", Json.str (Flock.hexOf c.key)),
    ("coin_root", .str (Flock.hexOf c.root)), ("k", Lean.toJson c.k), ("session", .str (Flock.hexOf c.session))] := by
    distinct
  refine ⟨good_mkObj hd ?_, fun j hs => ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    exact ⟨.num _, .str _, .str _, .num _, .str _⟩
  · have hs : Same (Json.mkObj _) j := hs
    simp only [hex_of hs hd "coins" (k := "session") rfl, hex_of hs hd "coins" (k := "coin_root") rfl,
      hex_of hs hd "coins" (k := "coin_key") rfl, nat_of hs hd "coins" (k := "blocks") rfl,
      nat_of hs hd "coins" (k := "k") rfl, bind, Except.bind]
    rfl

theorem decodes_opening (o : CoinOpening) : Decodes CoinOpening.ofJson CoinOpening.toJson o := by
  unfold Decodes CoinOpening.toJson
  have hd : Distinct [("j", Lean.toJson o.j), ("index", Lean.toJson o.index), ("salt", Json.str (Flock.hexOf o.salt)),
    ("path", .arr (o.path.map fun b => .str (Flock.hexOf b)))] := by distinct
  refine ⟨good_mkObj hd ?_, fun j hs => ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    exact ⟨.num _, .num _, .str _, good_arr fun _ _ => .str _⟩
  · have hs : Same (Json.mkObj _) j := hs
    simp only [CoinOpening.ofJson, nat_of hs hd "opening" (k := "j") rfl, nat_of hs hd "opening" (k := "index") rfl,
      hex_of hs hd "opening" (k := "salt") rfl, hexArr_of hs hd "opening" (k := "path") rfl, bind, Except.bind]
    rfl

/-! ## Texts -/

theorem exactly_of {f : Json → V α} {enc : α → Json} {a : α} (h : Decodes f enc a) {j : Json} (hs : Same (enc a) j) :
    exactly f enc j = .ok a := by
  obtain ⟨t, ht⟩ := canon_ok_some _ h.1
  simp only [exactly, h.2 j hs, ← canon_same _ _ hs, ht, bind, Except.bind, bne_self_eq_false]
  rfl

/-- **A case's text decodes to the value it was written from.** -/
theorem text_decodes {f : Json → V α} {enc : α → Json} {a : α} (h : Decodes f enc a) :
    ∃ b, WipeSpec.text (enc a) = .ok b ∧ (Core.canonicalJson b >>= f) = .ok a ∧
      (Core.canonicalJson b >>= exactly f enc) = .ok a := by
  obtain ⟨t, ht⟩ := canon_ok_some _ h.1
  obtain ⟨j, hj, hs⟩ := Verity.CanonicalJson.canonicalJson_of_canon h.1 ht
  exact ⟨t.toUTF8, by simp only [WipeSpec.text, ht, bind, Except.bind]; rfl, by rw [hj]; exact h.2 j hs,
    by rw [hj]; exact exactly_of h hs⟩

/-- A commitment's text decodes to it exactly where its parameters are valid. -/
theorem commitment_text (c : StreamedWipe.Commitment) : ∃ b, WipeSpec.text c.toJson = .ok b ∧
    ∀ c', WipeProtocol.decodeCommitment b = .ok c' ↔ c' = c ∧ c.params.check = .ok () := by
  obtain ⟨t, ht⟩ := canon_ok_some _ (good_commitment c)
  obtain ⟨j, hj, hs⟩ := Verity.CanonicalJson.canonicalJson_of_canon (good_commitment c) ht
  refine ⟨t.toUTF8, by simp only [WipeSpec.text, ht, bind, Except.bind]; rfl, fun c' => ?_⟩
  simp only [WipeProtocol.decodeCommitment, hj, bind, Except.bind]
  by_cases valid : c.params.check = .ok ()
  · rw [exactly_of ⟨good_commitment c, fun j hs => (commitment_ofJson c hs).resolve_right fun h => h.1 valid⟩ hs]
    simp [valid, eq_comm]
  · rcases commitment_ofJson c hs with h | ⟨-, e, h⟩
    · exact absurd (MemoryAttester.Properties.SecurityProofs.commitment_ofJson_check h) valid
    · simp [exactly, h, valid, bind, Except.bind]

theorem decodes_openings (os : Array CoinOpening) : Decodes openingsOf openingsJson os :=
  ⟨good_arr fun o _ => (decodes_opening o).1, fun _ hs => by
    obtain ⟨b, rfl, size, alike⟩ := same_arr hs
    exact mapM_of (fun o _ => (decodes_opening o).2) size alike⟩

/-- Evidence as the honest prover relays it, a signed session and no egress count. -/
theorem decodes_evidence (s : StreamedWipe.Signed) (valid : s.commitment.params.check = .ok ())
    (mark : s.startMark.size = 0 ∨ s.startMark.size = StreamedWipe.MARK_BYTES) :
    ∃ b, WipeSpec.text (WipeProtocol.Evidence.toJson ⟨some s, none⟩) = .ok b ∧
      WipeProtocol.decodeEvidence b = .ok ⟨some s, none⟩ := by
  have hd : Distinct [("egress_mib", Json.null), ("signed", s.toJson)] := by distinct
  have good : Good (WipeProtocol.Evidence.toJson ⟨some s, none⟩) := good_mkObj hd (by
    simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    exact ⟨.null, (decodes_signed s valid mark).1⟩)
  obtain ⟨b, hb, -, h⟩ := text_decodes (a := (⟨some s, none⟩ : WipeProtocol.Evidence)) (f := fun j => do
    let signed ← match ← J.get j "signed" "evidence" with
      | .null => pure none
      | s => pure (some (← StreamedWipe.Signed.ofJson s))
    let egressMib ← match ← J.get j "egress_mib" "evidence" with
      | .null => pure none
      | n => pure (some (← J.asInt n "evidence.egress_mib"))
    pure ⟨signed, egressMib⟩) ⟨good, fun j hs => by
    have hs : Same (Json.mkObj _) j := hs
    obtain ⟨n, en, hn⟩ := get_of hs hd "evidence" (k := "egress_mib") rfl
    obtain ⟨v, ev, hv⟩ := get_of hs hd "evidence" (k := "signed") rfl
    cases same_null hn
    have := (decodes_signed s valid mark).2 v hv
    cases hv
    simp only [en, ev, bind, Except.bind]
    rw [this]
    rfl⟩
  exact ⟨b, hb, h⟩

end Verity.Constructions.Wipe
