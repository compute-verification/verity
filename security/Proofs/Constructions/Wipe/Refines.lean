import constructions.Wipe
import Proofs.Constructions.Wipe.Verifier
import Proofs.Properties.Pous.WipeSigned.Inputs

/-!
# The deployed wipe check refines the library's

`refines`: if the deployed last round (`verify`) accepts, the library's `Constructions.Wipe.accepts` accepts the same
run's messages: the session id, the attester's commitment and openings as the verifier received them, the record its
signed session holds (`record`), and its signature. The library's primitives are the deployed ones (`scheme`). No
assumption; no break is needed, since the signature the deployed check verifies is the one the library verifies.

`publishes`: what the deployed accept publishes, certified or not and how many bits, is what the library's does at
`params`. `threshold_eq`: the formula a counted accept publishes is the library's `threshold`, so the library's headline
`Constructions.Wipe.erasure` is of the deployed number.

Not proved, the converse, which fails. The deployed check also asks what the library's record has no field for: that
each batch is numbered as the session's, holds one index and counts no wrong answer, that the evidence's egress is in
range, that the messages are canonical JSON, and that the statement is what the check publishes. The deployed record may
hold a start mark, which the uncounted check ignores, so `record` drops it. The library's graph does not run the deployed
rounds: only the verifier's check is tied here.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open Lean (Json)
open MemoryAttester MemoryAttester.Properties
open _root_.Rounds (Message)
open _root_.Constructions.Wipe (Scheme Record word unword accepts checks unword_word length_word read_message)

/-- Bytes on the library's wire, each low bit first. -/
def enc (b : ByteArray) : Message := b.data.toList.flatMap fun x => word 8 x.toNat

theorem enc_inj {a b : ByteArray} (h : enc a = enc b) : a = b := by
  have list : ∀ l m : List UInt8, (l.flatMap fun x => word 8 x.toNat) = (m.flatMap fun x => word 8 x.toNat) → l = m := by
    intro l
    induction l with
    | nil => intro m h; cases m with
      | nil => rfl
      | cons y m => have := congrArg List.length h; simp [length_word] at this; omega
    | cons x l ih => intro m h; cases m with
      | nil => have := congrArg List.length h; simp [length_word] at this
      | cons y m =>
        obtain ⟨e, r⟩ := List.append_inj (by simpa using h) (by simp [length_word])
        have := congrArg unword e
        rw [unword_word 8 _ x.toNat_lt, unword_word 8 _ y.toNat_lt] at this
        rw [UInt8.toNat_inj.1 this, ih m r]
  exact ByteArray.ext (Array.toList_inj.1 (list _ _ h))

theorem length_enc (b : ByteArray) : (enc b).length = 8 * b.size := by
  have wide : ∀ l : List UInt8, (l.flatMap fun x => word 8 x.toNat).length = 8 * l.length := by
    intro l; induction l with
    | nil => rfl
    | cons x l ih => rw [List.flatMap_cons, List.length_append, length_word, ih, List.length_cons]; omega
  exact wide _

open Classical in
/-- The bytes a message is of. -/
noncomputable def dec (m : Message) : ByteArray := if h : ∃ b, enc b = m then h.choose else .empty

theorem dec_enc (b : ByteArray) : dec (enc b) = b := by
  have h : ∃ c, enc c = enc b := ⟨b, rfl⟩
  simp only [dec, h, ↓reduceDIte]
  exact enc_inj h.choose_spec

/-- The library's parameters of a deployed wipe. The ratio is the one the deployed check computes. -/
def params (pp : WipeSpec.Params) : _root_.Constructions.Wipe.Params where
  labels := pp.wipe.labels
  bits := 512
  reads := pp.wipe.k
  limit := pp.wipe.limitNs
  trusted := pp.trusted.toList.map enc
  outside := WipeProtocol.outsideBits pp.wipe
  ratio := WipeProtocol.ratioOf pp.wipe

/-- The library's record of a signed session: whether it ended late, when its fill ended and each batch's two readings. -/
def record (s : StreamedWipe.Signed) : Record where
  late := s.ended != StreamedWipe.COMPLETE
  fillEnd := s.fillEndNs.toNat
  times := s.batches.toList.map fun b => (b.sendNs.toNat, b.receiptNs.toNat)
  mark := []

open Classical in
/-- **The library's primitives at the deployed ones**, for the verifier's parameters and a session id. A label is
`WipeSpec.label`, under the key the attester's secret gives (`WipeSpec.key`); a read is `WipeSpec.coinIndex` of the coins'
source; a commitment opens when the deployed openings do (`Opened`); a signature verifies when it is the LMS signature of
a session of the verifier's wipe that holds the record. What the attester alone computes, its commitment, openings and
signature, is `base`'s: no check calls it. -/
noncomputable def scheme (base : Scheme) (pp : WipeSpec.Params) (session : ByteArray) : Scheme where
  label key i := enc (WipeSpec.label (dec key) i)
  index coins n j := (WipeSpec.coinIndex (Coins.of pp.wipe.k (dec coins)).source pp.server session n j).toOption.getD 0
  commit := base.commit
  opening := base.opening
  sign := base.sign
  opens s c m o := decide (∃ v cb ob, enc v.session = s ∧ enc cb = c ∧ enc ob = o ∧ Opened pp.wipe v m ∧
    (Core.canonicalJson cb >>= CoinCommitment.ofJson) = .ok v.coins ∧ (Core.canonicalJson ob >>= openingsOf) = .ok v.openings)
  verify pk session r signature := decide (∃ s : StreamedWipe.Signed, enc s.publicKey = pk ∧
    s.commitment = WipeSpec.commitment pp s.commitment.session ∧ enc s.commitment.session = session ∧
    (record s).message = r ∧ enc s.signature = signature ∧ ∃ q, SCHEMES.lookup s.scheme = some q ∧
    ∃ m, s.message = .ok m ∧ lmsVerify q s.publicKey s.commitment.session m s.signature = .ok true)

/-- A deployed label under a key is the library's, 512 bits. -/
theorem label_eq (base : Scheme) (pp : WipeSpec.Params) (session key : ByteArray) (i : ℕ) :
    (scheme base pp session).label (enc key) i = enc (WipeSpec.label key i) ∧
      ((scheme base pp session).label (enc key) i).length = (params pp).bits := by
  have same : (scheme base pp session).label (enc key) i = enc (WipeSpec.label key i) :=
    by simp only [scheme, dec_enc]
  refine ⟨same, ?_⟩
  have size : (WipeSpec.label key i).size = 64 := by
    unfold WipeSpec.label; exact Properties.Certifier.Bytes.hash_size _
  rw [same, length_enc, size, params]

/-- A session with a message has every batch's readings in 64 bits: the message's records hold them so. -/
theorem readings {s : StreamedWipe.Signed} {m : ByteArray} (h : s.message = .ok m) :
    ∀ b ∈ s.batches.toList, b.sendNs.toNat < 2 ^ 64 ∧ b.receiptNs.toNat < 2 ^ 64 := by
  obtain ⟨-, root, hr, -⟩ := SecurityProofs.WipeInputs.message_ok h
  obtain ⟨vs, hv, -⟩ := SecurityProofs.WipeInputs.recordsRoot_ok hr
  have all := SecurityProofs.WipeInputs.array_mapM hv
  intro b hb
  obtain ⟨v, hv⟩ : ∃ v, b.value = .ok v := by
    have some_ : ∀ {l : List StreamedWipe.Batch} {us : List ByteArray},
        List.Forall₂ (fun a v => a.value = .ok v) l us → b ∈ l → ∃ v, b.value = .ok v := by
      intro l us all
      induction all with
      | nil => intro hb; simp at hb
      | cons head _ ih => intro hb; rcases List.mem_cons.1 hb with rfl | hb; exacts [⟨_, head⟩, ih hb]
    exact some_ all hb
  obtain ⟨_, _, _, b4, b5, _, -, -, -, h4, h5, -, -⟩ := SecurityProofs.WipeInputs.value_ok hv
  have fits : ∀ {x : Int} {w : String} {c : ByteArray}, StreamedWipe.beInt 8 x w = .ok c → x.toNat < 2 ^ 64 := by
    intro x w c h
    have := (SecurityProofs.WipeInputs.beInt_ok h).2
    unfold beN Flock.SessionCoins.beN at this
    split at this
    · assumption
    · cases this
  exact ⟨fits h4, fits h5⟩

/-- What the parameters' own check gives: a read, a count of reads in 32 bits, and tiers that hold the fill. -/
theorem valid_facts {w : StreamedWipe.Params} (valid : w.check = .ok ()) :
    0 < w.k ∧ w.k < 2 ^ 32 ∧ WipeProtocol.fillBits w ≤ WipeProtocol.memoryBits w := by
  refine ⟨SecurityProofs.params_check_k valid, ?_⟩
  unfold StreamedWipe.Params.check at valid
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at valid
  split at valid
  · cases valid
  rename_i first
  simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at first
  refine ⟨by omega, ?_⟩
  repeat' split at valid
  all_goals try cases valid
  all_goals simp only [WipeProtocol.fillBits, WipeProtocol.memoryBits]; omega

/-- **The deployed check refines the library's.** ONE execution. If the deployed last round accepts, the four messages
parse to a view `v` with a signed session `s`, and the library's check accepts the session id, the commitment and
openings as received, the record of `s` and its signature. No assumption. -/
theorem refines (base : Scheme) {pp : WipeSpec.Params} {x : Json} {h : Core.Held} (ok : verify pp x h = .ok ()) :
    ∃ v s, Reads pp h v ∧ v.evidence.signed = some s ∧
      accepts (scheme base pp v.session) (params pp) [enc v.session, enc (h.bytes (WipeSpec.commitAt pp)),
        (record s).message, enc s.signature, enc (h.bytes (WipeSpec.recordAt pp + 3))] = true := by
  obtain ⟨v, s, reads, signed, opened, check, -, valid⟩ := (verify_iff pp x h).1 ok
  obtain ⟨s', hs', ⟨q, hq, trusted, m, hm, hv⟩, hc, batch, ended, size, each⟩ := SecurityProofs.Wipe.accepted_of check
  obtain rfl : s = s' := Option.some.inj (signed.symm.trans hs')
  refine ⟨v, s, reads, signed, ?_⟩
  obtain ⟨pos, small, -⟩ := valid_facts valid
  have size : s.batches.size = pp.wipe.k := by
    rw [size]; simp only [StreamedWipe.Params.batches, WipeSpec.commitment] at batch ⊢; rw [batch]; simp
  have fits := readings hm
  have back : Record.read (record s).message = some (record s) := by
    refine read_message _ ?_ (by simp [record, size]; omega) (by simpa [record] using fun b hb => fits b (by simpa using hb))
    have first := (each 0 (by omega)).2.2.2 rfl
    have := (fits s.batches[0] (by simp)).1
    simp only [record]; omega
  have passes : (record s).passes (params pp) = true := by
    have timely : ∀ b ∈ s.batches.toList, b.sendNs.toNat ≤ b.receiptNs.toNat ∧
        b.receiptNs.toNat - b.sendNs.toNat ≤ pp.wipe.limitNs := by
      intro b hb
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hb
      obtain ⟨-, low, high, -⟩ := each i (by simpa using hi)
      simp only [StreamedWipe.Batch.elapsedNs, WipeSpec.commitment] at low high
      simp only [Array.getElem_toList]
      omega
    have after : s.fillEndNs.toNat ≤ s.batches[0].sendNs.toNat := by
      have := (each 0 (by omega)).2.2.2 rfl
      omega
    have head : s.batches.toList.head? = some s.batches[0] := by
      rw [List.head?_eq_getElem?, Array.getElem?_toList, Array.getElem?_eq_getElem (by omega)]
    simp only [Record.passes, record, params, ended, bne_self_eq_false, Bool.not_false, Bool.true_and, Bool.and_eq_true,
      List.length_map, Array.length_toList, size, beq_self_eq_true, List.all_eq_true, List.mem_map,
      decide_eq_true_eq, List.head?_map, head, Option.map_some, Option.all_some]
    refine ⟨?_, after⟩
    rintro _ ⟨b, hb, rfl⟩
    simpa using timely b hb
  simp only [accepts, back, Option.any_some, checks, Bool.and_eq_true, passes, and_true]
  refine ⟨⟨?_, ?_⟩, rfl⟩
  · rw [List.any_eq_true]
    refine ⟨enc s.publicKey, List.mem_map_of_mem trusted, ?_⟩
    simp only [scheme, decide_eq_true_eq]
    refine ⟨s, rfl, ?_, ?_, rfl, rfl, q, hq, m, hm, hv⟩
    · rw [hc]; rfl
    · rw [hc]; rfl
  · simp only [scheme, decide_eq_true_eq]
    rw [size] at opened
    exact ⟨v, _, _, rfl, rfl, rfl, opened, reads.2.2.1, reads.2.2.2⟩

/-- **What the deployed accept publishes is what the library's does**: not certified, and all the declared memory. -/
theorem publishes {pp : WipeSpec.Params} (valid : pp.wipe.check = .ok ()) (egress : Option ℕ) :
    _root_.Constructions.Wipe.published (params pp) egress =
      ⟨(WipeProtocol.uncounted pp.wipe).certified, (WipeProtocol.uncounted pp.wipe).foreignBits⟩ := by
  have all := (valid_facts valid).2.2
  have gap : (WipeProtocol.gaps pp.wipe StreamedWipe.EGRESS_MAX_UNITS).isEmpty = false := by simp [WipeProtocol.gaps]
  have total : pp.wipe.labels * 512 + (WipeProtocol.memoryBits pp.wipe - WipeProtocol.fillBits pp.wipe) =
      WipeProtocol.memoryBits pp.wipe := by
    simp only [WipeProtocol.fillBits, StreamedWipe.LABEL_BYTES] at all ⊢; omega
  rw [_root_.Constructions.Wipe.uncounted_certifies_nothing _ rfl]
  simp [WipeProtocol.uncounted, WipeProtocol.certify, gap, _root_.Constructions.Wipe.memoryBits, params,
    WipeProtocol.outsideBits, total]

/-- **The library's headline is of the deployed formula**: counted, an accept with `e` bits out publishes, certified,
the bits the deployed certificate does before the egress, and `e`. `Constructions.Wipe.erasure` bounds what survives. -/
theorem counted_publishes {pp : WipeSpec.Params} (valid : pp.wipe.check = .ok ())
    (computed : pp.wipe.k ≤ WipeProtocol.MAX_READS) (e : ℕ) :
    _root_.Constructions.Wipe.published {params pp with counted := true} (some e) =
      ⟨true, WipeProtocol.foreignBits pp.wipe (WipeProtocol.ratioOf pp.wipe) + e⟩ := by
  have pos := (valid_facts valid).1
  obtain ⟨ratio, samples⟩ := SecurityProofs.ratio_samples pos
  have r : WipeProtocol.ratioOf pp.wipe = WipeProtocol.ratio pp.wipe.k := by simp [WipeProtocol.ratioOf, computed]
  exact _root_.Constructions.Wipe.counted_certifies _ rfl (by simpa [params, r] using ratio) pos
    (decide_eq_true (by simpa [params, r] using samples)) e

end Verity.Constructions.Wipe
