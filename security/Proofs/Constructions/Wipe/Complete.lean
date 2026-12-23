import Proofs.Constructions.Wipe.Sound
import Proofs.Pous.StreamedWipe.Honest
import Proofs.Properties.Pous.RunAccepts
import Proofs.Properties.Pouw.Commit

/-!
# The wipe: completeness

* `complete`: the last round accepts any honest case, from its bytes.
* `attester_is_run`: what the attester's Lean functions in the list's rounds record and sign, when every read is answered
  with its label in time, is a `WipeRun` of the device model with the round's own key and reads.
* `premises_hold`: one honest wipe, at the deployed signature scheme, the last round accepts on every coin, whose attester and
  server meet `Faithful`: `erasure`'s premises hold together with an accept.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open Lean (Json)
open MemoryAttester MemoryAttester.Properties
open Flock.SessionCoins (COIN_BINDING COIN_SCHEMA)
open _root_.Pous (Bits)
open _root_.Pous.EndToEnd.SecurityProofs.Honest (nodeAt sibs climbL_nodeAt nodeAt_size sibs_length sibs_size leaf_size)
open FlockComplete.JsonRT (canon_ok_some good_mkObj)

/-! ## A run whose reads are all answered -/

/-- A read answered with its label in time adds its batch. -/
theorem step_right {r : WipeRun} {st : WipeRecorded} {o : WipeObserved} {m i : ℕ} (open_ : st.ended = none)
    (size : st.batches.size = m) (hm : m < r.commitment.params.k) (hi : (r.reads ⟨m, hm⟩).val = i)
    (right : o.answer = wipeLabel r.key i) (t₀ : o.sendNs ≤ o.receiptNs)
    (t₁ : o.receiptNs - o.sendNs ≤ r.commitment.params.limitNs) :
    r.step st o = ⟨st.batches.push ⟨m, m, 1, o.sendNs, o.receiptNs, 0, wipeBatchDigest i o.answer⟩,
      st.answers.push o.answer, if m + 1 = r.commitment.params.k then some StreamedWipe.COMPLETE else none⟩ := by
  subst size hi
  have answered : o.answer.size = StreamedWipe.LABEL_BYTES := by rw [right]; exact SecurityProofs.Tree.hash_size _
  unfold WipeRun.step
  dsimp only
  rw [dite_eq_left ⟨open_, hm, answered⟩]
  congr 1
  · simp [right]
  · refine (ite_eq_right fun late => ?_).trans (by simp [right])
    have t : (_ && _) = true := Bool.and_eq_true_iff.2
      ⟨decide_eq_true (show (0 : ℤ) ≤ o.receiptNs - o.sendNs by omega), decide_eq_true t₁⟩
    exact Bool.noConfusion (t.symm.trans (cast (Bool.not_eq_true' _) late))

/-- An honest run's record: one batch a read, no wrong answer, ended complete. -/
theorem recorded_of (r : WipeRun) (f : ℕ → WipeObserved) (idx : ℕ → ℕ) (hk : 0 < r.commitment.params.k)
    (obs : r.observed = (List.range r.commitment.params.k).map f) (hidx : ∀ j h, (r.reads ⟨j, h⟩).val = idx j)
    (right : ∀ j < r.commitment.params.k, (f j).answer = wipeLabel r.key (idx j))
    (time : ∀ j < r.commitment.params.k, (f j).sendNs ≤ (f j).receiptNs ∧
      (f j).receiptNs - (f j).sendNs ≤ r.commitment.params.limitNs) :
    r.recorded = ⟨(Array.range r.commitment.params.k).map fun j : ℕ =>
        ⟨j, j, 1, (f j).sendNs, (f j).receiptNs, 0, wipeBatchDigest (idx j) (f j).answer⟩,
      (Array.range r.commitment.params.k).map fun j => (f j).answer, some StreamedWipe.COMPLETE⟩ := by
  have key : ∀ m ≤ r.commitment.params.k, ((List.range m).map f).foldl r.step ⟨#[], #[], none⟩ =
      ⟨(Array.range m).map fun j : ℕ => ⟨j, j, 1, (f j).sendNs, (f j).receiptNs, 0, wipeBatchDigest (idx j) (f j).answer⟩,
        (Array.range m).map fun j => (f j).answer,
        if m = r.commitment.params.k then some StreamedWipe.COMPLETE else none⟩ := by
    intro m
    induction m with
    | zero => intro _; simp [hk.ne]
    | succ m ih =>
      intro hm
      have hm' : m < r.commitment.params.k := hm
      obtain ⟨t₀, t₁⟩ := time m hm'
      rw [List.range_succ, List.map_append, List.foldl_append, ih (by omega), ite_eq_right (by omega), List.map_singleton,
        List.foldl_cons, List.foldl_nil, step_right rfl (by simp) hm' (hidx m hm') (right m hm') t₀ t₁]
      simp [Array.range_succ]
  rw [WipeRun.recorded, obs, key _ le_rfl, ite_eq_left rfl]

/-! ## The list's attester is the model's -/

theorem uniform_lt {key : ByteArray} {n L i : ℕ} {index : List FlockSoundness.Randomness.Part} (hn : 0 < n)
    (h : FlockSoundness.Randomness.uniform key n index L = some i) : i < n := by
  unfold FlockSoundness.Randomness.uniform FlockSoundness.Randomness.uniformOn at h
  obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.1 h
  exact _root_.Properties.Pouw.Commit.draw_uniform_lt n hn _ _ _ _ hr

theorem coinIndex_lt {secret server session : ByteArray} {n j i : ℕ}
    (h : WipeSpec.coinIndex secret server session n j = .ok i) : i < n := by
  unfold WipeSpec.coinIndex at h
  split at h
  · cases h
  rename_i hn
  simp only [Bool.or_eq_true, beq_iff_eq, not_or] at hn
  generalize DRAW_BYTES = L at h
  dsimp only at h
  split at h
  · rename_i hu
    cases h
    exact uniform_lt (Nat.pos_of_ne_zero hn.2) hu
  · cases h

theorem mapM_range {β : Type} {k : ℕ} {F : ℕ → Flock.V β} {g : ℕ → β} (h : ∀ j < k, F j = .ok (g j)) :
    (Array.range k).mapM F = .ok ((Array.range k).map g) := by
  rw [Array.mapM_eq_mapM_toList, FlockComplete.JsonRT.list_mapM_ok_of F _ ((Array.range k).map g).toList (by simp)
    fun j h₁ _ => by simpa using h j (by simpa using h₁)]
  rfl

/-- **The attester the list runs is the device model's.** Where the attester's own functions in the wipe's rounds draw the
reads `idx`, and every answer it holds is its read's label, received in time on its clock, its records are those of a
`WipeRun` with the round's key and reads, ended complete, and what its device is handed to sign is that run's message. -/
theorem attester_is_run (pp : WipeSpec.Params) (held : Core.Held) (idx : ℕ → ℕ) (hk : 0 < pp.wipe.k)
    (draws : ∀ j < pp.wipe.k, WipeSpec.index pp j held = .ok (idx j))
    (right : ∀ j < pp.wipe.k, held.bytes (WipeSpec.readAt pp j + 1) = WipeSpec.label (WipeSpec.attesterKey pp held) (idx j))
    (time : ∀ j < pp.wipe.k, WipeSpec.stamp held (WipeSpec.readAt pp j) ≤ WipeSpec.stamp held (WipeSpec.readAt pp j + 1) ∧
      WipeSpec.stamp held (WipeSpec.readAt pp j + 1) - WipeSpec.stamp held (WipeSpec.readAt pp j) ≤ pp.wipe.limitNs) :
    ∃ r : WipeRun, r.commitment = WipeSpec.commitment pp (held.bytes WipeSpec.SESSION_AT) ∧
      r.key = WipeSpec.attesterKey pp held ∧ (∀ j, (r.reads j).val = idx j) ∧
      r.recorded.ended = some StreamedWipe.COMPLETE ∧ WipeSpec.batches pp held = .ok r.recorded.batches ∧
      ∀ m, WipeSpec.signed pp held = .ok m → ∃ b d, WipeSpec.binding pp = .ok b ∧ r.message StreamedWipe.COMPLETE = .ok d ∧
        m = signing (held.bytes WipeSpec.SESSION_AT) pp.audit b WipeSpec.ID_SALT d := by
  let r : WipeRun := ⟨WipeSpec.commitment pp (held.bytes WipeSpec.SESSION_AT), WipeSpec.attesterKey pp held,
    (held.bytes WipeSpec.SECRET_AT).extract WipeSpec.SECRET (WipeSpec.SECRET + RECORD_SALT_BYTES),
    fun j => ⟨idx j, coinIndex_lt (draws j j.isLt)⟩, .empty, (WipeSpec.fillNs pp held).1, (WipeSpec.fillNs pp held).2,
    (List.range pp.wipe.k).map fun j => ⟨WipeSpec.stamp held (WipeSpec.readAt pp j),
      WipeSpec.stamp held (WipeSpec.readAt pp j + 1), held.bytes (WipeSpec.readAt pp j + 1)⟩⟩
  have hrec := recorded_of r _ idx hk rfl (fun _ _ => rfl) right fun j hj => by
    obtain ⟨t₀, t₁⟩ := time j hj
    exact ⟨Int.ofNat_le.2 t₀, show ((_ : ℕ) : ℤ) - ((_ : ℕ) : ℤ) ≤ ((pp.wipe.limitNs : ℕ) : ℤ) by omega⟩
  have late : WipeSpec.lateRead pp held pp.wipe.k = none := by
    unfold WipeSpec.lateRead
    rw [List.find?_eq_none]
    intro j hj
    simpa using (time j (List.mem_range.1 hj)).2
  have batches : WipeSpec.batches pp held = .ok r.recorded.batches := by
    rw [hrec]
    unfold WipeSpec.batches WipeSpec.revealed
    rw [late]
    refine mapM_range fun j hj => ?_
    simp only [draws j hj, right j hj, bind, Except.bind, beq_self_eq_true, ↓reduceIte]
    rfl
  refine ⟨r, rfl, rfl, fun _ => rfl, by rw [hrec], batches, fun m hm => ?_⟩
  unfold WipeSpec.signed at hm
  have ended : WipeSpec.ended pp held = StreamedWipe.COMPLETE := by simp [WipeSpec.ended, late]
  rw [batches, ended] at hm
  simp only [bind, Except.bind] at hm
  cases hb : WipeSpec.binding pp with
  | error e => rw [hb] at hm; cases hm
  | ok b =>
    rw [hb] at hm
    cases hr : StreamedWipe.message (WipeSpec.commitment pp (held.bytes WipeSpec.SESSION_AT))
        ((held.bytes WipeSpec.SECRET_AT).extract WipeSpec.SECRET (WipeSpec.SECRET + RECORD_SALT_BYTES))
        StreamedWipe.COMPLETE .empty (WipeSpec.fillNs pp held).1 (WipeSpec.fillNs pp held).2 r.recorded.batches with
    | error e => simp only [hr] at hm; cases hm
    | ok d =>
      simp only [hr] at hm
      exact ⟨b, d, rfl, hr, (Except.ok.inj hm).symm⟩

/-! ## The coins' openings -/

/-- A session's coins over any reads have a commitment and openings that verify. -/
theorem coins_open (session key salt : ByteArray) (w : StreamedWipe.Params) (idx : ℕ → ℕ) (hw : w.k ≤ 2 ^ 32)
    (range : ∀ j < w.k, idx j < w.labels) (labels : w.labels ≤ 2 ^ 64) (hkey : checkKey key = .ok ())
    (hsalt : salt.size = 192) (e : WipeProtocol.Evidence) : ∃ c os, Opened w ⟨session, e, c, os⟩ w.k := by
  let value (j : ℕ) : ByteArray := match coinLeaf key session j (idx j) salt with
    | .ok v => v
    | .error _ => .empty
  have hv {j : ℕ} (hj : j < w.k) : Flock.SessionCoins.coinLeaf key session j (idx j) salt = .ok (value j) := by
    obtain ⟨v, h⟩ := SecurityProofs.Inputs.coinLeaf_of key session j (idx j) salt hkey (by omega)
      (by have := range j hj; omega) hsalt
    have h' : coinLeaf key session j (idx j) salt = .ok v := h
    simp only [value, h', h]
  let d := domain COIN_BINDING session w.k
  let lf (j : ℕ) : ByteArray := d.leaf j j COIN_SCHEMA (value j)
  have hlf : ∀ i, (lf i).size = 64 := fun i => leaf_size _ _ _ _ _
  let K := Flock.log2ceil w.k
  refine ⟨⟨session, nodeAt d lf K 0, key, w.labels, w.k⟩,
    (Array.range w.k).map fun j => ⟨j, idx j, salt, (sibs d lf K 0 j).toArray⟩, rfl, rfl, rfl, by simp, fun j hj => ?_⟩
  have hj : j < w.k := by simpa using hj
  simp only [Array.getElem_map, Array.getElem_range, true_and]
  have climb : d.climb j COIN_SCHEMA (value j) (sibs d lf K 0 j).toArray = nodeAt d lf K 0 := by
    have h := climbL_nodeAt d lf K 0 j
    rw [Nat.zero_add, Nat.div_eq_of_lt (hj.trans_le (SecurityProofs.Tree.le_pow_log2ceil w.k))] at h
    exact h
  have all : (sibs d lf K 0 j).toArray.all (·.size == Flock.FV3.Sha512.scheme.bytes) = true := by
    rw [List.all_toArray, List.all_eq_true]
    exact fun x hx => beq_iff_eq.2 (sibs_size d lf hlf K 0 j x hx)
  unfold Flock.SessionCoins.verify
  simp only [hj, range j hj, hv hj, decide_true, Bool.true_and]
  unfold Flock.FV3.Domain.verifyOpening
  rw [show Flock.SessionCoins.domain COIN_BINDING session w.k = d from rfl, climb, all]
  have root : (nodeAt d lf K 0).size = Flock.FV3.Sha512.scheme.bytes := nodeAt_size d lf hlf K 0
  have length : (sibs d lf K 0 j).toArray.size = Flock.log2ceil d.count := by
    rw [List.size_toArray, sibs_length]
    rfl
  have start : d.start = 0 := rfl
  have count : d.count = w.k := rfl
  simp [root, length, start, count, hj]

/-! ## The last round accepts an honest case -/

theorem outputs_canon (pp : WipeSpec.Params) (e : WipeProtocol.Evidence) : ∃ t, Flock.canon (outputs pp e) = .ok t := by
  refine canon_ok_some _ (good_mkObj (by distinct) ?_)
  simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
  constructor
  · refine good_mkObj (by distinct) ?_
    simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    refine ⟨.num _, good_mkObj (by distinct) ?_, .str _, .arr fun x hx => ?_, .num _, .num _, .num _,
      good_arr (enc := fun x : String × ℕ => .arr #[.str x.1, Lean.toJson x.2]) fun x _ => .arr ?_⟩
    · simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
      exact ⟨.str _, .num _, .num _, .num _, .num _⟩
    · obtain ⟨g, -, rfl⟩ := List.mem_map.1 (List.mem_toArray.1 hx)
      exact .str _
    · simp only [List.mem_toArray, List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
      exact ⟨.str _, .num _⟩
  · refine good_mkObj (by distinct) ?_
    simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    exact ⟨.bool _, .num _, .str _, .num _, .num _, .num _, .num _⟩

/-- **The last round accepts an honest case, from its bytes**: a signed session the deployed check accepts, whose
coins open, relayed and sent as the rounds write them, on the statement the check publishes. -/
theorem complete {pp : WipeSpec.Params} {session : ByteArray} {s : StreamedWipe.Signed} {c : CoinCommitment}
    {os : Array CoinOpening} (opened : Opened pp.wipe ⟨session, ⟨some s, none⟩, c, os⟩ s.batches.size)
    (valid : pp.wipe.check = .ok ()) (mark : s.startMark.size = 0 ∨ s.startMark.size = StreamedWipe.MARK_BYTES)
    (check : ∃ out prof, WipeProtocol.protocol.check ⟨pp.server, session, pp.trusted⟩ (WipeSpec.commitment pp session)
      ⟨some s, none⟩ = .accept out prof) :
    ∃ e b₁ b₂, WipeSpec.text (WipeProtocol.Evidence.toJson ⟨some s, none⟩) = .ok e ∧ WipeSpec.text c.toJson = .ok b₁ ∧
      WipeSpec.text (openingsJson os) = .ok b₂ ∧
      ∀ h : Core.Held, h.bytes WipeSpec.SESSION_AT = session → h.bytes (WipeSpec.commitAt pp) = b₁ →
        h.bytes (WipeSpec.recordAt pp + 2) = e → h.bytes (WipeSpec.recordAt pp + 3) = b₂ →
        Reads pp h ⟨session, ⟨some s, none⟩, c, os⟩ ∧ verify pp (outputs pp ⟨some s, none⟩) h = .ok () := by
  obtain ⟨out, prof, check⟩ := check
  obtain ⟨rfl, rfl⟩ := check_out check
  obtain ⟨s', hs', -, hc, -⟩ := SecurityProofs.Wipe.accepted_of check
  cases hs'
  obtain ⟨e, he, de⟩ := decodes_evidence s (by rw [hc]; exact valid) mark
  obtain ⟨b₁, h₁, -, d₁⟩ := text_decodes (decodes_coins c)
  obtain ⟨b₂, h₂, d₂, -⟩ := text_decodes (decodes_openings os)
  refine ⟨e, b₁, b₂, he, h₁, h₂, fun h k₀ k₁ k₂ k₃ => ?_⟩
  have reads : Reads pp h ⟨session, ⟨some s, none⟩, c, os⟩ := ⟨k₀.symm, by rw [k₂]; exact de, by rw [k₁]; exact d₁,
    by rw [k₃]; exact d₂⟩
  obtain ⟨t, ht⟩ := outputs_canon pp ⟨some s, none⟩
  exact ⟨reads, (verify_iff pp _ h).2 ⟨_, s, reads, rfl, opened, check, ⟨t, ht, ht⟩, valid⟩⟩

/-! ## One honest wipe on every coin -/

section
variable {q κ : ℕ} (key : Bits κ → ByteArray)

/-- The verifier's parameters: the deployed tree's measured wipe, under the one trusted key `pk`. -/
def honestParams (pk : ByteArray) : WipeSpec.Params :=
  { server := MEASURED_SERVER, wipe := measuredParams, fill := 0, chunk := WipeSpec.CHUNK_MAX, trusted := #[pk], audit := .empty }

theorem measured_valid : measuredParams.check = .ok () := by
  have h : measuredParams.check.isOk = true := by decide +kernel
  cases e : measuredParams.check with
  | ok u => rfl
  | error m => rw [e] at h; cases h

/-- Read `j` of the coins, 0 past the last. -/
def readOf {pk : ByteArray} (o : Coins (honestParams pk) q κ) (j : ℕ) : ℕ :=
  if h : j < measuredParams.k then (o.1.2 ⟨j, h⟩).val else 0

/-- What the attester observes at read `j`: its label, at the measured times. -/
def observedAt {pk : ByteArray} (o : Coins (honestParams pk) q κ) (j : ℕ) : WipeObserved :=
  ⟨MEASURED_FIRST_SEND_NS + j * MEASURED_MAX_READ_NS, MEASURED_FIRST_SEND_NS + (j + 1) * MEASURED_MAX_READ_NS,
    wipeLabel (key o.2) (readOf o j)⟩

/-- An honest wipe, every read answered with its label. -/
def honestTrace {pk : ByteArray} (o : Coins (honestParams pk) q κ) : Trace :=
  ⟨MEASURED_SALT, .empty, MEASURED_FILL_START_NS, MEASURED_FILL_END_NS,
    (List.range measuredParams.k).map (observedAt key o)⟩

theorem honest_recorded {pk : ByteArray} (o : Coins (honestParams pk) q κ) :
    let r := runOf (honestParams pk) MEASURED_SESSION key o (honestTrace key o)
    r.recorded = ⟨(measuredWipe (measuredDigest (key o.2) (readOf o)) pk .empty).batches,
      (Array.range measuredParams.k).map fun j => wipeLabel (key o.2) (readOf o j), some StreamedWipe.COMPLETE⟩ := by
  intro r
  have obs : r.observed = (List.range r.commitment.params.k).map (observedAt key o) := by
    simp only [r, runOf, honestTrace, WipeSpec.commitment, honestParams]
  have h := recorded_of r (observedAt key o) (readOf o) (show 0 < 2152 by decide) obs
    (fun j h => by simp only [readOf, dite_eq_left (show j < measuredParams.k from h)]; rfl) (fun _ _ => rfl) (fun j _ => by
      simp only [observedAt, MEASURED_MAX_READ_NS]
      constructor
      · omega
      · show _ ≤ ((20000000 : ℕ) : ℤ)
        push_cast
        omega)
  exact h

/-- **The premises of `erasure` hold together with an accept.** For every key derivation and every amount `q` of prior
content there are parameters, an attester and a server, both honest, such that on every coin the last round accepts and
the relation holds. It is at an honest device, and shows `Faithful` of no
deployed attester. -/
theorem premises_hold (q κ : ℕ) (key : Bits κ → ByteArray) : ∃ (pp : WipeSpec.Params) (x : Json)
    (h : Coins pp q κ → Core.Held) (dev : Coins pp q κ → SignedWipeParty)
    (P : _root_.Pous.StreamedWipe.Prover pp.wipe.labels pp.wipe.k 512 q (pp.wipe.labels * 512) 0),
    pp.wipe.check = .ok () ∧ WipeProtocol.outsideBits pp.wipe = 0 ∧ Faithful pp MEASURED_SESSION key dev P ∧
      ∀ o, (h o).bytes WipeSpec.SESSION_AT = MEASURED_SESSION ∧ verify pp x (h o) = .ok () ∧
        ∃ v s, Reads pp (h o) v ∧ Relation (dev o) pp v s := by
  obtain ⟨k, -, I, hk⟩ := SecurityProofs.Wipe.honest_keygen
  let pp := honestParams k.publicKey
  let run (o : Coins pp q κ) : WipeRun := runOf pp MEASURED_SESSION key o (honestTrace key o)
  have valid : pp.wipe.check = .ok () := measured_valid
  have held (o : Coins pp q κ) : ∃ h : Core.Held, h.bytes WipeSpec.SESSION_AT = MEASURED_SESSION ∧
      verify pp (outputs pp ⟨none, none⟩) h = .ok () ∧ ∃ v s, Reads pp h v ∧
        Relation ⟨⟨fun _ => []⟩, fun _ => [run o]⟩ pp v s := by
    obtain ⟨sig, check⟩ := SecurityProofs.Wipe.measured_accepts (measuredDigest (key o.2) (readOf o)) hk
    let s := measuredWipe (measuredDigest (key o.2) (readOf o)) k.publicKey sig
    have size : s.batches.size = pp.wipe.k := by simp [s, measuredWipe, pp, honestParams]
    obtain ⟨c, os, opened⟩ := coins_open MEASURED_SESSION _root_.Pous.EndToEnd.SecurityProofs.Honest.honestCoinKey
      (PousVerifier.Prim.zeros 192) pp.wipe (readOf o) (show 2152 ≤ 2 ^ 32 by decide)
      (fun j hj => by simp only [readOf, dite_eq_left (show j < measuredParams.k from hj)]; exact (o.1.2 _).isLt)
      (show 16777216 ≤ 2 ^ 64 by decide) _root_.Pous.EndToEnd.SecurityProofs.Honest.checkKey_honest
      (_root_.Pous.EndToEnd.SecurityProofs.Honest.zeros_size _) ⟨some s, none⟩
    rw [← size] at opened
    obtain ⟨e, b₁, b₂, -, -, -, accepts⟩ := complete (pp := pp) opened valid (.inl rfl) check
    let h : Core.Held := (Array.range (WipeSpec.recordAt pp + 4)).map fun i => some ⟨if i = WipeSpec.SESSION_AT then
      MEASURED_SESSION else if i = WipeSpec.commitAt pp then b₁ else if i = WipeSpec.recordAt pp + 2 then e else b₂, 0⟩
    have at_ {i : ℕ} (hi : i < WipeSpec.recordAt pp + 4) : h.bytes i = if i = WipeSpec.SESSION_AT then
        MEASURED_SESSION else if i = WipeSpec.commitAt pp then b₁ else if i = WipeSpec.recordAt pp + 2 then e else b₂ := by
      simp [h, Core.Held.bytes, hi]
    have places : WipeSpec.SESSION_AT < WipeSpec.commitAt pp ∧ WipeSpec.commitAt pp < WipeSpec.recordAt pp := by
      simp only [WipeSpec.SESSION_AT, WipeSpec.commitAt, WipeSpec.recordAt, WipeSpec.readAt]
      omega
    have h₀ : h.bytes WipeSpec.SESSION_AT = MEASURED_SESSION := by rw [at_ (by omega), ite_eq_left rfl]
    obtain ⟨reads, ok⟩ := accepts h h₀ (by rw [at_ (by omega), ite_eq_right (by omega), ite_eq_left rfl])
      (by rw [at_ (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl])
      (by rw [at_ (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)])
    have hrec := honest_recorded key o
    refine ⟨h, h₀, ok, _, s, reads, ⟨rfl, by simp [pp, honestParams, s, measuredWipe], rfl, run o, by simp, rfl, rfl,
      rfl, rfl, congrArg WipeRecorded.batches hrec, ?_⟩, opened⟩
    obtain ⟨_, _, check⟩ := check
    obtain ⟨_, hs, -, -, hb, -, hn, hg⟩ := SecurityProofs.Wipe.accepted_of check
    cases hs
    exact SecurityProofs.Wipe.accepted_run (congrArg WipeRecorded.ended hrec) (congrArg WipeRecorded.batches hrec) rfl hb hn hg
  choose h h₀ ok rel using held
  refine ⟨pp, _, h, fun o => ⟨⟨fun _ => []⟩, fun _ => [run o]⟩, PousStreamedWipe.honest _ _ _ _, valid,
    show WipeProtocol.outsideBits measuredParams = 0 by decide +kernel, ?_,
    fun o => ⟨h₀ o, ok o, rel o⟩⟩
  intro o pk _ r hr _
  obtain rfl := List.mem_singleton.1 hr
  refine ⟨honestTrace key o, rfl, fun j => (PousStreamedWipe.honest_accepts _ (labels pp key o.2) o.1.2 j).trans ?_⟩
  have hj : j.val < measuredParams.k := j.isLt
  have hrec := congrArg WipeRecorded.answers (honest_recorded key o)
  show bits512 (wipeLabel (key o.2) (o.1.2 j).val) = bits512 ((run o).recorded.answers[j.val]!)
  rw [show (run o).recorded.answers = _ from hrec, getElem!_pos _ _ (by simpa using hj)]
  simp [readOf, hj]
  rfl

end

end Verity.Constructions.Wipe
