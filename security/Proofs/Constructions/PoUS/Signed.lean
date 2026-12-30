module

public import Proofs.Constructions.PoUS.Verdict
public import Proofs.Constructions.PoUS.Timed
public import Proofs.Constructions.Merkle
public import PousVerifier.SignedRun

/-!
# PoUS's signed run

`SignedRun.check` (`verity/pous/p2/v4/signed-run`) reads the run check's parameters and setup's public outputs, and as
evidence the memory attester's signed session, its signed setup record and, for each round, the row digest of the
block it asks with that row's Merkle path. It reads no `C*` and no table: setup's acceptance is its open premise
(`SignedRun.SETUP_ACCEPTED`). On accept it publishes `certified` false, error 0 and 0 bits (`SignedRun.PUBLIC`). No
configuration runs it.

* `signed_accepts_iff`: an accept is exactly its checks, in their order.
* `signed_sound`, **unconditional**: an accept establishes `SignedRelation`: the session audits the setup at the point
  under the designated id, each round's row is on a path to the published root, the verdict's relation at those rows,
  and the setup record signed under the session's key and id, holding what setup published.
* `SessionAudits`, the statement the run check and the signed run share: the session audits the published setup at the
  point, under the designated id, and the challenger verdict's relation holds at some digests. `verify_sessionAudits`
  and `signed_sessionAudits` are its instances. The run check's `Setup` adds `C*`'s decoding, which no part of the
  signed run reads.
* `setup_record_not_session`: the session's key also signs the setup record, under the role's one pre-image, and no
  setup record's message is a session's, or SHA-512 has a collision, so the forgery disjunct keeps its meaning.
* `signed_leaves`: each round's row names `C*`'s leaf at its index, or two strings `C*`'s tree and the path hash
  collide (`Merkle.pathBinds`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUS

open _root_.Pous _root_.Pous.EndToEnd PousVerifier PousVerifier.Properties MemoryAttester MemoryAttester.Properties
open scoped Verity.Constructions.ByteEq

/-- Each round's opening opens its index's row: the leaf `Run.rowLeaf` of the row under the published salt is on its
path to the published root. -/
def Opened (q : P2.Params) (pub : SetupProtocol.Public) (rounds : Array MemoryAttester.Round)
    (paths : Array SignedRun.Opening) : Prop :=
  paths.size = rounds.size ∧ ∀ j (hj : j < rounds.size) (hp : j < paths.size),
    Merkle.verifyPath pub.root q.blocks rounds[j].index
      (Run.rowLeaf pub.salt (rounds[j].index / q.blocksPerSegment) (rounds[j].index % q.blocksPerSegment) paths[j].row)
      paths[j].path = true

/-- The setup record is signed by the session's key under the session's scheme and id, and holds the published
blocks, commitment, salt and root. -/
def SetupSigned (pub : SetupProtocol.Public) (r : Run.ChallengePhaseRecord) (s : SignedSetupRecord) (sid : ByteArray) :
    Prop :=
  setupRecordOk SCHEMES r.signed.scheme r.signed.publicKey sid s = true ∧ s.record.blocks = pub.blocks ∧
    s.record.commitment = pub.commitment ∧ s.record.salt = pub.salt ∧ s.record.root = pub.root

/-- **The signed run's relation**, on every model `dev` of the challengers. -/
def SignedRelation (pt : Run.Point) (trusted : List ByteArray) (pub : SetupProtocol.Public) (e : SignedRun.Evidence)
    (sid : ByteArray) (dev : Challengers) : Prop :=
  AuditsSetupAt pt pub e.session.commitment ∧ e.session.commitment.session = sid ∧
    Opened pt.params pub e.session.signed.rounds e.paths ∧
    VerdictRelation SCHEMES trusted (SignedRun.expectedOf e.session.signed.rounds e.paths) e.session.signed
      e.session.commitment e.session.openings dev ∧
    SetupSigned pub e.session e.setup sid

theorem badOpening_none_iff (q : P2.Params) (pub : SetupProtocol.Public) (rounds : Array MemoryAttester.Round)
    (paths : Array SignedRun.Opening) (hs : paths.size = rounds.size) :
    SignedRun.badOpening q pub rounds paths = none ↔ Opened q pub rounds paths := by
  unfold SignedRun.badOpening
  rw [Array.find?_eq_none]
  constructor
  · intro h
    refine ⟨hs, fun j hj hp => ?_⟩
    have := h j (Array.mem_range.2 hj)
    rw [Array.getElem?_eq_getElem hj, Array.getElem?_eq_getElem hp] at this
    simpa using this
  · rintro ⟨-, h⟩ j hj
    have hj := Array.mem_range.1 hj
    rw [Array.getElem?_eq_getElem hj, Array.getElem?_eq_getElem (hs ▸ hj)]
    simpa using h j hj (hs ▸ hj)

theorem need_iff {b : Bool} {reason : String} : Run.need b reason = .ok () ↔ b = true := by
  cases b <;> simp [Run.need, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]

theorem need_bind_iff {b : Bool} {reason : String} {f : Unit → Except String Unit} :
    (Run.need b reason >>= f) = .ok () ↔ b = true ∧ f () = .ok () := by
  cases b <;> simp [Run.need, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]

/-- **An accept of the signed run is exactly its checks**, in their order. -/
theorem signed_accepts_iff (pt : Run.Point) (trusted : List ByteArray) (pub : SetupProtocol.Public)
    (e : SignedRun.Evidence) (sid : ByteArray) :
    SignedRun.checkAt SCHEMES pt trusted pub e sid = .ok () ↔
      AuditsSetupAt pt pub e.session.commitment ∧ e.session.commitment.session = sid ∧
        Opened pt.params pub e.session.signed.rounds e.paths ∧
        (verdict SCHEMES trusted (SignedRun.expectedOf e.session.signed.rounds e.paths) e.session.signed
          e.session.commitment e.session.openings).accepted = true ∧
        SetupSigned pub e.session e.setup sid := by
  unfold SignedRun.checkAt AuditsSetupAt SetupSigned
  simp only [need_bind_iff, beq_iff_eq, decide_eq_true_eq]
  by_cases hs : e.paths.size = e.session.signed.rounds.size
  swap
  · simp [hs, show ¬ Opened pt.params pub e.session.signed.rounds e.paths from fun h => hs h.1]
  have opened := badOpening_none_iff pt.params pub _ _ hs
  cases hb : SignedRun.badOpening pt.params pub e.session.signed.rounds e.paths with
  | some j => simp [← opened, hb, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]
  | none => simp only [opened.1 hb, need_bind_iff, need_iff, beq_iff_eq, hs, true_and, and_assoc]

/-- **The signed run is sound**: an accept establishes `SignedRelation` on every model of the challengers. No
assumption. -/
theorem signed_sound {pt : Run.Point} {trusted : List ByteArray} {pub : SetupProtocol.Public} {e : SignedRun.Evidence}
    {sid : ByteArray} (h : SignedRun.checkAt SCHEMES pt trusted pub e sid = .ok ()) (dev : Challengers) :
    SignedRelation pt trusted pub e sid dev :=
  let ⟨ha, hs, ho, hv, hr⟩ := (signed_accepts_iff pt trusted pub e sid).1 h
  ⟨ha, hs, ho, verdict_sound hv dev, hr⟩

/-- **The signed run is complete relative to its checks**: what meets them is accepted, publishing nothing. -/
theorem signed_complete {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : SignedRun.Evidence}
    (h : AuditsSetupAt p.point pub e.session.commitment ∧ e.session.commitment.session = p.sessionId ∧
      Opened p.point.params pub e.session.signed.rounds e.paths ∧
      (verdict SCHEMES p.trusted.toList (SignedRun.expectedOf e.session.signed.rounds e.paths) e.session.signed
        e.session.commitment e.session.openings).accepted = true ∧
      SetupSigned pub e.session e.setup p.sessionId) :
    SignedRun.check SCHEMES p pub e = .accept SignedRun.PUBLIC p.point := by
  unfold SignedRun.check
  rw [(signed_accepts_iff _ _ _ _ _).2 h]

/-! ## Setup records are not sessions -/

/-- **A setup record's signed message is no session's**, or SHA-512 has a collision: a session's record is a 64-byte
digest and a setup record is at least 78 bytes, and the role's pre-image names its record (the deployed
`setupMessage_collision`). So where the session's key also signs setup records, `SignedByDevice`'s forgery disjunct
is still an LMS forgery or a SHA-512 collision: no setup-record signature is a signature of a session's message. -/
theorem setup_record_not_session {r : SetupRecord} {I sid m : ByteArray} {s : SignedChallengePhase}
    (hsid : sid.size < 2 ^ 64) (hs : s.commitment.session.size < 2 ^ 64) (hm : r.message I sid = .ok m)
    (hc : challengePhaseMessage s = some m) : ∃ x y, x ≠ y ∧ Flock.Sha512.hash x = Flock.Sha512.hash y := by
  unfold challengePhaseMessage at hc
  cases hd : s.message with
  | error e => simp [hd, bind, Except.bind, Except.toOption] at hc
  | ok d =>
    have hm' : memoryAttesterMessage (s.publicKey.extract 0 16) s.commitment.session d = .ok m := by
      simp only [hd, bind, Except.bind] at hc
      cases h' : memoryAttesterMessage (s.publicKey.extract 0 16) s.commitment.session d <;>
        simp_all [Except.toOption]
    exact setupMessage_collision hsid hs (pous_record_size hd) hm hm'

/-! ## Against the run check -/

/-- **What the run check and the signed run share**: the session audits the published setup at the point, under the
designated id, and the challenger verdict's relation holds of it at some digests. -/
def SessionAudits (pt : Run.Point) (trusted : List ByteArray) (pub : SetupProtocol.Public) (r : Run.ChallengePhaseRecord)
    (sid : ByteArray) (dev : Challengers) : Prop :=
  AuditsSetupAt pt pub r.commitment ∧ r.commitment.session = sid ∧
    ∃ expected, VerdictRelation SCHEMES trusted expected r.signed r.commitment r.openings dev

/-- The run check's instance, at the table's digests. -/
theorem verify_sessionAudits {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : RunProtocol.Evidence}
    {out : RunProtocol.Public} {prof : Run.Point} (h : verify p pub e = .accept out prof) (dev : Challengers) :
    SessionAudits p.point p.trusted.toList pub e.session p.sessionId dev := by
  obtain ⟨h1, h2, -, -, h5, h6, h7, h8, h9, h10, -⟩ :=
    EndToEnd.SecurityProofs.checkAt_ok ((verify_iff p pub e out prof).1 h).1.2
  exact ⟨⟨h1, h2, h5, h6, h7, h8, h9⟩, h10, _, verdict_sound (verify_verdict h) dev⟩

/-- The signed run's instance, at the openings' rows. -/
theorem signed_sessionAudits {pt : Run.Point} {trusted : List ByteArray} {pub : SetupProtocol.Public}
    {e : SignedRun.Evidence} {sid : ByteArray} {dev : Challengers} (h : SignedRelation pt trusted pub e sid dev) :
    SessionAudits pt trusted pub e.session sid dev :=
  ⟨h.1, h.2.1, _, h.2.2.2.1⟩

/-! ## To `C*`'s leaves -/

/-- **Each round's row names `C*`'s leaf at its index**: for every `C*` whose leaves are `blocks`
digests of 64 bytes with the published root, the leaf of round `j`'s opened row is `C*`'s leaf at the round's index,
or one of `C*`'s tree's node strings collides with another node-shaped string. -/
theorem signed_leaves {pt : Run.Point} {trusted : List ByteArray} {pub : SetupProtocol.Public}
    {e : SignedRun.Evidence} {sid : ByteArray} {dev : Challengers} (h : SignedRelation pt trusted pub e sid dev)
    (C : Array (Array ByteArray)) (hsize : (leaves pub.salt C).size = pt.params.blocks)
    (hwide : ∀ k (hk : k < (leaves pub.salt C).size), (leaves pub.salt C)[k].size = 64)
    (hroot : Merkle.root (leaves pub.salt C) = some pub.root) :
    ∀ j (hj : j < e.session.signed.rounds.size) (hp : j < e.paths.size),
      Run.rowLeaf pub.salt (e.session.signed.rounds[j].index / pt.params.blocksPerSegment)
          (e.session.signed.rounds[j].index % pt.params.blocksPerSegment) e.paths[j].row =
          (leaves pub.salt C)[e.session.signed.rounds[j].index]! ∨
        Collides (· ∈ nodeInputs (leaves pub.salt C) 0 (leaves pub.salt C).size) Merkle.NodeShaped := by
  intro j hj hp
  have hmth : Merkle.mth (leaves pub.salt C) 0 (leaves pub.salt C).size = pub.root := by
    unfold Merkle.root at hroot
    split at hroot
    · cases hroot
    · exact Option.some.inj hroot
  have hv := h.2.2.1.2 j hj hp
  rw [← hmth, ← hsize] at hv
  exact Merkle.pathBinds _ _ _ _ hwide (Properties.Certifier.Bytes.hash_size _) hv

end Verity.Constructions.PoUS
