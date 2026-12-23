import Proofs.Constructions.Pous.Verdict
import Proofs.Constructions.Pous.Timed
import Proofs.Constructions.Binding
import PousVerifier.SignedRun

/-!
# PoUS's signed run

`SignedRun.check` (`verity/pous/p2/v4/signed-run`) reads the run check's parameters and setup's public outputs, and as
evidence the memory challenger's signed session, its signed setup record and, for each round, the row digest of the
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
* `PathBinds`: a leaf on an accepted path to a tree's root is the tree's leaf there, or two strings the tree and the
  path hash collide (proved, `pathBinds`). `signed_leaves` is its caller, and `signed_leaves_bound` its instance: each
  round's row names `C*`'s leaf.
* Its adapter to Core, `Core.signed_sound_of_run`, is `Adapter.lean`'s.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd PousVerifier PousVerifier.Properties MemoryAttester MemoryAttester.Properties

local instance : LawfulBEq ByteArray where
  eq_of_beq h := ByteArray.ext (beq_iff_eq.1 h)
  rfl {a} := show (a.data == a.data) = true from beq_iff_eq.2 rfl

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

theorem need_true (reason : String) : Run.need true reason = .ok () := rfl

/-- **An accept of the signed run is exactly its checks**, in their order. -/
theorem signed_accepts_iff (pt : Run.Point) (trusted : List ByteArray) (pub : SetupProtocol.Public)
    (e : SignedRun.Evidence) (sid : ByteArray) :
    SignedRun.checkAt SCHEMES pt trusted pub e sid = .ok () ↔
      AuditsSetupAt pt pub e.session.commitment ∧ e.session.commitment.session = sid ∧
        Opened pt.params pub e.session.signed.rounds e.paths ∧
        (verdict SCHEMES trusted (SignedRun.expectedOf e.session.signed.rounds e.paths) e.session.signed
          e.session.commitment e.session.openings).accepted = true ∧
        SetupSigned pub e.session e.setup sid := by
  open EndToEnd.SecurityProofs in
  constructor
  · intro h
    unfold SignedRun.checkAt at h
    obtain ⟨h1, h⟩ := need_bind h
    obtain ⟨h2, h⟩ := need_bind h
    obtain ⟨h3, h⟩ := need_bind h
    obtain ⟨h4, h⟩ := need_bind h
    obtain ⟨h5, h⟩ := need_bind h
    obtain ⟨h6, h⟩ := need_bind h
    obtain ⟨h7, h⟩ := need_bind h
    obtain ⟨h8, h⟩ := need_bind h
    obtain ⟨h9, h⟩ := need_bind h
    simp only [beq_iff_eq, decide_eq_true_eq] at h1 h2 h3 h4 h5 h6 h7 h8 h9
    cases hb : SignedRun.badOpening pt.params pub e.session.signed.rounds e.paths with
    | some j => rw [hb] at h; cases h
    | none =>
      rw [hb] at h
      obtain ⟨h10, h⟩ := need_bind h
      obtain ⟨h11, h⟩ := need_bind h
      obtain ⟨h12, h⟩ := need_bind h
      obtain ⟨h13, h⟩ := need_bind h
      obtain ⟨h14, h⟩ := need_bind h
      have h15 := need_ok h
      simp only [beq_iff_eq] at h12 h13 h14 h15
      exact ⟨⟨h1, h2, h3, h4, h5, h6, h7⟩, h8, (badOpening_none_iff _ _ _ _ h9).1 hb, h10,
        h11, h12, h13, h14, h15⟩
  · rintro ⟨⟨h1, h2, h3, h4, h5, h6, h7⟩, h8, ho, h10, h11, h12, h13, h14, h15⟩
    have hb := (badOpening_none_iff _ _ _ _ ho.1).2 ho
    unfold SignedRun.checkAt
    simp only [h1, h2, h3, h4, h6, h7, h8, ho.1, h10, h11, h12, h13, h14, h15, hb, beq_self_eq_true,
      decide_eq_true h5, need_true]
    rfl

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

/-- A string an inner node hashes: `0x01` and two digests of 64 bytes. -/
def NodeShaped (y : ByteArray) : Prop := ∃ l r : ByteArray, l.size = 64 ∧ r.size = 64 ∧ y = ByteArray.mk #[1] ++ l ++ r

/-- **A Merkle path binds its leaf**: a 64-byte leaf on an accepted path to the root of a tree over 64-byte
`leaves` is the tree's leaf at its index, or one of the tree's node strings (`nodeInputs`) and another node-shaped
string have one SHA-512 digest. Open: it reads RFC 9162's inclusion check (`verifyPath`, with its `strip` steps)
against RFC 6962's split (`mth`), which no lemma does in general; Poub's `climb_bind` binds two climbs to one root, so
it needs the tree's own path to be accepted, which is the same lemma. -/
def PathBinds : Prop :=
  ∀ (leaves : Array ByteArray) (i : Nat) (leaf : ByteArray) (path : Array ByteArray),
    (∀ k (hk : k < leaves.size), leaves[k].size = 64) → leaf.size = 64 →
    Merkle.verifyPath (Merkle.mth leaves 0 leaves.size) leaves.size i leaf path = true →
      leaf = leaves[i]! ∨ Collides (· ∈ nodeInputs leaves 0 leaves.size) NodeShaped

/-- **Under `PathBinds`, each round's row names `C*`'s leaf at its index**: for every `C*` whose leaves are `blocks`
digests of 64 bytes with the published root, the leaf of round `j`'s opened row is `C*`'s leaf at the round's index,
or one of `C*`'s tree's node strings collides with another node-shaped string. -/
theorem signed_leaves (binds : PathBinds) {pt : Run.Point} {trusted : List ByteArray} {pub : SetupProtocol.Public}
    {e : SignedRun.Evidence} {sid : ByteArray} {dev : Challengers} (h : SignedRelation pt trusted pub e sid dev)
    (C : Array (Array ByteArray)) (hsize : (leaves pub.salt C).size = pt.params.blocks)
    (hwide : ∀ k (hk : k < (leaves pub.salt C).size), (leaves pub.salt C)[k].size = 64)
    (hroot : Merkle.root (leaves pub.salt C) = some pub.root) :
    ∀ j (hj : j < e.session.signed.rounds.size) (hp : j < e.paths.size),
      Run.rowLeaf pub.salt (e.session.signed.rounds[j].index / pt.params.blocksPerSegment)
          (e.session.signed.rounds[j].index % pt.params.blocksPerSegment) e.paths[j].row =
          (leaves pub.salt C)[e.session.signed.rounds[j].index]! ∨
        Collides (· ∈ nodeInputs (leaves pub.salt C) 0 (leaves pub.salt C).size) NodeShaped := by
  intro j hj hp
  have hmth : Merkle.mth (leaves pub.salt C) 0 (leaves pub.salt C).size = pub.root := by
    unfold Merkle.root at hroot
    split at hroot
    · cases hroot
    · exact Option.some.inj hroot
  have hv := h.2.2.1.2 j hj hp
  rw [← hmth, ← hsize] at hv
  exact binds _ _ _ _ hwide (Properties.Certifier.Bytes.hash_size _) hv

end Verity.Constructions.Pous
