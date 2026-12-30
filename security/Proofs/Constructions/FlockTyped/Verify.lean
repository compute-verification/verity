import Proofs.Constructions.FlockTyped.DeployedSessionSound
import Proofs.Flock.Soundness.Discharge.Exec.FramesRep

/-! **The new Flock verifier at the wire** (`verifyBytes`): the record and the two proof files decoded by the deployed
codec, the facts the typed check cannot see each by a decidable test on the decoded data, and the typed session's
check on the response and coins read from them. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round Proof Schedule)

/-! ## Decidability of the facts the typed check reads -/

instance (es : List (Equation F128)) : Decidable (Hold es) := by unfold Hold; infer_instance

instance (q : Product F128) : Decidable q.Holds := by unfold Product.Holds; infer_instance

instance (m : ℕ) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof) (l : ℕ) : Decidable (Widths m cap p l) := by
  unfold Widths; infer_instance

instance (m : ℕ) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof) : Decidable (Shape m cap p) := by
  unfold Shape; infer_instance

instance (S : Constraints) (p : Proof) (cap : Array ByteArray) : Decidable (Shaped S p cap) := by
  unfold Shaped; infer_instance

theorem phaseCoins_iff (m kLog n : ℕ) (κ : Array (Array F128)) (k : ℕ) :
    PhaseCoins m kLog n κ k ↔ (κ[k]!).size = 6 ∧ (κ[k + 1]!).size = m - 13 ∧ (κ[k + 2]!).size = 1 ∧
      (∀ i < m - 6, (κ[k + 3 + i]!).size = 1) ∧ (κ[k + 3 + (m - 6)]!).size = 1 ∧
      (κ[k + 3 + (m - 6) + 1]!).size = 1 ∧ (∀ j < kLog - 6, (κ[k + 3 + (m - 6) + 2 + j]!).size = 1) ∧
      (κ[k + 3 + (m - 6) + 2 + (kLog - 6)]!).size = 1 ∧
      (∀ i < n, (κ[k + 3 + (m - 6) + 3 + (kLog - 6) + i]!).size = 7) ∧
      (κ[k + 3 + (m - 6) + 3 + (kLog - 6) + n]!).size = n :=
  ⟨fun ⟨a, b, c, d, e, f, g, h, i, j⟩ => ⟨a, b, c, d, e, f, g, h, i, j⟩,
    fun ⟨a, b, c, d, e, f, g, h, i, j⟩ => ⟨a, b, c, d, e, f, g, h, i, j⟩⟩

instance (m kLog n : ℕ) (κ : Array (Array F128)) (k : ℕ) : Decidable (PhaseCoins m kLog n κ k) :=
  decidable_of_iff' _ (phaseCoins_iff m kLog n κ k)

theorem answered_iff (m : ℕ) (C : Array (Array F128)) (k : ℕ) :
    Converse.Answered m C k ↔ (C[k]!).size = m - 7 ∧ (C[k + 1]!).size = 1 ∧
      (∀ l < levelsAt m, ∀ i < (levelAt m l).lanes, (C[startAt m k l + i]!).size = 2) ∧
      (∀ l < levelsAt m - 1,
        (C[startAt m k l + (levelAt m l).lanes]!).size = (levelAt m l).cols + 1 ∧
          (C[startAt m k l + (levelAt m l).lanes + 1]!).size = 1 ∧
          (C[startAt m k l + (levelAt m l).lanes + 2]!).size = (levelAt m l).cols + 1 ∧
          (C[startAt m k l + (levelAt m l).lanes + 3]!).size = 1) ∧
      (∀ l < levelsAt m, (C[Converse.queryAt m k l]!).size = (levelAt m l).queries ∧
        (C[Converse.queryAt m k l + 1]!).size = Nat.log2 ((levelAt m l).queries - 1) + 1 ∧
        (C[Converse.queryAt m k l + 2]!).size = 1) :=
  ⟨fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, fun l hl => d l (by omega), e⟩,
    fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, fun l hl => d l (by omega), e⟩⟩

instance (m : ℕ) (C : Array (Array F128)) (k : ℕ) : Decidable (Converse.Answered m C k) :=
  decidable_of_iff' _ (answered_iff m C k)

instance (st : Stmt) (S : Constraints) (c : Array (Array F128)) : Decidable (Counted st S c) := by
  unfold Counted; infer_instance

/-! ## What the deployed codec reads -/

/-- Repetition r's stream of the statement's one table, as `verifyRep` finds it. -/
def streamOf (st : Stmt) (sess : RunRecord) (r : ℕ) : Option StreamRec :=
  sess.streams.find? fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString r

/-- A stream's coins, round by round. -/
def coinsOf (s : StreamRec) : Array (Array F128) := s.rounds.map (·.coins)

/-- What the deployed codec decodes: the record, the schedule, the extra claims at its link points, both repetitions'
    streams and both proofs. -/
structure Decoded where
  sess : RunRecord
  sch : Schedule
  extras : Array _root_.Flock.Claim
  s₀ : StreamRec
  s₁ : StreamRec
  p₀ : Proof
  p₁ : Proof

/-- **The decode**, by the deployed codec: `Record.decode` (S1–S14), the `fast100` schedule, the extra claims, the
    two streams and `decodeProof` at the shape `verifyRep` decodes with. -/
def decode (st : Stmt) (text : String) (proofs : Array ByteArray) : Option Decoded := do
  let sess ← (_root_.Flock.Record.decode st.spec text).toOption
  let sch ← _root_.Flock.fast100 st.m
  let extras ← (st.extraClaims sess.points).toOption
  let s₀ ← streamOf st sess 0
  let s₁ ← streamOf st sess 1
  let p₀ ← (_root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch extras.size) proofs[0]!).toOption
  let p₁ ← (_root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch extras.size) proofs[1]!).toOption
  pure ⟨sess, sch, extras, s₀, s₁, p₀, p₁⟩

/-! ## The tests -/

/-- One table in the statement's session. -/
def oneTable (st : Stmt) : Bool := st.spec.tables.size == 1

/-- S8: the record's committed public words pass the deployed setup's check. -/
def publicsAccepted (st : Stmt) (sess : RunRecord) : Bool :=
  (#[Setup.ofCircuit st].zip sess.publics).toList.all fun x => (x.1.publics x.2).toBool

/-- S17: one proof file per rep stream, and the record's `proof_sha` lists exactly those streams, each with its file's
    digest. -/
def proofsHashed (st : Stmt) (sess : RunRecord) (proofs : Array ByteArray) : Bool :=
  proofs.size == st.spec.repStreams.size && sess.proofSha.size == st.spec.repStreams.size &&
    (st.spec.repStreams.all fun x => sess.proofSha.any fun y => y.1 == x.2.2) &&
    (st.spec.repStreams.zip proofs).toList.all fun x =>
      !(Option.map (fun x => x.2) (Array.find? (fun y => y.1 == x.1.2.2) sess.proofSha) !=
        some (_root_.Flock.hexOf (st.spec.dg x.2)))

/-- R7/F2: the proof's PCS parameters are the pinned `fast100` ones. -/
def paramsPinned (st : Stmt) (sch : Schedule) (p : Proof) : Bool :=
  !(p.params != _root_.Flock.pcsParams st.merkle sch)

/-- S16: the proof's flattened cap is the committed `root_B`. -/
def capCommitted (sess : RunRecord) (p : Proof) : Bool := p.cap.foldl (· ++ ·) ByteArray.empty == sess.rootB[0]!

/-- S18: both proofs carry one cap. -/
def sameCap (p₀ p₁ : Proof) : Bool := decide (p₁.cap = p₀.cap)

/-- The proof is well shaped against the cap (`Shaped`). -/
def shaped (S : Constraints) (p : Proof) (cap : Array ByteArray) : Bool := decide (Shaped S p cap)

/-- The stream's coins have the schedule's counts (`Counted`). -/
def counted (st : Stmt) (S : Constraints) (c : Array (Array F128)) : Bool := decide (Counted st S c)

/-- The proof repeats the computed c (`Repeats`). -/
def repeats (S : Constraints) (p : Proof) (c : Array (Array F128)) : Bool :=
  p.zerocheck.finalC == (zcAt S p (Converse.roundsOf c)).1.c

/-- R2, S15: the stream has one round per round the rep frames (`repFrames`, cut at its squeezes by `chunks`), and
    each round answers its frames' bytes; the frames absorb the typed ring switch's batched value. -/
def framed (st : Stmt) (sch : Schedule) (S : Constraints) (points : Array (Array F128)) (p : Proof) (r : ℕ)
    (s : StreamRec) : Bool :=
  let fs := (chunks (repFrames (Setup.ofCircuit st) sch (st.spec.domain st.spec.tables[0]! r).toUTF8 S.claims p
    (rsAt S p points s.rounds).1.total)).1
  fs.length == s.rounds.size &&
    (List.range s.rounds.size).all fun j => decide ((s.rounds[j]!).answers ⟨(encs (fs.getD j [])).toArray⟩)

/-- The typed session's check: every equation, both products and every path, on the response read from the two
    proofs and the coins read from the record. -/
def typedAccepts (S : Constraints) (d : Decoded) : Bool :=
  let r := equations lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (sessionResponse S d.p₀ d.p₁)
    (sessionCoins S d.sess.points d.s₀.rounds d.s₁.rounds)
  decide (Hold r.1 ∧ (∀ q ∈ r.2.1, q.Holds) ∧ r.2.2 = true)

/-- **The new Flock verifier, run from the bytes on the wire**: the deployed codec's decode, the tests the typed check
    cannot see, and the typed session's check. -/
def verifyBytes (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) : Bool :=
  let S := constraintsOf st h wf
  match decode st text proofs with
  | none => false
  | some d =>
    oneTable st && publicsAccepted st d.sess && proofsHashed st d.sess proofs &&
      paramsPinned st d.sch d.p₀ && paramsPinned st d.sch d.p₁ && capCommitted d.sess d.p₀ && sameCap d.p₀ d.p₁ &&
      shaped S d.p₀ d.p₀.cap && shaped S d.p₁ d.p₀.cap &&
      counted st S (coinsOf d.s₀) && counted st S (coinsOf d.s₁) &&
      repeats S d.p₀ (coinsOf d.s₀) && repeats S d.p₁ (coinsOf d.s₁) &&
      framed st d.sch S d.sess.points d.p₀ 0 d.s₀ && framed st d.sch S d.sess.points d.p₁ 1 d.s₁ &&
      typedAccepts S d

end Constructions.FlockTyped.Deployed
