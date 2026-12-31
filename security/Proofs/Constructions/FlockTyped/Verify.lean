module

public import Proofs.Constructions.FlockTyped.DeployedSessionConverse
public import Proofs.Flock.Soundness.Discharge.Exec.FramesRep

/-! **The typed Flock verifier at the wire** (`verifyBytes`): the record and the two proof files decoded by the deployed
codec, the facts the typed check cannot see each by a decidable test on the decoded data, and the typed session's
check on the response and coins read from them. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round Proof Schedule)

/-! ## Decidability of the facts the typed check reads -/

instance instDecidableHold (es : List (Equation F128)) : Decidable (Hold es) := by unfold Hold; infer_instance

instance instDecidableProduct (q : Product F128) : Decidable q.Holds := by unfold Product.Holds; infer_instance

instance instDecidableWidths (m : ℕ) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof) (l : ℕ) : Decidable (Widths m cap p l) := by
  unfold Widths; infer_instance

instance instDecidableShape (m : ℕ) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof) : Decidable (Shape m cap p) := by
  unfold Shape; infer_instance

instance instDecidableShaped (S : Constraints) (p : Proof) (cap : Array ByteArray) : Decidable (Shaped S p cap) := by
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

instance instDecidablePhaseCoins (m kLog n : ℕ) (κ : Array (Array F128)) (k : ℕ) : Decidable (PhaseCoins m kLog n κ k) :=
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

instance instDecidableAnswered (m : ℕ) (C : Array (Array F128)) (k : ℕ) : Decidable (Converse.Answered m C k) :=
  decidable_of_iff' _ (answered_iff m C k)

instance instDecidableCounted (st : Stmt) (S : Constraints) (c : Array (Array F128)) : Decidable (Counted st S c) := by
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

/-- **The decode**, by the deployed codec: the record (`Record.decode`), the `fast100` schedule, the extra claims, the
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

/-- The verifier is set up with one statement, for the session's one table. -/
def oneTable (st : Stmt) : Bool := st.spec.tables.size == 1

/-- Each public word the record commits passes the statement's check of public words, which takes none. -/
def publicsAccepted (st : Stmt) (sess : RunRecord) : Bool :=
  (#[Setup.ofCircuit st].zip sess.publics).toList.all fun x => (x.1.publics x.2).toBool

/-- There is one proof file for each repetition's stream, the record names exactly those streams' proofs, and each
    proof's hash is the one the record names for its stream. -/
def proofsHashed (st : Stmt) (sess : RunRecord) (proofs : Array ByteArray) : Bool :=
  proofs.size == st.spec.repStreams.size && sess.proofSha.size == st.spec.repStreams.size &&
    (st.spec.repStreams.all fun x => sess.proofSha.any fun y => y.1 == x.2.2) &&
    (st.spec.repStreams.zip proofs).toList.all fun x =>
      !(Option.map (fun x => x.2) (Array.find? (fun y => y.1 == x.1.2.2) sess.proofSha) !=
        some (_root_.Flock.hexOf (st.spec.dg x.2)))

/-- The proof's commitment parameters are the ones the schedule pins. -/
def paramsPinned (st : Stmt) (sch : Schedule) (p : Proof) : Bool :=
  !(p.params != _root_.Flock.pcsParams st.merkle sch)

/-- The proof holds exactly the numbers the run reads (`Shaped`): a ring switch slice of 128 numbers for each claim, the
    opening's initial cap the commitment's, its messages, out-of-domain values and nonces none short and none left over,
    every digest of 64 bytes. -/
def shaped (S : Constraints) (p : Proof) (cap : Array ByteArray) : Bool := decide (Shaped S p cap)

/-- Every round of the stream issues as many coins as the verifier asks of it (`Counted`). -/
def counted (st : Stmt) (S : Constraints) (c : Array (Array F128)) : Bool := decide (Counted st S c)

/-- The batched value of the typed ring switch, which reads its slices and its coins alone. -/
def totalAt (S : Constraints) (p : Proof) (R : Array Round) : F128 :=
  switchTotal packing S (ringSwitchResponse S p.ringSwitches) (ringSwitchCoins S R (switchStart S))

theorem rsAt_total (S : Constraints) (p : Proof) (points : Array (Array F128)) (R : Array Round) :
    (rsAt S p points R).1.total = totalAt S p R := by
  unfold rsAt totalAt
  rw [checkRingSwitch_eq, sent_zero, zero_add]

/-- Every round of the stream answers the bytes the verifier frames before its coins, and the stream has no round
    left over. The frames are `FlockSoundness`'s list of a repetition's frames (`repFrames`, cut into rounds at its
    squeezes by `chunks`, written as bytes by `encs`), at the batched value of the typed ring switch. -/
def framed (st : Stmt) (sch : Schedule) (S : Constraints) (p : Proof) (r : ℕ) (s : StreamRec) : Bool :=
  let fs := (chunks (repFrames (Setup.ofCircuit st) sch (st.spec.domain st.spec.tables[0]! r).toUTF8 S.claims p
    (totalAt S p s.rounds))).1
  fs.length == s.rounds.size &&
    (List.range s.rounds.size).all fun j => decide ((s.rounds[j]!).answers ⟨(encs (fs.getD j [])).toArray⟩)

/-- The zerocheck's evaluation of C that the proof repeats is the one the verifier computes (`Repeats`). -/
def repeats (S : Constraints) (p : Proof) (c : Array (Array F128)) : Bool :=
  p.zerocheck.finalC == (zcAt S p (Converse.roundsOf c)).1.c

/-- One repetition's tests the typed check cannot see, in the order its run meets them, against the cap of the
    session's first proof. -/
def repetitionPasses (st : Stmt) (sch : Schedule) (S : Constraints) (cap : Array ByteArray) (p : Proof) (r : ℕ)
    (s : StreamRec) : Bool :=
  paramsPinned st sch p && shaped S p cap && counted st S (coinsOf s) && framed st sch S p r s &&
    repeats S p (coinsOf s)

/-- The proof's cap is the commitment the record binds. -/
def capCommitted (sess : RunRecord) (p : Proof) : Bool := p.cap.foldl (· ++ ·) ByteArray.empty == sess.rootB[0]!

/-- The two repetitions' proofs carry one cap. -/
def sameCap (p₀ p₁ : Proof) : Bool := decide (p₁.cap = p₀.cap)

/-- How the checks compute their costly parts at each deployed statement. -/
abbrev StatementParts := ∀ (st : Stmt) (h : StmtWF st) (wf : RegionsWF st), CheckParts F128 (constraintsOf st h wf)

/-- The typed session's check: every equation, both products and every path, on the response read from the two
    proofs and the coins read from the record. `parts` is `equations`'s. -/
def typedAccepts (S : Constraints) (d : Decoded) (parts : CheckParts F128 S := plainParts lagrange packing S) : Bool :=
  let r := equations lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (sessionResponse S d.p₀ d.p₁)
    (sessionCoins S d.sess.points d.s₀.rounds d.s₁.rounds) parts
  decide (Hold r.1 ∧ (∀ q ∈ r.2.1, q.Holds) ∧ r.2.2 = true)

/-- All tests on decoded files beyond the typed session check.
These include the two repetitions' framing and their shared commitment. -/
def fileChecks (st : Stmt) (S : Constraints) (proofs : Array ByteArray) (d : Decoded) : Bool :=
  oneTable st && publicsAccepted st d.sess && proofsHashed st d.sess proofs &&
      repetitionPasses st d.sch S d.p₀.cap d.p₀ 0 d.s₀ && capCommitted d.sess d.p₀ &&
      repetitionPasses st d.sch S d.p₀.cap d.p₁ 1 d.s₁ && sameCap d.p₀ d.p₁

/-- **The typed Flock verifier, run from the bytes on the wire**: the deployed codec's decode, the tests the typed check
    cannot see in the order the deployed verifier meets them, and the typed session's check. Each refusal of the
    deployed `Flock.verify` is one of these:
    - more or fewer statements than tables: `oneTable`;
    - a record that is not the session's (its kind, Hello, link, roots, points, rounds and their digests): `decode`, by
      the deployed `Record.decode`;
    - a public word the statement does not take: `publicsAccepted`;
    - an m no schedule serves: `decode`, by the deployed `fast100`;
    - a proof file missing or extra, a proof the record does not name, or one whose hash is not the named one:
      `proofsHashed`;
    - a repetition's stream missing: `decode`, by `verifyRep`'s own search;
    - a region whose bytes are not its free bits: `decode`, by the deployed extra claims;
    - a proof file that does not decode at the session's shape: `decode`, by the deployed `decodeProof`;
    - commitment parameters other than the schedule's: `paramsPinned`;
    - a proof whose lists or digests are not the run's: `shaped`;
    - a round issuing other than the coins asked of it: `counted`;
    - a round not answering the bytes framed before its coins, or a round never consumed: `framed`;
    - a repeated evaluation of C other than the computed one: `repeats`;
    - a cap other than the committed one: `capCommitted`, for the second proof with `sameCap`;
    - the two repetitions' caps differing: `sameCap`;
    - an equation, a product or a Merkle path of the zerocheck, the lincheck, the ring switch or the opening that fails:
      `typedAccepts`. -/
def verifyBytes (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) : Bool :=
  let S := constraintsOf st h wf
  match decode st text proofs with
  | none => false
  | some d =>
    fileChecks st S proofs d && typedAccepts S d

end Constructions.FlockTyped.Deployed
