module

public import Proofs.Constructions.FlockTyped.StatementPrivacy
public import Proofs.Constructions.FlockTyped.SaltedPrivacy
public import Proofs.Constructions.FlockTyped.DeployedLeaves
public import Proofs.Constructions.FlockTyped.SaltUse
public import Proofs.Constructions.FlockTyped.DeployedCodecs

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Game
open _root_.Flock (F128)
open FlockSoundness.ZK (Strategy Responder)
open scoped ENNReal

variable [Inhabited (ByteDigest 64)] {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "slot" => maskSlot C s
local notation "Draw" => FitCoins (E := F128) (shape)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 (shape) (slot) 1536
local notation "Index" => SaltIndex (shape)
local notation "answer" => maskedResponse D commit setup (encode C · least) (maskSlot C)
  lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s

/-- A refusal cuts off further replies. Even on success we exclude both final openings. -/
def beforeOpenings (k : Draw) : ℕ :=
  min (sentBefore (maskedSessionTurns (shape) 128) (k.1.stopsAt pinned packing (slot) 128))
    (1 + 2 * sendCount (maskedRepetitionTurns (shape) 128))

noncomputable def preReplies (a : Witness) (k : Draw) (r : Tape) :=
  (maskedSessionMessages numberCodec 128 digestCodec 512 (shape) (answer a (window r) k.1).1).take
    (beforeOpenings C s least k)

noncomputable def preDigests (a : Witness) (k : Draw) (r : Tape) :=
  sessionDigests (shape) (slot) (encode C s least a) r (scalarWords packing (answer a (window r) k.1).1)

noncomputable def preWithHashes (a : Witness) (k : Draw) (r : Tape) (h : Index → ByteDigest 64) :=
  (maskedSessionMessages numberCodec 128 digestCodec 512 (shape)
    ((answer a (window r) k.1).1.withCommitments (sessionRoots (shape) h))).take (beforeOpenings C s least k)

theorem preReplies_eq (a : Witness) (k : Draw) (r : Tape) (y : Index → SaltBits 1536) :
    preReplies C s least a k (replaceSalts (shape) (slot) 1536 r y) =
      preWithHashes C s least a k r (fun i => deployedLeaf.H
        (preDigests C s least a k r i + deployedLeaf.My (y i), deployedLeaf.cs (y i))) := by
  unfold preWithHashes preDigests
  rw [← sessionRoots_eq]
  exact replies_salts 1536 omega sizedNode sizedLeaf low lagrange skip pinned packing sizedTau innerPoint
    D commit setup (encode C · least) (maskSlot C) _root_.Flock.Zk.PAD_C s a k.1
    numberCodec 128 digestCodec 512 k.2 r y (min_le_left _ _) (min_le_right _ _)

variable {M A : Type} [Inhabited M] {n : ℕ}
  (readChallenges : (Fin n → A) → FitCoins (E := F128) (constraints C s least)) (frame : (Fin n → A) → List Message → Fin n → M)

local notation "Pads" => Index → deployedLeaf.B × deployedLeaf.C

/-- With independent hash masks. Causality must be checked for the chosen
framing even when some masks have no known salt preimage. -/
noncomputable def preMasked (a : Witness) :=
  saltedMessages sizedLeaf 1536 (shape) (slot) deployedLeaf
    (fun u => preDigests C s least a (readChallenges u))
    (fun u r h => frame u (preWithHashes C s least a (readChallenges u) r h))

omit [Inhabited M] in
theorem preMasked_real (a : Witness) (r : Tape) (y : Index → SaltBits 1536) (u : Fin n → A) :
    frame u (preReplies C s least a (readChallenges u) (replaceSalts (shape) (slot) 1536 r y)) =
    preMasked C s least readChallenges frame a (deployedLeaf.salted (ι := Index) (Ω := Tape) (r,y)) u := by
  rw [preReplies_eq]
  rfl

/-- The verifier can choose its answers from the messages so far. Only the
public framing of the two runs and causality of the masked runs remain. -/
theorem preReplies_close {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (cov : Covered D commit setup (maskSlot C) s) (a b : Witness)
    (P Q : Strategy (Tape) M A n) (V : Responder M A n)
    (hp : ∀ r u, P.msg r u = frame u (preReplies C s least a (readChallenges u) r))
    (hq : ∀ r u, Q.msg r u = frame u (preReplies C s least b (readChallenges u) r))
    (U U' : Strategy ((Tape) × (Pads)) M A n)
    (hu : U.msg = preMasked C s least readChallenges frame a)
    (hu' : U'.msg = preMasked C s least readChallenges frame b) :
    let view := fun R : Strategy (Tape) M A n => (PMF.uniformOfFintype (Tape)).map (FlockSoundness.ZK.run R V)
    StatClose (2 * (Fintype.card (Index) : ℝ≥0∞) * δ) (view P) (view Q) := by
  have reg := encode_regionsPublic C s least a
  have reg' := encode_regionsPublic C s least b
  refine salted_prefinal sizedLeaf 1536 (shape) (slot) deployedLeaf lagrange skip pinned packing omega
    _root_.Flock.Zk.PAD_C sizedNode sizedTau innerPoint low 128 cov.2.1 hide packing_facts cov.1 cov.2.2.1
    _ _ reg reg' P Q V readChallenges (fun u => preDigests C s least a (readChallenges u))
    (fun u => preDigests C s least b (readChallenges u))
    (fun u r h => frame u (preWithHashes C s least a (readChallenges u) r h))
    (fun u r h => frame u (preWithHashes C s least b (readChallenges u) r h)) U U' hu hu' ?_ ?_ ?_
  · intro r y u
    rw [hp, hu]
    exact preMasked_real C s least readChallenges frame a r y u
  · intro r y u
    rw [hq, hu']
    exact preMasked_real C s least readChallenges frame b r y u
  · intro u t t' view hashes eq
    apply congrArg (frame u)
    exact replies_of_cut lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf
      sizedTau 1536 innerPoint low D commit setup (encode C · least) (maskSlot C) s cov deployedLeaf
      (readChallenges u).1 (readChallenges u).2 numberCodec 128 digestCodec 512 a b reg reg' t t' (sessionRoots (shape) hashes)
      eq (min_le_left _ _) (min_le_right _ _)

end Constructions.FlockTyped.Deployed
