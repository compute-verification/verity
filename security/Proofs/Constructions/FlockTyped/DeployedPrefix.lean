module

public import Proofs.Constructions.FlockTyped.StatementPrivacy
public import Proofs.Constructions.FlockTyped.SaltedPrivacy
public import Proofs.Constructions.FlockTyped.DeployedLeaves
public import Proofs.Constructions.FlockTyped.SaltUse
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.FrontEndpoint
public import Proofs.Constructions.FlockTyped.MaskedCoins
public import Proofs.Constructions.FlockTyped.Refusal
public import constructions.FlockTyped.MaskedIOP

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common Game
open _root_.Flock (F128)
open FlockSoundness.ZK (Strategy Responder prCoin_fst prCoin_congr_equiv)
open scoped ENNReal

/-- The simulator's dummy randomness has the honest marginal law. -/
theorem SimWindow.uniform_dummy {F : Type} [Fintype F] [Nonempty F] {S : Constraints} {sl : MaskSlot}
    {b : ℕ} {α : Type} (f : Window F S sl b → α) :
    (PMF.uniformOfFintype (SimWindow F S sl b)).map (fun u => f u.dummy) =
      (PMF.uniformOfFintype (Window F S sl b)).map f := by
  have : Nonempty (Fin 2 → SimRepetition F S b) :=
    ⟨(Classical.ofNonempty : SimWindow F S sl b).reps⟩
  apply PMF.ext
  intro x
  rw [← PMF.toOuterMeasure_apply_singleton, ← PMF.toOuterMeasure_apply_singleton,
    toOuterMeasure_uniform_map, toOuterMeasure_uniform_map]
  exact (prCoin_congr_equiv SimWindow.equiv (fun p => f p.1 ∈ ({x} : Set α))).trans (prCoin_fst (E := Fin 2 → SimRepetition F S b) (fun t => f t ∈ ({x} : Set α)))


namespace Deployed

private def once {Ω : Type} (f : Ω → List Message) : Strategy Ω (List Message) Unit 1 :=
  ⟨fun r _ _ => f r, fun _ _ _ _ _ => rfl⟩

private def silent : Responder (List Message) Unit 1 := ⟨fun _ _ => (), fun _ _ _ _ => rfl⟩

private theorem once_close {Ω : Type} [Fintype Ω] [Nonempty Ω] (f g : Ω → List Message) {ε : ℝ≥0∞}
    (h : StatClose ε ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run (once f) silent))
      ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run (once g) silent))) :
    StatClose ε ((PMF.uniformOfFintype Ω).map f) ((PMF.uniformOfFintype Ω).map g) := by
  have result := h.map (fun v => v 0)
  rw [PMF.map_comp, PMF.map_comp] at result
  exact result

private def fixedInput {Ω : Type} (f : Ω → (Fin 1 → Unit) → Fin 1 → List Message) :
    Strategy Ω (List Message) Unit 1 :=
  ⟨f, fun r u v i _ => congrArg (fun a => f r a i) (Subsingleton.elim u v)⟩

private theorem fixed_close {Ω T K : Type} [Fintype Ω] [Nonempty Ω]
    (f g : K → Ω → List Message) (c : K)
    (u v : T → (Fin 1 → Unit) → Fin 1 → List Message) (ε : ℝ≥0∞)
    (h : ∀ (P Q : Strategy Ω (List Message) Unit 1) (V : Responder (List Message) Unit 1),
      (∀ r x, P.msg r x = fun _ => f c r) → (∀ r x, Q.msg r x = fun _ => g c r) →
      ∀ U U' : Strategy T (List Message) Unit 1, U.msg = u → U'.msg = v →
      StatClose ε ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run P V))
        ((PMF.uniformOfFintype Ω).map (FlockSoundness.ZK.run Q V))) :
    StatClose ε ((PMF.uniformOfFintype Ω).map (f c)) ((PMF.uniformOfFintype Ω).map (g c)) :=
  once_close _ _ (h (once (f c)) (once (g c)) silent (fun _ _ => rfl) (fun _ _ => rfl)
    (fixedInput u) (fixedInput v) rfl rfl)

/-- Real and simulated senders share the refusal test and the writer.
A refused turn does not evaluate the response. -/
def maskedReplyAt {S : Constraints} (sl : MaskSlot) (c : MaskedSessionCoins F128 S) (k : Nat)
    (respond : Unit → MaskedSessionResponse (ByteDigest 64) F128 S) : Option Message :=
  if releaseReply S pinned packing sl c k then
    ((Format.maskedSession numberCodec 128 digestCodec 512 S).write (respond ()))[k]?
  else none

/-- The initial commitment and all inputs to the two public requests,
before either deferred opening. -/
def openingIndex (S : Constraints) : Nat :=
  let z := zeroMaskedCoins (E := F128) S
  let repetition := Network.maskedRepetitionRequest numberCodec 128 S
  1 + (repetition z.first).inputCount [] + (repetition z.second).inputCount []

section
variable {S : Constraints} (sl : MaskSlot) (c : MaskedSessionCoins F128 S)
  (response : MaskedSessionResponse (ByteDigest 64) F128 S)

/-- Use the live writer and refusal check, whether the commitments
were computed from the tables or supplied by the simulator. -/
def releasedFrames :=
  (List.range (openingIndex S)).filterMap fun i => maskedReplyAt sl c i (fun _ => response)

theorem releasedFrames_take (ms : List Message)
    (atIndex : ∀ i, maskedReplyAt sl c i (fun _ => response) = ms[i]?) :
    releasedFrames sl c response = ms.take (openingIndex S) := by
  unfold releasedFrames
  simp only [atIndex]
  induction openingIndex S with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ,List.filterMap_append,ih,List.take_add_one,List.filterMap_cons]
    cases ms[n]? <;> rfl

/-- The existing transcript proofs apply to any response, including a
replacement of commitments with no known opening. -/
theorem releasedFrames_written :
    releasedFrames sl c response =
      (maskedSessionMessages numberCodec 128 digestCodec 512 S response).take
        (min (sentBefore (maskedSessionTurns S 128) (c.stopsAt pinned packing sl 128))
          (1 + 2 * sendCount (maskedRepetitionTurns S 128))) := by
  let z := zeroMaskedCoins (E := F128) S
  have fit : z.Fit := zeroMaskedCoins_fit _
  have count : openingIndex S = 1 + 2 * sendCount (maskedRepetitionTurns S 128) := by
    unfold openingIndex
    dsimp only
    rw [maskedRepetition_inputCount _ _ fit.1,maskedRepetition_inputCount _ _ fit.2]
    omega
  rw [Nat.min_comm,← count,← List.take_take]
  apply releasedFrames_take
  intro i
  simp only [List.getElem?_take,releaseReply_eq,maskedReplyAt,Messages.maskedSession_eq]

end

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

def compiledMaskedResponse (a : Witness) (r : Tape) (c : MaskedSessionCoins F128 (shape)) :=
  let t := window r
  let tables := IOP.maskedTables low lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C (shape)
    (maskSlot C s) (encode C s least a) t c
  IOP.compileMasked sizedNode sizedLeaf sizedTau 1536 innerPoint low packing t.salts c tables

theorem compiledMaskedResponse_eq (a : Witness) (r : Tape) (c : MaskedSessionCoins F128 (shape)) :
    compiledMaskedResponse C s least a r c =
      (maskedResponse D commit setup (encode C · least) (maskSlot C) lagrange skip pinned packing omega
        _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s a (window r) c).1 :=
  congrArg Prod.fst (IOP.compile_maskedTables sizedNode sizedLeaf sizedTau
    1536 innerPoint low lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C setup
    (encode C · least) (maskSlot C) s a (window r) c)

def preReplies (a : Witness) (k : Draw) (r : Tape) :=
  releasedFrames (slot) k.1 (compiledMaskedResponse C s least a r k.1)

def preDigests (a : Witness) (k : Draw) (r : Tape) :=
  sessionDigests (shape) (slot) (encode C s least a) r
    (scalarWords packing (compiledMaskedResponse C s least a r k.1))

def preWithHashes (a : Witness) (k : Draw) (r : Tape) (h : Index → ByteDigest 64) :=
  releasedFrames (slot) k.1
    ((compiledMaskedResponse C s least a r k.1).withCommitments (sessionRoots (shape) h))

theorem preReplies_eq (a : Witness) (k : Draw) (r : Tape) (y : Index → SaltBits 1536) :
    preReplies C s least a k (replaceSalts (shape) (slot) 1536 r y) =
      preWithHashes C s least a k r (fun i => deployedLeaf.H
        (preDigests C s least a k r i + deployedLeaf.My (y i), deployedLeaf.cs (y i))) := by
  simp only [preReplies,preWithHashes,preDigests,releasedFrames_written,compiledMaskedResponse_eq]
  rw [← sessionRoots_eq]
  exact replies_salts 1536 omega sizedNode sizedLeaf low lagrange skip pinned packing sizedTau innerPoint
    D commit setup (encode C · least) (maskSlot C) _root_.Flock.Zk.PAD_C s a k.1
    numberCodec 128 digestCodec 512 k.2 r y (min_le_left _ _) (min_le_right _ _)

variable {M A : Type} [Inhabited M] {n : ℕ}
  (readChallenges : (Fin n → A) → FitCoins (E := F128) (constraints C s least)) (frame : (Fin n → A) → List Message → Fin n → M)

local notation "Pads" => Index → deployedLeaf.B × deployedLeaf.C

/-- With independent hash masks. Causality must be checked for the chosen
framing even when some masks have no known salt preimage. -/
def preMasked (a : Witness) :=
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
    simp only [preWithHashes,releasedFrames_written,compiledMaskedResponse_eq]
    exact replies_of_cut lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf
      sizedTau 1536 innerPoint low D commit setup (encode C · least) (maskSlot C) s cov deployedLeaf
      (readChallenges u).1 (readChallenges u).2 numberCodec 128 digestCodec 512 a b reg reg' t t' (sessionRoots (shape) hashes)
      eq (min_le_left _ _) (min_le_right _ _)

/-- Fixing the challenges is a special case of adaptive prefix privacy. -/
theorem fixed_preReplies {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (cov : Covered D commit setup (maskSlot C) s)
    (a b : Witness) (c : Draw) :
    let view := fun w => (PMF.uniformOfFintype (Tape)).map (preReplies C s least w c)
    StatClose (2 * (Fintype.card (SaltIndex shape) : ℝ≥0∞) * δ) (view a) (view b) := by
  let readOne := fun _ : Fin 1 → Unit => c
  let frameOne := fun (_ : Fin 1 → Unit) (ms : List Message) (_ : Fin 1) => ms
  exact fixed_close (preReplies C s least a) (preReplies C s least b) c
    (preMasked C s least readOne frameOne a) (preMasked C s least readOne frameOne b) _
    (preReplies_close C s least readOne frameOne hide cov a b)


end Deployed
end Constructions.FlockTyped
