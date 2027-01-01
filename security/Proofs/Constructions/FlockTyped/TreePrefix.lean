module

public import Proofs.Constructions.FlockTyped.TreeSimulation
public import Proofs.Constructions.FlockTyped.HashCausal
public import Proofs.Constructions.FlockTyped.PrefixLog
public import Proofs.Flock.Claims.ZK.PrefixFrame

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
open Claims (Msg Out)
open Claims.ZKMal (refK)
open scoped ENNReal
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "Draw" => FitCoins (E := F128) (constraints C s least)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Log" => List (Party × Message)
local notation "Tape" => Window F128 shape (maskSlot C s) 1536

variable (nr : Msg → ℕ → ℕ) (read : List FlockDeploy.Coin → FitCoins (E := F128) (constraints C s least))
  (unpack : List FlockDeploy.Coin → List Message) (cut : ℕ → ℕ)
  (frame : List (Party × Message) → ℕ → Msg)
  (refs : List (FitCoins (E := F128) (constraints C s least)))
  (dummy : Opening D (Blind := Bits blindBits)) (H : Msg → Msg) (x : Msg)

local notation "session" => treeSession C s least nr read unpack cut frame refs dummy
local notation "Replies" => Fin (refK x + 1) → Out
local notation "blocks" => Claims.ZKMal.Proto.challenges (session) x
local notation "draw" => fun u : Replies => read (blocks u)

/-- No final openings are sent before the last challenge block. -/
def BeforeFinal (k : ℕ) : Prop :=
  ∀ j < k, sendCount ((maskedSessionTurns shape 128).take (cut j)) ≤
    1 + 2 * sendCount (maskedRepetitionTurns shape 128)

def preLog (k : Draw) (ms : List Message) : Log :=
  Phase.transcript (maskedSessionTurns shape 128) ms (maskedSessionDraws numberCodec 128 k.1)

/-- Public rendering of an interrupted log, including the original
challenge checks. The same function is used with real and dummy replies. -/
noncomputable def prefixFrame (ν : (session).Nonce) (u : Replies) (ms : List Message) :=
  let log := preLog C s least ((draw) u) ms
  (session).framePrefix H x ν u (frameThrough cut frame log)

private theorem log_before_openings (a : Witness) (r : Tape) (k : Draw) (j : ℕ)
    {n : ℕ} (early : BeforeFinal C s least cut n) (hj : j < n) :
    frameThrough cut frame (sessionLog C s least a k r) j =
    frameThrough cut frame (preLog C s least k (preReplies C s least a k r)) j := by
  have eq := masked_transcript numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
    1536 innerPoint low s a (window r) k.1 deployed_codecs k.2
  dsimp only at eq
  unfold frameThrough preLog sessionLog
  refine (congrArg (fun l => frame (List.take (cut j) l) j) eq).trans ?_
  rw [Phase.transcript_take_replies _ _ _ _ _ (early j hj), List.take_take]
  unfold preReplies beforeOpenings
  simp only [Nat.min_comm]

private theorem render_round (reads : ReadsThrough C s least read unpack cut x)
    (a : Witness) (r : Tape) (render : Draw → Log)
    (agree : ∀ k j, j < refK x →
      frameThrough cut frame (sessionLog C s least a k r) j = frameThrough cut frame (render k) j)
    (cs : List FlockDeploy.Coin) (len : cs.length = refK x) (j : ℕ) (hj : j < refK x) :
    proverRound C s least unpack cut frame a r (cs.take j) (cs.take j).length =
      frameThrough cut frame (render (read cs)) j := by
  have le : j ≤ cs.length := Nat.le_trans (Nat.le_of_lt hj) (Nat.le_of_eq len.symm)
  exact (proverRound_eq C s least read unpack cut frame x reads a r cs len j le).trans (agree (read cs) j hj)

theorem tree_replies (reads : ReadsThrough C s least read unpack cut x)
    (early : BeforeFinal C s least cut (refK x))
    (ν : (session).Nonce) (a : Witness) (r : Tape) (u : Replies) :
    ((session).preStrat H x ν ((session).msg x a ν)).msg r u =
      prefixFrame C s least nr read unpack cut frame refs dummy H x ν u
        (preReplies C s least a ((draw) u) r) := by
  unfold prefixFrame
  apply Claims.ZKMal.Proto.preStrat_frame
  intro j hj
  exact congrArg Claims.OC.ret (render_round C s least read unpack cut frame x reads a r
    (fun k => preLog C s least k (preReplies C s least a k r))
    (fun k l lt => log_before_openings C s least cut frame a r k l early lt)
    (blocks u) List.length_ofFn j hj)

local notation "display" => prefixFrame C s least nr read unpack cut frame refs dummy H x
local notation "seeds" => (Tape) × (SaltIndex shape → deployedLeaf.B × deployedLeaf.C)

/-- With independent masks in place of the leaf salts, no reply can use
a later verifier answer. This is a deterministic condition on the encoding. -/
private def MaskedCausal : Prop :=
  ∀ (ν : (session).Nonce) (a : Witness) (t : seeds) (u v : Replies) (i : Fin (refK x + 1)),
    (∀ j, j < i → u j = v j) →
    preMasked C s least (draw) (display ν) a t u i = preMasked C s least (draw) (display ν) a t v i

private theorem masked_causal (reads : ReadsThrough C s least read unpack cut x) :
    MaskedCausal C s least nr read unpack cut frame refs dummy H x := by
  intro ν a t u v i same
  unfold preMasked saltedMessages prefixFrame
  refine Claims.ZKMal.Proto.framePrefix_congr (session) H x ν same _ _ ?_
  intro j hj eq
  unfold frameThrough preLog
  let h := fun l (d : deployedLeaf.B) => deployedLeaf.H (d + (t.2 l).1, (t.2 l).2)
  refine congrArg (fun log => frame log j) (Phase.transcript_agrees
    (hashed_agrees C s least a t.1 h ((draw) u) ((draw) v)) ?_)
  exact (reads (blocks u) List.length_ofFn j (hj.le.trans_eq List.length_ofFn.symm)).symm.trans
    ((congrArg unpack eq).trans (reads (blocks v) List.length_ofFn j (hj.le.trans_eq List.length_ofFn.symm)))

theorem tree_prefix_hides {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (cov : Covered D commit setup (maskSlot C) s)
    (reads : ReadsThrough C s least read unpack cut x) (early : BeforeFinal C s least cut (refK x))
    (reg : RegionsPublic shape (encode C s least dummy))
    (finite : 2 * (Fintype.card (SaltIndex shape) : ℝ≥0∞) * δ ≠ ⊤) :
    (session).PrefixHides H (atStatement s x)
      (fun _ => (2 * (Fintype.card (SaltIndex shape) : ℝ≥0∞) * δ).toReal) := by
  apply Claims.ZKMal.Proto.prefixHides_of_statClose _ H _
    (fun _ => 2 * (Fintype.card (SaltIndex shape) : ℝ≥0∞) * δ) (fun _ => finite)
  rintro y a ⟨same, rel⟩ ν V
  subst y
  have causal := masked_causal C s least nr read unpack cut frame refs dummy H x reads
  let U := fun w : Witness =>
    (⟨preMasked C s least (draw) (display ν) w, causal ν w⟩ :
      FlockSoundness.ZK.Strategy (seeds) Msg Out (refK x + 1))
  have real := tree_replies C s least nr read unpack cut frame refs dummy H x reads early ν
  exact preReplies_close C s least (draw) (display ν) hide cov a dummy
    (encode_correct C least s a rel).regionsPublic reg
    ((session).preStrat H x ν ((session).msg x a ν))
    ((session).preStrat H x ν ((session).dmsg x ν))
    V (real a) (real dummy) (U a) (U dummy) rfl rfl

local notation "repair" => trySuffixes numberCodec 128 deployed_codecs.long deployed_codecs.back
  pinned packing (maskSlot C s)

/-- One session against an arbitrary classical verifier. The schedule
and the completion of refused challenges are public obligations. The
error from inconsistent challenge openings is charged by ZKmalR. -/
theorem private_session {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ)
    (finite : δ ≠ ⊤) (cov : Covered D commit setup (maskSlot C) s)
    (reg : RegionsPublic shape (encode C s least dummy))
    (reads : ReadsThrough C s least read unpack cut x) (early : BeforeFinal C s least cut (refK x))
    (live : ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
      (repair refs (read cs)).1.stops packing pinned (maskSlot C s) = false)
    (t : ℕ) (ht : 0 < t) :
    let G := session
    let ε := 2 * (Fintype.card (SaltIndex shape) : ℝ≥0∞) * δ
    Claims.ZKmalR H G.k G.prover (atStatement s x) (G.simulatorE t (t * 3 ^ t))
      (fun _ => 4 * ε.toReal + 4 * t * (logError δ).toReal + 2 * (1 / 3) ^ t) (fun _ => 4 * t * 3 ^ t) := by
  have bound (n : ℕ) : 2 * (n : ℝ≥0∞) * δ ≠ ⊤ :=
    ENNReal.mul_ne_top (ENNReal.mul_ne_top (by simp) (ENNReal.natCast_ne_top n)) finite
  exact tree_malicious C s least nr read unpack cut frame refs dummy (sizedLeaf_hides hide) cov
    (bound _) H x reads live _ (tree_prefix_hides C s least nr read unpack cut frame refs dummy H x
      hide cov reads early reg (bound _)) t ht

end Constructions.FlockTyped.Deployed
