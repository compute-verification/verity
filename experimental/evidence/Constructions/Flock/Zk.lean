import Flock.PortRoots
import Flock.ZkServer.SessionPlan
import evidence.Constructions.Flock.Session

/-! The masked profile: the deployed `--zk` verifier over the same circuit,
    files, record and rounds as the plain one. What differs is below: the
    session's tags, the verifier, the coins of a repetition and the size of
    a proof file. Nothing here says that a run hides its witness. -/
set_option autoImplicit false
namespace Verity.Flock
open _root_.Flock
open Lean (Json)

namespace Masked

/-- The statement's tags, with the masking named in the session's identity.
    So a plain and a masked session never have one Σ. -/
def tags (i : Witness.Inputs) : Tags := _root_.Flock.Zk.tags i.tags (_root_.Flock.Zk.maskLogOf i.circuitFile) i.count

/-- Refuses a circuit without a mask range that Δ and the regions avoid. -/
def setup (p : Plain.Profile) (sample : Json) : V (SessionSpec × Stmt) := Plain.setupWith true tags p sample

def verify (p : Plain.Profile) (sample : Json) (record : String) (proofs : Array ByteArray) : V Unit :=
  Plain.verifyWith true tags setup _root_.Flock.Zk.verify (fun c i => PortRoots.checkOf c (tags i) i.publicFile)
    p sample record proofs

end Masked

namespace Argument

/-- The coins of each round of a masked repetition. `settingWith` reads the
    first component alone. -/
def zkRounds (t : Stmt) (claims : Nat) : Option (Array RecVStar.SchedRound) :=
  (ZkServer.Session.repCoins t.wideLeaf t.m t.c.kLog claims).toOption.map (·.map (·,#[],0,false))

/-- The bytes of the inner proof over this many pads. -/
def innerBytes (pads : Nat) : Nat :=
  let word := pads + _root_.Flock.Zk.K_PAD
  let depth := Nat.log2 (word.nextPowerOfTwo * 2^_root_.Flock.Zk.INNER_LOG_INV_RATE)
  -- the pads' root, ρ and σ, τ's commitment, its salt and τ, then Y
  72 + 32 + 72 + (8 + _root_.Flock.Zk.TAU_SALT_BYTES) + 16 + (8 + 16*word) +
    -- the opened columns, their salts and their paths
    (8 + 32*_root_.Flock.Zk.Q) + (8 + 192*_root_.Flock.Zk.Q) + (8 + _root_.Flock.Zk.Q*(8 + 64*depth))

/-- The most bytes a masked proof file of a shape takes: the pair's, the
    extra lanes of level 0's rows, its hiding messages and the inner proof. -/
def zkProofBytes (sh : Shape) (tPad : Nat) : Nat :=
  proofBytes sh + 16*_root_.Flock.Zk.EXTRA_LANES*(sh.sched.levels.getD 0 default).q + (96 + 8 + 32*tPad) +
    innerBytes (_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0).len

/-- The bytes of one masked proof frame. -/
def zkFrameBytes (p : Plain.Profile) (spec : SessionSpec) (t : Stmt) : Nat :=
  let (sched,tPad) := (_root_.Flock.Zk.schedule t.wideLeaf t.m).toOption.getD default
  13 + p.files.tags.table.toUTF8.size +
    zkProofBytes (repFileShape (Setup.ofCircuit t) sched (spec.points*t.regions.size)) tPad

def settingZk (p : Plain.Profile) (sample : Json) (bound : Nat) : V Setting :=
  settingWith Masked.setup zkRounds p sample bound

def fittedZk (p : Plain.Profile) (sample : Json) : V Setting :=
  fittedWith Masked.setup zkFrameBytes settingZk p sample

def decisionZk (s : Setting) (messages : List Rounds.Message) : V Unit := decisionWith Masked.verify s messages

/-- Masked Flock for one statement as a Core protocol. -/
def protocolZk (s : Setting) : Rounds.Protocol Ask := protocolWith decisionZk s

end Argument
end Verity.Flock
