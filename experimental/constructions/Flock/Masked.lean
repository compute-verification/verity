module

public import Flock.PortRoots
public import Flock.ZkServer.SessionPlan
public import constructions.Flock.Session

/-! The masked profile: the deployed `--zk` verifier over the same circuit,
    files, record and rounds as the plain one. What differs is below: the
    session's tags, the verifier, the coins of a repetition and the size of
    a proof file. Nothing here says that a run hides its witness. -/

@[expose] public section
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
  Plain.verifyWith true tags _root_.Flock.Zk.verify (fun c i => PortRoots.checkOf c (tags i) i.publicFile)
    p sample record proofs

open Argument

/-- The coins of each round of a masked repetition. `settingWith` reads the
    first component alone. -/
def repRounds (t : Stmt) (claims : Nat) : Option (Array RecVStar.SchedRound) :=
  (ZkServer.Session.repCoins t.wideLeaf t.m t.c.kLog claims).toOption.map (·.map (·,#[],0,false))

/-- The bytes of the inner proof over this many pads. The deployed bound is
    `FlockComplete.ZkTables.wInner_size_le`, 424 + 16·|Y| + 168·(232 + 64·depth):
    `word` is |Y|, the terms without `word` or Q sum to 424, and a query opens
    32 + 192 + 8 bytes and its path. -/
def innerBytes (pads : Nat) : Nat :=
  let word := pads + _root_.Flock.Zk.K_PAD
  let depth := Nat.log2 (word.nextPowerOfTwo * 2^_root_.Flock.Zk.INNER_LOG_INV_RATE)
  -- the pads' root, ρ and σ, τ's commitment, its salt and τ, then Y
  72 + 32 + 72 + (8 + _root_.Flock.Zk.TAU_SALT_BYTES) + 16 + (8 + 16*word) +
    -- the opened columns, their salts and their paths
    (8 + 32*_root_.Flock.Zk.Q) + (8 + 192*_root_.Flock.Zk.Q) + (8 + _root_.Flock.Zk.Q*(8 + 64*depth))

/-- The most bytes a masked proof file of a shape takes, term by term with
    the deployed lemmas of `FlockComplete.ZkTables` (ZkTables/ShapeGo.lean):
    * `Argument.proofBytes sh` and the extra lanes are the commitment and the
      PIOP, `wProofZk_size_le`. The lanes, 64 bytes for each query of level 0,
      are what `schedPartZk` adds to the plain `schedPart`.
    * 96 + 8 + 32·tPad are level 0's hiding messages, `wLevel0_size`. That
      lemma's 105 counts their tag, which is the plain file's last byte and
      so already in `Argument.proofBytes`.
    * `innerBytes` is the inner proof, `wInner_size_le`. -/
def proofBytes (sh : Shape) (tPad : Nat) : Nat :=
  Argument.proofBytes sh + 16*_root_.Flock.Zk.EXTRA_LANES*(sh.sched.levels.getD 0 default).q + (96 + 8 + 32*tPad) +
    innerBytes (_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0).len

/-- The bytes of one masked proof frame. -/
def frameBytes (p : Plain.Profile) (spec : SessionSpec) (t : Stmt) : Nat :=
  let (sched,tPad) := (_root_.Flock.Zk.schedule t.wideLeaf t.m).toOption.getD default
  13 + p.files.tags.table.toUTF8.size +
    proofBytes (repFileShape (Setup.ofCircuit t) sched (spec.points*t.regions.size)) tPad

def ops : Ops := ⟨setup,verify,repRounds,frameBytes⟩

def setting (p : Plain.Profile) (sample : Json) (bound : Nat) : V Setting := settingWith ops p sample bound
def fitted (p : Plain.Profile) (sample : Json) : V Setting := fittedWith ops p sample
def decision (s : Setting) (messages : List Rounds.Message) : V Unit := decisionWith ops s messages

/-- Masked Flock for one statement as a Core graph. -/
def graph (s : Setting) : Rounds.Protocol (Rounds.Local Ask) (Fin 0) Unit := graphWith ops s

end Masked
end Verity.Flock
