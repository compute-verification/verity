module

public import constructions.Flock.Prover.Reduce
public import Proofs.Flock.Claims.Complete.Zk.Inner

/-! The kinds of the prover's wires, one list for its phases, so that their
    graphs compose. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open Verity.Local
export FlockComplete (Commit PadsZk InnerCommit)

/-- The prover's messages of an opening so far, and the transcript after them. -/
structure Sent where
  messages : Array (F256 × F256) := #[]
  oods : Array F128 := #[]
  queryNonces : Array UInt64 := #[]
  consistencyNonces : Array UInt64 := #[]
  claimNonces : Array UInt64 := #[]
  transcript : Transcript

inductive Kind where
  | talk | table | element | elements | pair | message | messages
  | zerocheck | lincheck | zerocheckOut | lincheckOut | reduced
  -- a drawn result, and what the prover holds after it
  | drawnElement | drawnElements | drawnMessage
  -- a commitment's
  | rows | files | bytes | layers | index | indices | committed | openings
  -- the opening's: what it has sent beside the channel's state, and a draw of it
  | live | drawnCoins | words | wordMessage | proofs | final | opening
  -- masked level 0's: its hiding messages, and the lane phase's record
  | hidden | laneRecord
  -- the inner proof's
  | pads | padded | constraints | form | innerProof
  -- a repetition's
  | proof | maskedProof
  -- the session's: the channel's state between repetitions, a table each, and a proof each
  | channel | traces | commits | streams | proofsSent | maskedProofsSent | drawnPoints
  -- the ring switch's
  | unit | points | claims | claim | switches | switched
  deriving DecidableEq

/-- The type of the values on a wire of each kind. -/
@[reducible] def Kind.type (C : Type) : Kind → Type
  | .talk => Talk C
  | .table => Trace
  | .element => F128
  | .elements => Array F128
  | .pair => Array F128 × Array F128
  | .message => F128 × F128
  | .messages => Array (F128 × F128)
  | .zerocheck => ZerocheckProof
  | .lincheck => LincheckProof
  | .zerocheckOut => ZcOut
  | .lincheckOut => LcOut
  | .reduced => Reduced
  | .drawnElement => (F128 × Transcript) × C
  | .drawnElements => (Array F128 × Transcript) × C
  | .drawnMessage => ((F128 × F128) × Transcript) × C
  | .rows => Array (Array F128)
  | .files => Array ByteArray
  | .bytes => ByteArray
  | .layers => Array (Array ByteArray)
  | .index => Nat
  | .indices => Array Nat
  | .committed => Commit
  | .openings => LevelProof
  | .live => Sent × C
  | .drawnCoins => (Array F128 × Sent) × C
  | .words => Array F256
  | .wordMessage => F256 × F256
  | .proofs => Array LevelProof
  | .final => FinalProof
  | .opening => LigeritoProof
  | .hidden => Zk.Level0Msgs
  | .laneRecord => Zk.L0Rec
  | .pads => PadsZk
  | .padded => InnerCommit
  | .constraints => Array (String × Zk.Lin)
  | .form => Zk.Lin
  | .innerProof => Zk.InnerProof
  | .proof => _root_.Flock.Proof
  | .maskedProof => Zk.ZkProof
  | .channel => C
  | .traces => Array Trace
  | .commits => Array Commit
  | .streams => Array (Array Round)
  | .proofsSent => Array (Nat × Nat × _root_.Flock.Proof)
  | .maskedProofsSent => Array (Nat × Nat × Zk.ZkProof)
  | .drawnPoints => Array (Array F128) × C
  | .unit => Unit
  | .points => Array (List F128)
  | .claims => Array Claim
  | .claim => Claim
  | .switches => Array (Array F128 × Array F128)
  | .switched => Array (Array F128) × F128 × Array Switched

end Verity.Flock.Argument.Prover
