import evidence.Constructions.Flock.Prover.Reduce

/-! The kinds of the prover's wires, one list for its phases, so that their
    graphs compose. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open Verity.Local

/-- What the prover keeps of one committed table. -/
structure Committed where
  rows : Array (Array F128)
  salts : Array ByteArray
  /-- from the leaves to the cap -/
  layers : Array (Array ByteArray)
  cap : Array ByteArray
  deriving Inhabited

/-- The prover's messages of an opening so far, and the transcript after them. -/
structure Sent where
  messages : Array (F256 × F256) := #[]
  oods : Array F128 := #[]
  queryNonces : Array UInt64 := #[]
  consistencyNonces : Array UInt64 := #[]
  claimNonces : Array UInt64 := #[]
  transcript : Transcript

/-- A repetition's pads: the hidden values with their padding, the masks
    with theirs, and the salt of τ's commitment. -/
structure Pads where
  h : Array F128
  mu : Array F128
  padH : Array F128
  padMu : Array F128
  tauSalt : ByteArray

/-- What the prover keeps of the pads' commitment. -/
structure Padded where
  ch : Array F128
  cm : Array F128
  salts : Array ByteArray
  layers : Array (Array ByteArray)
  root : ByteArray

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
  -- the ring switch's
  | unit | points | claims | claim | switches | switched
  deriving DecidableEq

/-- The type of the values on a wire of each kind. -/
@[reducible] def Kind.type (C : Type) : Kind → Type
  | .talk => Talk C
  | .table => Table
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
  | .committed => Committed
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
  | .pads => Pads
  | .padded => Padded
  | .constraints => Array (String × Zk.Lin)
  | .form => Zk.Lin
  | .innerProof => Zk.InnerProof
  | .proof => _root_.Flock.Proof
  | .maskedProof => Zk.ZkProof
  | .unit => Unit
  | .points => Array (List F128)
  | .claims => Array Claim
  | .claim => Claim
  | .switches => Array (Array F128 × Array F128)
  | .switched => Array (Array F128) × F128 × Array Switched

end Verity.Flock.Argument.Prover
