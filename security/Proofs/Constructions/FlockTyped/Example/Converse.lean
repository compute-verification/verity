module

public import Proofs.Constructions.FlockTyped.Example.Run
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.DeployedOpeningHashes
public import Proofs.Constructions.FlockTyped.HonestLaw

/-! The seven-gate statement through `conversation`, at the deployed codecs and hash and `run`'s coins: the honest
session's messages, computed once and replayed turn by turn (`converse`), which is the honest prover's run
(`replay_honest`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open Verity Verity.Security Rounds Rounds.Execution Deployed
open _root_.Flock (F128)

/-- `hmNode`, its 64 bytes in its type. -/
def sizedNode (a b : ByteDigest 64) : ByteDigest 64 := ⟨hmNode a.1 b.1, sha512_size _⟩

/-- `hmLeaf`, its 64 bytes in its type. -/
def sizedLeaf (row : List Word) (salt : List Bool) : ByteDigest 64 := ⟨hmLeaf row salt, sha512_size _⟩

/-- The messages of the honest session at `run`'s coins, its table's blocks all the given bits. -/
def honestSent (least saltBits : ℕ) (tape : List Bool) (bits : Array Bool) : List Message :=
  sessionMessages numberCodec 128 digestCodec 512 (constraints toy statement least)
    (session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := omega)
      (node := sizedNode) (leaf := sizedLeaf) (saltBits := saltBits) (low := low) (D := circuit)
      (commit := toyCommitment) (constraints := (constraints toy · least)) (encode := fun _ _ => readBlock _ bits)
      statement opening tape (Example.sessionCoins _))

/-- The prover that sends the given messages turn by turn: a device of this example, whose messages are computed from
every coin ahead of time, which no prover of the conversation is given. -/
def replay (sent : Array Message) : Strategy := .turns fun k _ => sent[k]?

/-- The verdict of `conversation` against the replay, at `run`'s coins. -/
def replayVerdict (least saltBits : ℕ) (sent : Array Message) : Option Message :=
  verdictAt numberCodec 128 digestCodec 512 circuit toyCommitment (constraints toy · least) lagrange skip pinned packing
    omega sizedNode sizedLeaf saltBits low statement (replay sent) (Example.sessionCoins _)

theorem openingCoins_fit (S : Constraints) (tag : ℕ) : (Example.openingCoins S tag).Fit S := by
  refine ⟨by simp [Example.openingCoins, coins], by simp [Example.openingCoins], fun l h => ?_,
    by simp [Example.openingCoins, wideCoins], by simp [Example.openingCoins, queryCoins, coins]⟩
  simp [Example.openingCoins, wideCoins, queryCoins, coins]

/-- On the block computed once, the messages are those of the session on `encode` (as `session_block`). -/
theorem honestSent_block (least saltBits : ℕ) (tape : List Bool) :
    honestSent least saltBits tape (block toy statement opening) =
      sessionMessages numberCodec 128 digestCodec 512 (constraints toy statement least)
        (session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := omega)
          (node := sizedNode) (leaf := sizedLeaf) (saltBits := saltBits) (low := low) (D := circuit)
          (commit := toyCommitment) (constraints := (constraints toy · least)) (encode := (encode toy · least))
          statement opening tape (Example.sessionCoins _)) := by
  unfold honestSent session
  beta_reduce
  rw [show readBlock _ (block toy statement opening) = encode toy statement least opening from rfl]

/-- **The replay is the honest prover's run**: `conversation`'s verdict on the honest session's messages, replayed, is
its verdict on `honestProver` at the same tape and coins (`replay_run`, `honest_messages`). -/
theorem replay_honest (least saltBits : ℕ) (tape : List Bool) :
    replayVerdict least saltBits (honestSent least saltBits tape (block toy statement opening)).toArray =
      verdictAt numberCodec 128 digestCodec 512 circuit toyCommitment (constraints toy · least) lagrange skip pinned
        packing omega sizedNode sizedLeaf saltBits low statement
        (honestProver numberCodec 128 digestCodec 512 circuit toyCommitment (constraints toy · least) (encode toy · least)
          lagrange skip pinned packing omega sizedNode sizedLeaf saltBits low statement opening tape)
        (Example.sessionCoins _) := by
  obtain ⟨run, parts⟩ := honest_messages numberCodec 128 digestCodec 512 circuit toyCommitment (constraints toy · least)
    (encode toy · least) lagrange skip pinned packing omega sizedNode sizedLeaf saltBits low statement opening tape
    (Example.sessionCoins _) deployed_codecs ⟨openingCoins_fit _ _, openingCoins_fit _ _⟩
  have same := (replay_run _ _ _ run).2 (decideSession numberCodec 128 digestCodec 512 circuit toyCommitment
    (constraints toy · least) lagrange skip pinned packing omega sizedNode sizedLeaf saltBits low statement)
  rw [parts, ← honestSent_block] at same
  unfold replayVerdict replay verdictAt
  simp only [List.getElem?_toArray]
  exact same

/-- One run at 2^`least` bits, 22 or more, and `saltBits` a leaf: whether `conversation` accepts the replay of the honest
session's messages, which is whether it accepts the honest prover (`replay_honest`). -/
def converse (least saltBits : ℕ) : IO Bool := do
  let S := constraints toy statement least
  let salts := 2 * ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum
  let tape := (List.range salts).map fun i => stream i &&& 1 == 1
  let bits ← timed "block" fun _ => block toy statement opening
  let sent ← timed "the honest session's messages" fun _ => (honestSent least saltBits tape bits).toArray
  let verdict ← timed s!"conversation, {sent.size} messages replayed" fun _ => replayVerdict least saltBits sent
  return verdict == some [true]

end Constructions.FlockTyped.Example
